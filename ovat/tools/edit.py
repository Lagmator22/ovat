# ovat/tools/edit.py
"""The edit tool: replace an exact snippet inside a project text file.

Validates exact matches inside the project sandbox and collects
`occurrences` (start_line, old lines, new lines) via `line_contexts()` so the
TUI diff view can render inline changes cleanly.
"""
import difflib
import os
import re
from pathlib import Path

from ovat.tools.project import (STAND_IN_ANSWER, Shown,
                                _names_sensitive, fail, is_sensitive_path,
                                resolve_inside, save_text, shown_path,
                                stand_in)


_NUMBERED = re.compile(r"^ *\d+→")    # how read_file shows a line
_AROUND, _MOST = 4, 60              # lines shown to the model after an edit


def line_contexts(content: str, snippet: str) -> list[tuple[int, str, str]]:
    """(start_line, prefix, suffix) per match, completing it to whole lines."""
    if not snippet.strip("\n"):
        return []
    results = []
    pos = content.find(snippet)
    while pos != -1:
        start_line = content.count("\n", 0, pos) + 1
        line_start = content.rfind("\n", 0, pos) + 1
        prefix = content[line_start:pos]
        match_end = pos + len(snippet)
        # A match that ends on a line break has no partial last line.
        if match_end > 0 and content[match_end - 1] == "\n":
            suffix = ""
        else:
            line_end = content.find("\n", match_end)
            if line_end == -1:
                line_end = len(content)
            suffix = content[match_end:line_end]
        results.append((start_line, prefix, suffix))
        pos = content.find(snippet, match_end)      # like str.replace
    return results


def newline_style(text: str) -> str:
    """The line break a file mostly uses."""
    crlf = text.count("\r\n")
    counts = {"\r\n": crlf, "\n": text.count("\n") - crlf,
              "\r": text.count("\r") - crlf}
    best = max(counts, key=counts.get)
    return best if counts[best] else os.linesep


def to_lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _now_reads(modified: str, start_line: int, new: str) -> str:
    """The changed place as it is now, with a few lines around it. A small
    model that only heard "Edited" left an old line under its fix, and ran the
    failing tests again and again without seeing it."""
    lines = modified.split("\n")
    first = max(1, start_line - _AROUND)
    last = min(len(lines), start_line + new.count("\n") + _AROUND)
    shown = [f"{n:>6}→{lines[n - 1]}" for n in range(first, last + 1)]
    if len(shown) > _MOST:
        half = _MOST // 2
        shown = shown[:half] + ["       ..."] + shown[-half:]
    return "\n".join(shown)


def _is_secret(path: Path, file_path: str, root: Path) -> bool:
    shown = shown_path(path, root)
    return (_names_sensitive(file_path, True) or _names_sensitive(shown, True)
            or is_sensitive_path(shown, for_read=True))


def _meant(original: str, old: str, new: str) -> tuple[str, str] | None:
    """(old, new) as the file has them, when `old` is there but was not copied
    exactly; None when that is not certain.

    Two slips are common. The line numbers that read_file shows are copied with
    the text ("  12→code"). And the indentation is off by the same amount on
    every line; then `new` moves with it. Only a place that fits line by line,
    and only one such place, is taken."""
    lines = old.split("\n")
    if all(_NUMBERED.match(line) for line in lines if line.strip()):
        old = "\n".join(_NUMBERED.sub("", line) for line in lines)
        new = "\n".join(_NUMBERED.sub("", line) for line in new.split("\n"))
        if old and old in original:
            return old, new
    wanted = old.strip("\n").split("\n")
    if not any(line.strip() for line in wanted):
        return None
    have = original.split("\n")
    places = [i for i in range(len(have) - len(wanted) + 1)
              if all(have[i + k].strip() == line.strip()
                     for k, line in enumerate(wanted))]
    if len(places) != 1:
        return None
    found = have[places[0]:places[0] + len(wanted)]

    def indent(line: str) -> str:
        return line[:len(line) - len(line.lstrip())]
    pairs = {(indent(w), indent(f)) for w, f in zip(wanted, found) if w.strip()}
    before, after = min(pairs, key=lambda pair: len(pair[0]))
    if any(f != after + w[len(before):] for w, f in pairs):
        return None                         # not one shift for all lines
    moved = [after + line[len(before):] if line.strip()
             and line.startswith(before) else line
             for line in new.strip("\n").split("\n")]
    return "\n".join(found), "\n".join(moved)


def _closest(original: str, old: str) -> str:
    """The place in the file that looks most like `old`, to copy from."""
    wanted = [line.strip() for line in old.split("\n") if line.strip()][:20]
    have = original.split("\n")
    if not wanted or len(have) > 20_000:
        return " Read the file again first."
    best, at = 0.0, None
    for i, line in enumerate(have):
        if not line.strip():
            continue
        score = difflib.SequenceMatcher(None, wanted[0], line.strip()).ratio()
        if score > best:
            best, at = score, i
    if at is None or best < 0.6:
        return " Read the file again first."
    part = "\n".join(line[:200] for line in have[at:at + len(wanted) + 2])
    return (f" The file may have changed since you read it. From line {at + 1} "
            f"it reads now:\n{part}\nUse lines from here as old_string.")


def edit_impl(file_path: str, old_string: str, new_string: str, root: Path,
              replace_all: bool = False) -> str:
    if not old_string:
        return fail("edit", "old_string cannot be empty. Use write_file to "
                            "create new files.")
    if old_string == new_string:
        return fail("edit", "no changes to make: old_string and new_string "
                            "are identical.")
    path, why = resolve_inside(file_path, root)
    if why:
        return fail("edit", why)
    if not path.exists():
        return fail("edit", f"file does not exist: {file_path}")
    if not path.is_file():
        return fail("edit", f"{file_path} is not a file.")
    try:
        # newline="" reads the line breaks as they are, so they can be put
        # back the same way after the edit (newline_style below).
        with open(path, "r", encoding="utf-8", newline="") as f:
            raw = f.read()
    except UnicodeDecodeError:
        return fail("edit", f"{file_path} is not valid UTF-8 text.")
    except PermissionError:
        return fail("edit", f"permission denied: {file_path}")
    except OSError as exc:
        return fail("edit", f"cannot read {file_path}: {exc}")
    # Match on \n text: read_file shows the model plain lines, so its
    # old_string has \n even when the file has \r\n.
    newline = newline_style(raw)
    original = to_lf(raw)
    old_string, new_string = to_lf(old_string), to_lf(new_string)

    if old_string not in original:
        meant = _meant(original, old_string, new_string)
        secret = _is_secret(path, file_path, root)
        if (meant is None and not secret and new_string in original
                and len(new_string.strip()) >= 8):
            # A small model sends an edit twice now and then. "Not found" made
            # it doubt a change that was right, and take it back.
            return (f"Nothing changed: {shown_path(path, root)} does not have "
                    "the old text and already has the new text, so this edit "
                    "is most likely done. Go on with the next step.")
        if meant is None:
            near = "" if secret else _closest(
                original, old_string)
            return fail("edit", f"the string to replace was not found in "
                                f"{file_path}. Copy the text exactly, spaces "
                                f"and line breaks included." + near)
        old_string, new_string = meant
        if old_string == new_string:
            return fail("edit", "no changes to make: old_string and new_string "
                                "are identical.")
    count = original.count(old_string)
    if count > 1 and not replace_all:
        return fail("edit", f"found {count} matches of the string to "
                            f"replace, but replace_all is false. Set "
                            f"replace_all to true to change all of them, or "
                            f"add more surrounding text to pick one.")
    line = stand_in(path, new_string, original)
    if line:
        return fail("edit", STAND_IN_ANSWER.format(line=line[:80])
                    + "Make a smaller edit: put only the lines that change in "
                      "old_string and new_string, complete. Use one edit for "
                      "each place.")
    contexts = line_contexts(original, old_string)
    if not replace_all:
        contexts = contexts[:1]
    modified = original.replace(old_string, new_string,
                                -1 if replace_all else 1)
    try:
        save_text(path, modified, newline)
    except OSError as exc:
        return fail("edit", f"cannot write {file_path}: {exc}")
    shown = shown_path(path, root)
    done = count if replace_all else 1
    return Shown(
        f"Edited {shown}: replaced {done} occurrence"
        f"{'' if done == 1 else 's'}."
        # Reading .env and the like asks first; an edit must not be a way
        # around that, so the lines next to it are not shown.
        + ("" if _is_secret(path, file_path, root) else
           " It reads now:\n" + _now_reads(
               modified, contexts[0][0] if contexts else 1, new_string)),
        {"kind": "edit", "file": shown, "old_string": old_string,
         "new_string": new_string,
         "occurrences": [
             {"start_line": start, "old_text": prefix + old_string + suffix,
              "new_text": prefix + new_string + suffix}
             for start, prefix, suffix in contexts]})


SCHEMA = {
    "type": "function",
    "function": {
        "name": "edit",
        "description": "Change a file in the user's project by replacing an "
                       "exact piece of text with new text. Read the file "
                       "first and copy old_string exactly. It must match "
                       "once, unless replace_all is true.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string",
                              "description": "path to the file, relative to "
                                             "the project folder or absolute"},
                "old_string": {"type": "string",
                               "description": "the exact text to replace"},
                "new_string": {"type": "string",
                               "description": "the text to put in its place "
                                              "(must differ from old_string)"},
                "replace_all": {"type": "boolean",
                                "description": "replace every occurrence",
                                "default": False},
            },
            "required": ["file_path", "old_string", "new_string"],
        },
    },
}
