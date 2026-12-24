# ovat/tools/edit.py
"""The edit tool: replace an exact snippet inside a project text file.

Validates exact matches inside the project sandbox and collects
`occurrences` (start_line, old lines, new lines) via `line_contexts()` so the
TUI diff view can render inline changes cleanly.
"""
import os
from pathlib import Path

from ovat.tools.project import (STAND_IN_ANSWER, Shown,
                                _names_sensitive, fail, is_sensitive_path,
                                resolve_inside, save_text, shown_path,
                                stand_in)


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
        return fail("edit", f"the string to replace was not found in "
                            f"{file_path}. Read the file again and copy the "
                            f"text exactly, spaces and line breaks included.")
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
        + ("" if _names_sensitive(file_path, True) or is_sensitive_path(
            shown, for_read=True) or _names_sensitive(shown, True) else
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
