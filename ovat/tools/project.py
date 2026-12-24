# ovat/tools/project.py
"""Shared project-folder sandbox helpers and `Shown` tool outputs.

Coding tools (`read_file`, `write_file`, `edit`, `grep`, `shell`) share two
contracts:

1. Project fence: relative paths are resolved (including symlinks) against the
   project working directory before comparison so symlinks or ``../`` paths
   escaping the workspace root are rejected.
2. Dual output: tool return values implement ``str`` for LLM engines while
   carrying structured ``display`` metadata (diffs, exit codes) read by
   ``events.observed()`` for the terminal UI.

Kept standard-library-only because lightweight CLI modules import it.
"""
import re
from pathlib import Path


# The coding tools. exposure.py never offers them to a remote caller;
# permissions.py makes the three that change things ask by default.
CODING_TOOLS = frozenset({"read_file", "write_file", "edit", "grep",
                          "list_files", "shell"})
# The web tools send the model's words (a URL, a query) off this machine.
WEB_TOOLS = frozenset({"web_fetch", "web_search"})
ASK_BY_DEFAULT = frozenset({"write_file", "edit", "shell"}) | WEB_TOOLS
# Never offered to a remote A2A caller, with the reason in one phrase.
NEVER_REMOTE = {
    **{name: "it works on this machine's files and shell"
       for name in CODING_TOOLS},
    **{name: "it would send requests out from this machine on a "
             "stranger's say-so" for name in WEB_TOOLS},
    "ask_user": "it would put questions in front of this machine's user "
                "on a remote caller's behalf",
}


class Shown(str):
    """The text the model reads, plus a `display` dict for the TUI."""

    display: dict

    def __new__(cls, text: str, display: dict | None = None):
        obj = super().__new__(cls, text)
        obj.display = display or {}
        return obj


def fail(tool: str, message: str) -> Shown:
    """A failure the model can act on. The TUI shows it as a failed call."""
    text = f"Error: {message}"
    return Shown(text, {"kind": tool, "failed": True, "error": text})


def project_root() -> Path:
    """The folder the agent works in: the working directory, right now."""
    return Path.cwd().resolve()


def resolve_inside(raw: str, root: Path) -> tuple[Path | None, str | None]:
    """(resolved path, None) or (None, the sentence that says why not).

    Relative paths are taken from the project folder, absolute ones as they
    are. resolve() follows symlinks, and does not need the file to exist yet
    (write_file makes new ones).
    """
    raw = (raw or "").strip()
    if not raw:
        return None, "the path is empty."
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = root / path
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        return None, f"cannot resolve {raw}: {exc}"
    if resolved != root and not resolved.is_relative_to(root):
        return None, (f"{raw} is outside the project folder ({root}). "
                      f"I only work on files inside it.")
    return resolved, None


# A line that stands for code instead of being code, as models write them:
# "// ... (rest of the file)", "# ... existing code ...", "<!-- rest unchanged -->".
_STAND_IN = re.compile(
    r"""^\s*(?://+|\#+|/\*+|<!--|--|;+|%+|\{/\*|\.\.\.|…)      # a comment, or the dots
        (?=.*(?:\.\.\.|…|\brest\ of\b|\bunchanged\b))
        .*\b(?:rest\ of|remaining|existing|previous|unchanged|omitted
             |same\ as\ (?:before|above)|as\ before|other)\b""",
    re.IGNORECASE | re.VERBOSE)
_PROSE = {".md", ".markdown", ".rst", ".txt"}


def stand_in(path: Path, new: str, old: str) -> str | None:
    """The first line of `new` that only stands for code, or None.

    Written as it is, such a line replaces the real code: a 4B model asked to
    add one feature to a working game left "// ... (rest of the file)" in it,
    and the game was gone. A line that was in the file before is not the
    model's doing, and prose may talk about anything."""
    if path.suffix.lower() in _PROSE:
        return None
    before = set(map(str.strip, old.splitlines()))
    return next((line.strip() for line in new.splitlines()
                 if _STAND_IN.match(line) and line.strip() not in before), None)


STAND_IN_ANSWER = (
    'nothing was changed, because the new text has the line "{line}". The text is '
    "written exactly as you send it, so that line would replace the real code. ")


def save_text(path: Path, text: str, newline: str = "") -> None:
    """Replace `path` whole or not at all: a failed or interrupted write
    leaves the old file, never a truncated one. The file keeps its mode (a
    new one gets 0644). Raises OSError."""
    from ovat.agentic.atomic import write_text
    try:
        mode = path.stat().st_mode & 0o777
    except OSError:
        mode = 0o644
    write_text(path, text, mode=mode, newline=newline)


def shown_path(path: Path, root: Path) -> str:
    """The path as the person knows it: relative to the project if inside."""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def is_sensitive_path(raw: str | None, *, for_read: bool = False) -> bool:
    """True when `raw` names `.env*`, `.git/**`, `.ovat/**`, or `workflow.yml`.

    the name as written and the place it resolves to are both checked, so a
    symlink called notes.txt that points at .env is still sensitive.
    """
    if _names_sensitive(raw, for_read):
        return True
    root = project_root()
    resolved, _ = resolve_inside(raw or "", root)
    if resolved is None or resolved == root:
        return False
    return _names_sensitive(str(resolved.relative_to(root)), for_read)


def _names_sensitive(raw: str | None, for_read: bool) -> bool:
    text = (raw or "").strip().replace("\\", "/")
    if not text:
        return False
    # windows ignores trailing dots and spaces in a name (".git./config"
    # opens .git/config) and ".env::$DATA" is .env's own data stream.
    parts = [p.lower().split(":", 1)[0].rstrip(" .") for p in Path(text).parts
             if p not in ("", ".", "/")]
    parts = [p for p in parts if p]
    if not parts:
        return False
    if ".git" in parts or ".ovat" in parts:
        return True
    name = parts[-1]
    if name == ".env" or (name.startswith(".env.")
                          and name != ".env.example"):
        return True
    if name in (".envrc", ".envrc.local"):
        return True
    if not for_read and name in ("workflow.yml", "workflow.yaml"):
        return True
    return False

