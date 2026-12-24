# ovat/tui/dropped.py
"""Files dragged onto the terminal.

A terminal does not hand over a file: it types its path. A path alone, pasted
in one piece, that names an existing file is taken as a drop. The person chose
that file, so it may come from anywhere; a copy goes to the folder where
pasted screenshots wait too, the one place outside the project the server
reads attachments from. It is in ~/.ovat and private: in the shared temporary
folder another user of the machine could have put files or links first. A path somebody types or a model writes is not a drop
and stays inside the project.

Over SSH the terminal types a path of the computer in front of the person,
which this machine does not have. That is said, with what to do about it.
"""
import json
import os
import re
import shlex
import time
from pathlib import Path

from ovat import pdf, userdata
from ovat.tui.vibe.utils.images import IMAGE_EXTENSIONS, MAX_IMAGE_BYTES

KEEP_S = 24 * 3600         # what is sent is copied into the project by then
TEXT_EXTENSIONS = frozenset({
    ".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".yaml",
    ".yml", ".toml", ".xml", ".html", ".log", ".py", ".js", ".ts", ".c",
    ".h", ".cpp", ".hpp", ".java", ".go", ".rs", ".sh", ".ps1", ".sql"})
MAX_TEXT_BYTES = 128 * 1024
# Most of a notebook's size is the pictures in its output, which are left out.
NOTEBOOK = ".ipynb"
MAX_FROM_FOLDER = 40
MAX_NOTEBOOK_BYTES = 25 * 1024 * 1024
_FOREIGN = re.compile(r"^(?:/|~/|[A-Za-z]:[\\/]).*\.[A-Za-z0-9]{1,8}$")


def folder() -> Path:
    return userdata.folder() / "dropped"


def make_folder() -> Path:
    """The folder, made private, without what earlier days left in it."""
    where = folder()
    where.mkdir(parents=True, exist_ok=True, mode=0o700)
    if where.is_symlink():
        raise OSError(f"{where} is a link")
    if os.name != "nt":
        where.chmod(0o700)
    for old in where.iterdir():
        try:
            if time.time() - old.lstat().st_mtime > KEEP_S:
                old.unlink()
        except OSError:
            pass
    return where


def store(name: str, data: bytes) -> Path:
    """`data` as a new private file called about `name`. An existing file is
    never written to; the same one dropped twice is kept once."""
    where = make_folder()
    # Quotes and brackets end a mention; the name is for people anyway.
    stem = re.sub(r"[^\w.\- ]", "_", Path(name).stem)[:60].strip() or "file"
    suffix = Path(name).suffix.lower()
    for number in range(1, 1000):
        path = where / f"{stem}{'' if number == 1 else f'-{number}'}{suffix}"
        try:
            handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                             | getattr(os, "O_BINARY", 0), 0o600)
        except FileExistsError:
            if not path.is_symlink() and path.read_bytes() == data:
                os.utime(path)
                return path
            continue
        with os.fdopen(handle, "wb") as out:
            out.write(data)
        return path
    raise OSError(f"too many files called {stem}{suffix}")


def limit(suffix: str) -> int:
    """The largest file of this kind that is taken; 0 for no such kind."""
    suffix = suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return MAX_IMAGE_BYTES
    if suffix == pdf.SUFFIX:
        return pdf.MAX_BYTES
    if suffix == NOTEBOOK:
        return MAX_NOTEBOOK_BYTES
    return MAX_TEXT_BYTES if suffix in TEXT_EXTENSIONS else 0


def notebook_text(data: bytes) -> str:
    """The cells of a Jupyter notebook and the text they printed. Raises
    ValueError for a file that is none."""
    cells = json.loads(data.decode("utf-8")).get("cells")
    if not isinstance(cells, list):
        raise ValueError("no cells")

    def joined(value) -> str:
        return "".join(map(str, value)) if isinstance(value, list) else str(
            value or "")
    parts = []
    for number, cell in enumerate(cells, 1):
        kind = cell.get("cell_type", "cell")
        parts.append(f"[{kind} cell {number}]\n{joined(cell.get('source'))}")
        for output in cell.get("outputs") or []:
            printed = joined(output.get("text")
                             or (output.get("data") or {}).get("text/plain")
                             or output.get("evalue")).strip()
            if printed:
                parts.append(f"[output]\n{printed[:2000]}")
    return "\n\n".join(parts)


def by_name(message: str) -> str:
    """`message` with each dropped file by its name instead of its path in
    this folder: no tool may open that, and models tried."""
    for path in named_in(message):
        name = Path(path).name
        for written in (f"@'{path}'", f'@"{path}"', f"@{path}", path):
            message = message.replace(written, f'"{name}"')
    return message


# Far more than any real drop; a pasted document is not searched for paths.
MAX_DROP_CHARS = 64 * 1024
_WINDOWS_WORD = re.compile(r'"([^"]+)"|\'([^\']+)\'|(\S+)')


def exists(path: Path) -> bool:
    """Path.exists() for any text at all: a long line that is no path raises
    "File name too long" there, and that ended the app."""
    try:
        return path.exists()
    except (OSError, ValueError):
        return False


def absolute(text: str) -> Path | None:
    try:
        path = Path(text).expanduser()
    except RuntimeError:                    # ~nobody
        return None
    return path if path.is_absolute() and exists(path) else None


def paths_in(pasted: str, windows: bool = os.name == "nt") -> list[Path]:
    """The files of a drop, or [] when the text is anything else.

    Terminals differ: one path as it is, one in quotes, one per line, or, for
    several files, all on one line with spaces between them. Outside Windows
    every special character has a backslash, "report\\ \\(2\\).pdf", as in a
    shell. Every part has to be an existing absolute path."""
    if len(pasted) > MAX_DROP_CHARS:
        return []
    found: list[Path] = []
    for line in filter(None, map(str.strip, pasted.splitlines())):
        whole = absolute(line)
        if whole is not None:
            found.append(whole)
            continue
        if windows:
            words = ["".join(m.groups(default=""))
                     for m in _WINDOWS_WORD.finditer(line)]
        else:
            try:
                words = shlex.split(line)
            except ValueError:              # a quote that is never closed
                return []
        for word in words:
            path = absolute(word)
            if path is None:
                return []
            found.append(path)
    return found


def opened(paths: list[Path]) -> list[Path]:
    """`paths` with a dropped folder replaced by the files in it that can be
    attached. Only the folder itself, not what is below it. One inside the
    project stays a folder: the tools can open that."""
    out: list[Path] = []
    for path in paths:
        inside: list[Path] = []
        if path.is_dir() and not path.resolve().is_relative_to(Path.cwd()):
            # A link in the folder could name any file: the person saw a folder
            # of pictures, not what the links in it lead to.
            inside = sorted(p for p in path.iterdir()
                            if not p.is_symlink() and p.is_file()
                            and not p.name.startswith(".")
                            and limit(p.suffix))[:MAX_FROM_FOLDER]
        out += inside or [path]
    return out


def take(path: Path) -> Path:
    """`path`, or the copy of it when it lies outside the project."""
    path = path.resolve()
    try:
        outside = (path.is_file() and not path.is_relative_to(Path.cwd())
                   and not path.is_relative_to(folder().resolve())
                   and 0 < path.stat().st_size <= limit(path.suffix))
        return store(path.name, path.read_bytes()) if outside else path
    except OSError:
        return path


def named_in(message: str) -> list[str]:
    """The dropped files whose whole path is somewhere in `message`."""
    where = folder()
    if str(where) not in message:
        return []
    try:
        paths = sorted((str(p) for p in where.iterdir()), key=len, reverse=True)
    except OSError:
        return []
    return [p for p in paths if p in message]


def not_here(pasted: str, over_ssh: bool) -> str | None:
    """What to say when a dropped path is not on this machine."""
    text = pasted.strip().strip("'\"").replace("\\ ", " ")
    if (not over_ssh or "\n" in text or not _FOREIGN.match(text)
            or not limit(Path(text.replace("\\", "/")).suffix)
            or absolute(text) is not None):
        return None
    name = text.replace("\\", "/").rsplit("/", 1)[-1]
    return (f"{name} is on your own computer; OVAT runs on the other end of "
            f"SSH. Copy it into this project first (scp), then type @{name}")
