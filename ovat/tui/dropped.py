# ovat/tui/dropped.py
"""Files dragged onto the terminal.

A terminal does not hand over a file: it types its path. A path alone, pasted
in one piece, that names an existing file is taken as a drop. The person chose
that file, so it may come from anywhere; a copy goes to the folder where
pasted screenshots already wait, the one place outside the project the server
reads attachments from. A path somebody types or a model writes is not a drop
and stays inside the project.

Over SSH the terminal types a path of the computer in front of the person,
which this machine does not have. That is said, with what to do about it.
"""
import re
import shutil
import tempfile
from pathlib import Path

from ovat import pdf
from ovat.tui.vibe.utils.images import IMAGE_EXTENSIONS, MAX_IMAGE_BYTES

FOLDER = "ovat-pasted-images"
TEXT_EXTENSIONS = frozenset({
    ".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".yaml",
    ".yml", ".toml", ".xml", ".html", ".log", ".py", ".js", ".ts", ".c",
    ".h", ".cpp", ".hpp", ".java", ".go", ".rs", ".sh", ".ps1", ".sql"})
MAX_TEXT_BYTES = 128 * 1024
_FOREIGN = re.compile(r"^(?:/|~/|[A-Za-z]:[\\/]).*\.[A-Za-z0-9]{1,8}$")


def folder() -> Path:
    return Path(tempfile.gettempdir()) / FOLDER


def limit(suffix: str) -> int:
    """The largest file of this kind that is taken; 0 for no such kind."""
    suffix = suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return MAX_IMAGE_BYTES
    if suffix == pdf.SUFFIX:
        return pdf.MAX_BYTES
    return MAX_TEXT_BYTES if suffix in TEXT_EXTENSIONS else 0


def take(path: Path) -> Path:
    """`path`, or the copy of it when it lies outside the project."""
    path = path.resolve()
    try:
        outside = (path.is_file() and not path.is_relative_to(Path.cwd())
                   and not path.is_relative_to(folder().resolve())
                   and 0 < path.stat().st_size <= limit(path.suffix))
        if not outside:
            return path
        folder().mkdir(parents=True, exist_ok=True)
        # Quotes and brackets end a mention; the name is for people anyway.
        stem = re.sub(r"[^\w.\- ]", "_", path.stem)[:60].strip() or "file"
        copy = folder() / f"{stem}{path.suffix.lower()}"
        for number in range(2, 1000):
            if not copy.exists() or copy.read_bytes() == path.read_bytes():
                break
            copy = folder() / f"{stem}-{number}{path.suffix.lower()}"
        shutil.copyfile(path, copy)
        return copy
    except OSError:
        return path


def not_here(pasted: str, over_ssh: bool) -> str | None:
    """What to say when a dropped path is not on this machine."""
    text = pasted.strip().strip("'\"").replace("\\ ", " ")
    if (not over_ssh or "\n" in text or not _FOREIGN.match(text)
            or not limit(Path(text.replace("\\", "/")).suffix)
            or Path(text).expanduser().exists()):
        return None
    name = text.replace("\\", "/").rsplit("/", 1)[-1]
    return (f"{name} is on your own computer; OVAT runs on the other end of "
            f"SSH. Copy it into this project first (scp), then type @{name}")
