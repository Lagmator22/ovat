# ovat/tools/list_files.py
"""The list_files tool: which files a project has.

The first thing to know about a project. Without it a model had to ask for a
shell command and the person's approval, with a different command on Windows.
Leaves out what grep leaves out: .git, virtual environments, build output,
caches, and names that need approval to read.
"""
import fnmatch
import os
from pathlib import Path

from ovat.tools.grep import SKIP_FILES, _skip_dir
from ovat.tools.project import Shown, fail, is_sensitive_path, resolve_inside

MAX_FILES = 400


def _size(size: int) -> str:
    return f"{size} B" if size < 1024 else (
        f"{size / 1024:.0f} KB" if size < 1024 ** 2 else f"{size / 1024 ** 2:.1f} MB")


def walk(folder: Path, root: Path, pattern: str | None = None):
    """(path from the project folder, size) of each file, folder by folder."""
    for where, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not _skip_dir(d))
        for name in sorted(names):
            path = Path(where) / name
            if (path.is_symlink()
                    or any(fnmatch.fnmatch(name, p) for p in SKIP_FILES)):
                continue
            rel = path.relative_to(root).as_posix()
            if pattern and not (fnmatch.fnmatch(rel, pattern)
                                or fnmatch.fnmatch(name, pattern)):
                continue
            if is_sensitive_path(rel, for_read=True):
                continue
            try:
                yield rel, path.stat().st_size
            except OSError:
                continue


def list_files_impl(root: Path, path: str = ".",
                    pattern: str | None = None) -> str:
    folder, why = resolve_inside(path or ".", root)
    if why:
        return fail("list_files", why)
    if not folder.exists():
        return fail("list_files", f"folder not found: {path}")
    if not folder.is_dir():
        return fail("list_files", f"{path} is a file, not a folder.")
    files, folders = [], {}
    for rel, size in walk(folder, root, pattern or None):
        files.append((rel, size))
        top = rel.rsplit("/", 1)[0] if "/" in rel else "."
        folders[top] = folders.get(top, 0) + 1
    where = "" if path in (None, "", ".") else f" in {path}"
    matching = f" matching {pattern}" if pattern else ""
    if not files:
        text = f"No files{matching}{where}."
    elif len(files) <= MAX_FILES:
        text = "\n".join(f"{rel}  ({_size(size)})" for rel, size in files)
    else:
        # Too many to read: the shape of the project, to look closer from.
        text = (f"{len(files)} files{matching}{where}, too many to list. By "
                f"folder; list one of them, or use a pattern such as *.py:\n"
                + "\n".join(f"{name}/  {count} files" for name, count
                            in sorted(folders.items())[:MAX_FILES]))
    return Shown(text, {"kind": "list_files", "path": path or ".",
                        "count": len(files)})


SCHEMA = {
    "type": "function",
    "function": {
        "name": "list_files",
        "description": "List the files of the user's project with their sizes. "
                       "Use it first to see how a project is built. Give a "
                       "folder to look only there, or a pattern such as *.py.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string",
                         "description": "the folder to list, relative to the "
                                        "project folder",
                         "default": "."},
                "pattern": {"type": "string",
                            "description": "only names that match, such as "
                                           "*.py or src/*"},
            },
            "required": [],
        },
    },
}
