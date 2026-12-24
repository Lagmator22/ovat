# ovat/core/ovms_locator.py
"""Find the ovms executable, wherever a real machine actually keeps it.

The reality on Windows AI PCs: OVMS is unzipped somewhere like
C:\\Users\\you\\ovms_windows and set up with setupvars.bat; it is almost
never on PATH. So "ovms must be on PATH" fails for basically every new user.

Resolution order (first hit wins), returning (path, how) so doctor and error
messages can say exactly where it came from:
  1. an explicit path (the `model.ovms_binary` YAML field): file or folder
  2. the OVAT_OVMS environment variable: same semantics
  3. PATH (shutil.which): the classic case
  4. well-known install folders per OS (the managed ~/.ovat/ovms first),
     then ./ovms, but only in a folder the person has trusted

Launching by full path works without setupvars.bat for the common case:
Windows searches an exe's own directory for its DLLs first, and start()
additionally prepends the binary's folder to the child's PATH.
"""
import os
import shutil
import sys

# Where `ovat setup` puts a managed install. Kept as its own name so the
# installer and the locator cannot drift: if these two ever disagree, a
# successful download becomes invisible and the user is back to exporting
# OVAT_OVMS by hand, which is the whole thing `ovat setup` exists to avoid.
MANAGED_ROOT = os.path.join(os.path.expanduser("~"), ".ovat", "ovms")

# Where people actually unzip OVMS. Checked LAST, after explicit/env/PATH.
# The managed folder leads this list: it is the one OVAT put there itself, so
# it should answer before any older hand-unpacked copy lying around.
#
# It lives IN this list rather than being appended inside _search_dirs(), so a
# test that neutralises _KNOWN_DIRS really does neutralise the whole search.
# Computed one level up it silently escaped that, and three tests started
# finding the developer's own ~/.ovat/ovms instead of their fixtures.
_EXE = "ovms.exe" if sys.platform == "win32" else "ovms"
_KNOWN_DIRS = (
    [MANAGED_ROOT]
    + ([] if sys.platform == "win32" else [os.path.join(MANAGED_ROOT, "bin")])
    + [
        os.path.expanduser(p) for p in (
            [r"~\ovms_windows", r"~\ovms", r"C:\ovms", r"C:\ovms_windows"]
            if sys.platform == "win32" else
            ["~/ovms/bin", "~/ovms", "/opt/ovms/bin", "/usr/local/bin"]
        )
    ]
)


def _local_dirs() -> list[str]:
    """./ovms and ./ovms/bin, which depend on the working directory and so
    cannot sit in _KNOWN_DIRS.

    Only in a folder the person has trusted. `ovat doctor` and `ovat serve`
    RUN the binary they find, and a Linux probe also puts <root>/lib/python on
    the import path, so a cloned repo that ships its own ovms folder would run
    its own code the moment a first diagnostic was typed in it. Trust is the
    same per-user decision that guards a repo's workflow.yml (`ovat init`,
    `ovat agent --trust` and `/trust` record it).
    """
    from ovat.agentic import trust
    here = os.getcwd()
    if trust.status(here) != "trusted":
        return []
    local = [os.path.abspath("ovms")]
    if sys.platform != "win32":
        local.append(os.path.abspath(os.path.join("ovms", "bin")))
    return local


def _untrusted_local() -> str | None:
    """The ./ovms folder that was NOT used because the folder is untrusted."""
    for folder in (os.path.abspath("ovms"),
                   os.path.abspath(os.path.join("ovms", "bin"))):
        if _as_binary(folder) and not _local_dirs():
            return folder
    return None


def _search_dirs() -> list[str]:
    """Every folder worth checking, resolved at CALL time.

    The managed ~/.ovat/ovms comes first: it is the copy `ovat setup` put
    there itself. ./ovms (where a manual unzip inside a project lands) comes
    after the fixed folders and only in a trusted working directory, see
    _local_dirs().
    """
    return _KNOWN_DIRS + _local_dirs()


def _as_binary(path: str) -> str | None:
    """Accept a file OR a folder; return the executable path if it exists."""
    path = os.path.expanduser(path)
    if os.path.isfile(path):
        return path
    candidate = os.path.join(path, _EXE)
    if os.path.isfile(candidate):
        return candidate
    return None


def find_ovms(explicit: str | None = None) -> tuple[str | None, str]:
    """Resolve the ovms binary. Returns (path or None, how it was found).

    `how` is a short human phrase ('config', 'OVAT_OVMS env', 'PATH',
    'known location', or a hint when nothing was found) so doctor and the
    serve/models errors can tell the user exactly what happened.
    """
    if explicit:
        found = _as_binary(explicit)
        if found:
            return found, "config (model.ovms_binary)"
        return None, (f"model.ovms_binary points at {explicit!r} but no "
                      f"{_EXE} exists there")

    env = os.environ.get("OVAT_OVMS")
    if env:
        found = _as_binary(env)
        if found:
            return found, "OVAT_OVMS env"
        return None, f"OVAT_OVMS points at {env!r} but no {_EXE} exists there"

    on_path = shutil.which("ovms")
    if on_path:
        return on_path, "PATH"

    for folder in _search_dirs():
        found = _as_binary(folder)
        if found:
            return found, f"known location ({folder})"

    skipped = _untrusted_local()
    if skipped:
        return None, (f"{skipped} was not used: this folder is not trusted, "
                      f"and ovat would run that program. Set OVAT_OVMS to "
                      f"it, or trust the folder (`ovat agent --trust`)")
    return None, "not found (config, OVAT_OVMS, PATH, known folders all empty)"
