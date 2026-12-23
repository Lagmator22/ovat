# ovat/core/ovms_installer.py
"""Fetch the right OVMS archive for this machine, into a folder OVAT searches.

Why this exists. Installing OVAT used to be four manual steps and one judgement
call: pip install, then read the README, then pick one archive out of six, then
curl/tar it, and usually then `export OVAT_OVMS=...` because the archive landed
somewhere the locator does not look. The judgement call is the dangerous part --
`python_off` cannot do tool calling, and choosing it gives an agent that answers
fluently and silently never calls a tool.

Why it is not part of `pip install ovat`. The archive is 126 MB (Windows) to
185 MB (Ubuntu 24), Linux needs three different builds that cannot be chosen at
wheel-build time, wheels have no post-install hook to run a downloader, and
macOS has no OVMS build at all -- so a bundled wheel would charge every Mac user
~180 MB for a binary that cannot run. A subcommand that fetches on demand is the
same shape as `playwright install` and `python -m spacy download`.

The install goes to ~/.ovat/ovms, which ovms_locator searches, so nothing here
ever edits PATH.
"""
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile

# The build this project has actually been verified against on an AI PC.
# One constant, so the README, the installer and the tests cannot drift.
#
# 2026.4.1 since 2026-10-08. Measured against 2026.2.1 on the LunarLake AI PC
# with Qwen3.5-4B (GPU) and Qwen3-8B-int4-cw (NPU), 15 tool-requiring
# questions through all four engines: 56/60 answers right against 42/60, 14
# flipped wrong -> right and none the other way (McNemar p = 0.0001); the
# same output on every repeat; a 4.9 GB GPU server peak against 17.3 GB; no
# log errors. Every platform's python_on archive ships a .sha256. Not run on
# Linux yet; only Windows was measured.
OVMS_VERSION = "2026.4.1"

_RELEASE_URL = ("https://github.com/openvinotoolkit/model_server/releases/"
                "download/v{version}/{asset}")

# Per-user, not per-clone: one download serves every venv and every checkout,
# and it survives `rm -rf` of a project folder.
DEFAULT_ROOT = os.path.join(os.path.expanduser("~"), ".ovat", "ovms")

_EXE = "ovms.exe" if sys.platform == "win32" else "ovms"

#: Written into every folder OVAT installs OVMS into. `--force` deletes a
#: folder only when it carries this file (or is empty), so a typo in --dest,
#: or a folder reused for something else, is refused instead of erased.
MARKER = ".ovat-ovms"


def _os_release() -> dict:
    """/etc/os-release as a dict, or {} if it cannot be read.

    Shared by _linux_flavour and linux_support_note so the two cannot disagree
    about what distro this is -- the flavour chosen and the warning about it
    must come from one reading, not two.
    """
    data = {}
    try:
        with open("/etc/os-release", encoding="utf-8") as handle:
            for line in handle:
                if "=" not in line:
                    continue
                key, _, value = line.partition("=")
                data[key.strip()] = value.strip().strip('"').strip("'")
    except OSError:
        return {}
    return data


def _linux_flavour() -> str:
    """Which Linux archive this distro needs: ubuntu24, ubuntu22 or redhat.

    Intel ships one build per distro family and they are not interchangeable --
    they link against that release's system libraries. /etc/os-release is the
    portable way to ask; it is a shell-style key=value file present on every
    systemd distro.

    An unknown distro falls back to ubuntu24 (the newest) but the CALLER is
    told, because a silent wrong guess produces a binary that fails to load its
    own libraries, which reads as "OVAT is broken" rather than "your distro is
    not on the list".
    """
    data = _os_release()
    if not data:
        return "ubuntu24"

    ident = (data.get("ID") or "").lower()
    like = (data.get("ID_LIKE") or "").lower()
    version = (data.get("VERSION_ID") or "")

    if ident == "ubuntu" or "ubuntu" in like:
        return "ubuntu22" if version.startswith("22") else "ubuntu24"
    if ident in {"rhel", "centos", "fedora", "rocky", "almalinux"} or \
            "rhel" in like or "fedora" in like:
        return "redhat"
    return "ubuntu24"


#: Ubuntu releases Intel actually publishes a build for. Anything else gets
#: the newest one as a guess, and the user is TOLD, because the failure mode
#: is a binary that cannot load its own libraries -- which reads as "OVAT is
#: broken", not "your distro is not on the list".
_SUPPORTED_UBUNTU = ("22", "24")


def linux_support_note() -> str | None:
    """A warning for this distro, or None when it is one Intel builds for.

    Reported from Ubuntu 26.04: it was handed the ubuntu24 archive with no
    warning at all, and that binary cannot start there -- it wants
    libpython3.12.so.1.0, libxml2.so.2 and libtbb.so.12, none of which 26.04
    carries. The old code called this "the documented fallback" and documented
    it only in a docstring the user never sees.

    A note rather than a refusal: a guess that works is common (Mint, Pop,
    Debian derivatives all resolve to ubuntu24 and are usually fine), so
    blocking would break more people than it protects. Saying so costs
    nothing and turns a baffling crash into an expected one.
    """
    if sys.platform != "linux":
        return None
    data = _os_release()
    ident = (data.get("ID") or "").lower()
    like = (data.get("ID_LIKE") or "").lower()
    version = data.get("VERSION_ID") or ""

    if ident == "ubuntu":
        if not version.startswith(_SUPPORTED_UBUNTU):
            return (f"Ubuntu {version} has no OVMS build; installing the "
                    f"ubuntu24 one. If it will not start, that is why: it "
                    f"needs this release's system libraries. Use Ubuntu "
                    f"22.04 or 24.04 for a supported install.")
        return None
    if ident in {"rhel", "centos", "fedora", "rocky", "almalinux"} or \
            "rhel" in like or "fedora" in like:
        return None
    if "ubuntu" in like or "debian" in like:
        return (f"{ident or 'this distro'} is not one Intel builds for; "
                f"using the ubuntu24 archive, which usually works on "
                f"Ubuntu/Debian derivatives.")
    return (f"{ident or 'this distro'} is not a distro Intel publishes OVMS "
            f"for; trying the ubuntu24 archive. If it will not start, that "
            f"is why.")


def asset_for_platform(version: str = OVMS_VERSION) -> tuple | None:
    """(filename, url) for this OS, or None where OVMS does not exist.

    None means macOS, and it is not an error: Intel publishes Windows and
    Linux x86-64 only. The caller turns that into an explanation, not a
    failure.
    """
    if sys.platform == "darwin":
        return None
    if sys.platform == "win32":
        asset = f"ovms_windows_{version}_python_on.zip"
    else:
        asset = f"ovms_{_linux_flavour()}_{version}_python_on.tar.gz"
    return asset, _RELEASE_URL.format(version=version, asset=asset)


def installed_binary(root: str = DEFAULT_ROOT) -> str | None:
    """The ovms binary under `root`, if a usable install is already there."""
    for candidate in (os.path.join(root, _EXE),
                      os.path.join(root, "bin", _EXE)):
        if os.path.isfile(candidate):
            return candidate
    return None


#: "OpenVINO Model Server 2026.2.1.1122f03bf" -> 2026.2.1. The third part
#: must end at a dot, space or the end: an older build on the AI PC prints
#: "2026.2.5e9dcfc46", where "5e9dcfc46" is a commit hash, not a patch level.
_VERSION_LINE = re.compile(
    r"OpenVINO Model Server\s+(\d+\.\d+(?:\.\d+(?=[.\s]|$))?)")


def binary_version(binary: str, timeout: float = 15.0) -> str | None:
    """The release an ovms binary reports, e.g. "2026.2.1", or None.

    Asked of the binary itself, so it works for every install, including the
    ones made before OVAT knew to record a version and the ones a user
    unpacked by hand. Run under ovms_env(): measured on the AI PC, bare
    `ovms --version` exits 53 with no output on Windows because it cannot
    find its own DLLs, while under ovms_env() it prints the version.
    """
    import subprocess

    from ovat.core.model_server import ovms_env
    try:
        done = subprocess.run([binary, "--version"], capture_output=True,
                              text=True, timeout=timeout,
                              env=ovms_env(binary))
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    match = _VERSION_LINE.search(f"{done.stdout}\n{done.stderr}")
    return match.group(1) if match else None


def cannot_start(binary: str, timeout: float = 15.0) -> str | None:
    """Why this ovms cannot run on this machine, or None when it can.

    Linux only, where the answer is the loader's own line, "error while
    loading shared libraries: libpython3.12.so.1.0": OVMS is built for one
    Ubuntu release and needs that release's libraries."""
    import subprocess

    from ovat.core.model_server import ovms_env
    if sys.platform != "linux":
        return None
    try:
        done = subprocess.run([binary, "--version"], capture_output=True,
                              text=True, timeout=timeout,
                              env=ovms_env(binary))
    except (OSError, subprocess.SubprocessError, ValueError):
        return None                   # not the loader's doing: nothing claimed
    match = re.search(r"loading shared libraries: ([^:\n]+)", done.stderr)
    return f"it needs {match.group(1)}, which is not here" if match else None


#: SHA-256 of every archive of OVMS_VERSION. A hash served next to the archive
#: only catches a corrupt download: whoever can replace the archive can
#: replace that file too. These are compared against the code instead. Each
#: value is the release's own .sha256 file and also the digest GitHub's API
#: reports for the asset (both read 2026-11-16). Change them with
#: OVMS_VERSION; a test fails when an archive of that version has no entry.
_PINNED_SHA256 = {
    "ovms_windows_2026.4.1_python_on.zip":
        "aa79a0ae3b858356ba550978e397a8e8876a9d2706ffe4041b1dfd3f32cb8ce4",
    "ovms_ubuntu22_2026.4.1_python_on.tar.gz":
        "dad2d30e8151b2c03cadd8d269e38df0efc480129d1d4c9dcde689ea5f8dd167",
    "ovms_ubuntu24_2026.4.1_python_on.tar.gz":
        "92104f29d009fc365cd1031a6a6939b076aacffa01da206bfe2826d80d3ed5ee",
    "ovms_redhat_2026.4.1_python_on.tar.gz":
        "0509aafba5216fc5733017122c60fb24f60ca3602208531901b64eabf6506749",
}


def _expected_sha256(asset_url: str) -> str | None:
    """The checksum to hold the archive to, or None if there is none.

    The pinned version's archives are checked against _PINNED_SHA256. Any
    other version (`--version`) falls back to the checksum its release
    publishes. Upstream naming is inconsistent there: python_off ships
    `ovms_windows_..._python_off.zip.sha256` while python_on ships
    `ovms_windows_..._python_on.sha256` with no `.zip`, so both are tried.

    Only a 404 on both means "this release publishes no checksum" (None, and
    the install is reported as unverified). Any other failure raises: a
    request that was blocked or cut off must not turn a checked install into
    an unchecked one.
    """
    asset = asset_url.rsplit("/", 1)[-1]
    if asset in _PINNED_SHA256:
        return _PINNED_SHA256[asset]
    stem, _, _ = asset_url.rpartition(".")
    if asset_url.endswith(".tar.gz"):
        stem = asset_url[:-len(".tar.gz")]
    for url in (asset_url + ".sha256", stem + ".sha256"):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                text = response.read().decode("utf-8", "replace").strip()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                continue
            raise RuntimeError(
                f"could not fetch the checksum for {asset} (HTTP "
                f"{exc.code}); nothing was installed.") from exc
        except OSError as exc:
            raise RuntimeError(
                f"could not fetch the checksum for {asset}: {exc}. Nothing "
                f"was installed; check the connection and try again.") from exc
        # Files are either a bare digest or "<digest>  <filename>".
        digest = text.split()[0] if text.split() else ""
        if len(digest) == 64:
            return digest.lower()
    return None


def _download(url: str, target: str, on_progress=None) -> None:
    """Stream `url` to `target`, reporting (done, total) bytes as it goes.

    Proxies are deliberately HONOURED here, unlike the OVMS health check which
    bypasses them: reaching github.com from inside a corporate network is
    exactly what a proxy is for, whereas a request to localhost must never go
    through one.
    """
    # A STALL budget, not a deadline for the download. urlopen's timeout is
    # per socket operation, so it only fires when nothing arrives for that
    # long -- a slow but moving 185 MB transfer is never interrupted, however
    # many minutes it takes. That is the same shape as wait_until_ready's
    # stall clock, and the reason is the landmine written down there: a fixed
    # budget for an unbounded transfer cannot be set correctly, only set
    # wrong. 300 s rather than 60 because a congested or proxied link can go
    # quiet for a while and still be healthy, and the cost of waiting too long
    # on a genuinely dead connection is far smaller than failing a download
    # that was going to finish.
    with urllib.request.urlopen(url, timeout=300) as response:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        with open(target, "wb") as handle:
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                handle.write(chunk)
                done += len(chunk)
                if on_progress is not None:
                    on_progress(done, total)


def _is_safe_member(name: str) -> bool:
    """Reject absolute paths and ..\\ escapes before extracting.

    tarfile grew a `filter=` argument in 3.12, but this project supports 3.10,
    so the check is done by hand rather than left to the stdlib version that
    happens to be present.
    """
    if os.path.isabs(name) or name.startswith(("/", "\\")):
        return False
    parts = name.replace("\\", "/").split("/")
    return ".." not in parts


def _checked_tar_links(members: list) -> list:
    """The members safe to extract, or RuntimeError before anything is.

    _is_safe_member checks member NAMES only. A link member also has a
    TARGET, and nothing checked that: a symlink to ../../outside, or a
    hardlink to a file outside the staging folder, was extracted as is.
    Python's `tar` filter (3.12+) does not check link targets either, and on
    3.10/3.11 there is no filter at all, so this runs on every version.

    What the real archives hold (OVMS 2026.4.1, checked 2026-10-16): the
    Windows zip has no links. Each Linux tar.gz has 51-52 relative symlinks,
    all pointing inside the archive (libfoo.so -> libfoo.so.414), which OVMS
    needs, so links are kept rather than refused wholesale. The ubuntu22 and
    ubuntu24 archives also hold ONE absolute symlink,
        ovms/lib/python/openvino_tokenizers/lib/libopenvino_tokenizers.so
            -> /ovms/lib/libopenvino_tokenizers.so
    which is the path inside OVMS's Docker image and points at nothing on a
    normal machine. Absolute symlinks are therefore dropped, not refused:
    refusing would make `ovat setup` fail on Ubuntu, and a link to a path
    that does not exist does nothing that a missing link does not.

    Refused, the whole archive:
      - a symlink whose target, read from the link's own folder, leaves the
        archive (tar resolves a symlink against its own folder);
      - a hardlink whose target is absolute or leaves the archive (tar names
        a hardlink's target from the archive root, not the link's folder);
      - a link target, or a member, that passes THROUGH a symlink in the
        archive. A link to "." one level down makes "sub/x/.." mean
        something other than it reads, which is how a chain of links that
        each look harmless reaches outside.
    """
    def parts(path: str) -> list:
        return [p for p in path.replace("\\", "/").split("/")
                if p not in ("", ".")]

    symlinks = {"/".join(parts(m.name)) for m in members if m.issym()}

    def escapes(start: list, target: str) -> bool:
        """Walk `target` from the folder `start` one step at a time.

        Step by step, not posixpath.normpath: normpath folds "l2/.." away
        before anyone can see that l2 is a link, which is the trick above.
        """
        here = list(start)
        for step in parts(target):
            if here and "/".join(here) in symlinks:
                return True                     # passes through a link
            if step == "..":
                if not here:
                    return True                 # above the archive root
                here.pop()
            else:
                here.append(step)
        return False

    kept = []
    for m in members:
        name = parts(m.name)
        if any("/".join(name[:i]) in symlinks for i in range(1, len(name))):
            raise RuntimeError(
                f"Refusing this OVMS archive: {m.name} sits inside one of the "
                f"archive's own links. Nothing was installed.")
        if m.issym() or m.islnk():
            absolute = m.linkname.startswith(("/", "\\")) or os.path.isabs(
                m.linkname)
            if absolute and m.issym():
                continue                          # dropped, see the docstring
            start = name[:-1] if m.issym() else []
            if absolute or escapes(start, m.linkname):
                raise RuntimeError(
                    f"Refusing this OVMS archive: the link {m.name} points to "
                    f"{m.linkname}, outside the install folder. Nothing was "
                    f"installed.")
        kept.append(m)
    return kept


def _make_owner_writable(root: str) -> None:
    """Add the owner's write bit everywhere under `root`.

    OVMS ships its libraries AND their directories mode 0o555, and unlinking a
    file requires write permission on the file's PARENT DIRECTORY, not on the
    file. So the shutil.move below -- which falls back to copy-then-rmtree
    whenever staging and destination are on different filesystems, and /tmp
    usually is -- died for every non-root user with

        PermissionError: [Errno 13] Permission denied: 'libovms_shared.so'

    while root sailed through, because CAP_DAC_OVERRIDE ignores permission
    bits entirely. That is why this passed in Docker, in CI and in the
    maintainer's own container -- all of them root -- and failed for the first
    real user who ran it as themselves. Verified as uid 1001 on Ubuntu 24.04.

    Directories get +wx (descend and modify), files get +w. Symlinks are
    skipped: chmod follows them, so touching one would change the mode of
    whatever it points at instead.
    """
    def relax(path: str, is_dir: bool) -> None:
        if os.path.islink(path):
            return
        try:
            mode = os.stat(path).st_mode
            os.chmod(path, mode | (0o300 if is_dir else 0o200))
        except OSError:
            # Best effort; if permissions prevent updating attributes, any
            # subsequent move failure will raise with more specific context.
            pass

    relax(root, True)
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames:
            relax(os.path.join(dirpath, name), True)
        for name in filenames:
            relax(os.path.join(dirpath, name), False)


def _extract_tar(tf, staging: str, members) -> None:
    """Unpack a tar, pinning the extraction filter rather than inheriting it.

    Python's default changed under us. 3.14 makes `data` the default, and
    `data` REFUSES the absolute symlinks these archives contain, so the same
    code that worked on 3.12 raises AbsoluteLinkError on 3.14 -- reported from
    Ubuntu 26.04. Asking for `tar` explicitly keeps one behaviour across every
    version instead of tracking the interpreter's.

    Path traversal is already blocked earlier by _is_safe_member for names and
    _checked_tar_links for link targets, matching the safety guarantees `data`
    would otherwise provide.
    """
    # Force the owner's write bit ON before a single byte is written. This is
    # the fix, and it has to happen HERE rather than afterwards: OVMS ships
    # 0o555 DIRECTORIES, tarfile creates a directory before the members inside
    # it, and writing a file into a directory with no write bit fails outright.
    # The extraction itself raises, so any repair that runs after extractall
    # never executes -- which is exactly what an earlier attempt at this got
    # wrong, and why it still failed on a real archive while passing against a
    # synthetic one whose member ordering happened to avoid the case.
    #
    # Mutating members is deliberate over a filter= callable: it behaves
    # identically on 3.10 through 3.14, whereas the filter API arrived in 3.12
    # and was only partly backported.
    for member in members:
        member.mode |= 0o700 if member.isdir() else 0o600
    try:
        tf.extractall(staging, members=members, filter="tar")
    except TypeError:
        # Python 3.10/3.11 without the backport: no filter= parameter at all.
        tf.extractall(staging, members=members)


def _extract(archive: str, into: str) -> None:
    """Unpack, then flatten the archive's own top-level ovms/ directory.

    Every published archive contains a single `ovms/` folder. Extracting it
    verbatim under ~/.ovat/ovms would give ~/.ovat/ovms/ovms/bin/ovms, which
    the locator does not search. Flattening once here keeps the on-disk layout
    the same as a manual unpack: <root>/ovms.exe on Windows, <root>/bin/ovms
    on Linux.
    """
    staging = tempfile.mkdtemp(prefix="ovat-ovms-")
    try:
        if archive.endswith(".zip"):
            with zipfile.ZipFile(archive) as zf:
                members = [m for m in zf.namelist() if _is_safe_member(m)]
                zf.extractall(staging, members=members)
        else:
            with tarfile.open(archive, "r:gz") as tf:
                members = _checked_tar_links(
                    [m for m in tf.getmembers() if _is_safe_member(m.name)])
                _extract_tar(tf, staging, members)

        # Before anything is moved. The archive's own 0o555 directories would
        # otherwise make the move below fail for every non-root user.
        _make_owner_writable(staging)

        entries = os.listdir(staging)
        root = staging
        if len(entries) == 1 and os.path.isdir(os.path.join(staging, entries[0])):
            root = os.path.join(staging, entries[0])

        os.makedirs(into, exist_ok=True)
        for name in os.listdir(root):
            source = os.path.join(root, name)
            destination = os.path.join(into, name)
            if os.path.exists(destination):
                # Relax first: an EARLIER install left 0o555 directories here
                # too, so rmtree(ignore_errors=True) would quietly fail to
                # clear them and the move would then land on a non-empty path.
                # Silently doing nothing is the worst of the options.
                if os.path.isdir(destination):
                    _make_owner_writable(destination)
                    shutil.rmtree(destination)
                else:
                    os.remove(destination)
            shutil.move(source, destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _write_marker(root: str, version: str) -> None:
    """Record that OVAT put this OVMS here: which OVAT, which OVMS, when."""
    try:
        from importlib.metadata import version as package_version
        ovat_version = package_version("ovat")
    except Exception:
        ovat_version = None
    with open(os.path.join(root, MARKER), "w", encoding="utf-8") as f:
        json.dump({"ovat": ovat_version, "ovms": version,
                   "installed": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f)


def _never_delete(real: str) -> str | None:
    """Why `real` must never be deleted, even with the marker; or None.

    `real` is already resolved, so a symlink pointing at home is judged as
    home. These are the folders a slip of the keyboard is most likely to
    name, and deleting any of them would cost far more than an OVMS folder.
    """
    def same(a: str, b: str) -> bool:
        return os.path.normcase(a) == os.path.normcase(b)

    if same(os.path.dirname(real), real):
        return "it is the root of the filesystem"
    if same(real, os.path.realpath(os.path.expanduser("~"))):
        return "it is your home folder"
    if same(real, os.path.realpath(os.getcwd())):
        return "it is the current folder"
    if os.path.exists(os.path.join(real, ".git")):
        return "it holds a git repository"
    return None


def check_replaceable(root: str) -> str:
    """The resolved folder `--force` would delete, or RuntimeError if it may not.

    It may be deleted when it is missing, empty, or carries MARKER. The one
    exception is OVAT's own default folder holding an OVMS binary: installs
    made before the marker existed have none, and `ovat setup --force` is the
    upgrade path ovat setup and ovat doctor tell those users to take.
    """
    real = os.path.realpath(root)
    reason = _never_delete(real)
    if reason:
        raise RuntimeError(f"Will not replace {real}: {reason}.")
    if not os.path.exists(real):
        return real
    if not os.path.isdir(real):
        raise RuntimeError(f"Will not replace {real}: it is a file, not a "
                           f"folder.")
    if (not os.listdir(real)
            or os.path.isfile(os.path.join(real, MARKER))):
        return real
    default = os.path.realpath(DEFAULT_ROOT)
    if (os.path.normcase(real) == os.path.normcase(default)
            and installed_binary(real)):
        return real
    raise RuntimeError(
        f"Will not replace {real}: it does not look like an OVMS folder OVAT "
        f"installed (no {MARKER} file), so --force leaves it alone. Pick an "
        f"empty folder with --dest, or delete it yourself if it really is "
        f"an old OVMS.")


def install(root: str = DEFAULT_ROOT, version: str = OVMS_VERSION,
            force: bool = False, on_progress=None) -> tuple:
    """Put a usable OVMS under `root`. Returns (binary_path, what_happened).

    what_happened is 'already-installed', 'installed', or
    'installed-unverified' (a version other than the pinned one, whose
    release published no checksum, so there was nothing to check the archive
    against), so the CLI can say which without re-deriving it. Idempotent by default: running this twice is a no-op,
    which is what makes it safe to call from `serve` and from scripts.

    Raises RuntimeError on a checksum mismatch, and leaves nothing behind.
    """
    existing = installed_binary(root)
    if existing and not force:
        return existing, "already-installed"

    resolved = asset_for_platform(version)
    if resolved is None:
        raise RuntimeError("OVMS has no macOS build; nothing to install.")
    asset, url = resolved
    if force:
        # Before the download: a refusal should not cost 200 MB first.
        root = check_replaceable(root)
    # The marker says "everything in here is OVAT's". That is only true when
    # the folder starts out missing or empty, or is about to be wiped; an
    # install into a folder already holding other things gets no marker, so
    # a later --force cannot delete those things along with OVMS.
    owned = force or not os.path.isdir(root) or not os.listdir(root)

    workdir = tempfile.mkdtemp(prefix="ovat-dl-")
    archive = os.path.join(workdir, asset)
    try:
        # Before the download: a checksum that cannot be fetched should not
        # cost 200 MB first.
        expected = _expected_sha256(url)
        _download(url, archive, on_progress)
        if expected:
            digest = hashlib.sha256()
            with open(archive, "rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            actual = digest.hexdigest()
            if actual != expected:
                raise RuntimeError(
                    f"checksum mismatch for {asset}: expected {expected}, "
                    f"got {actual}. The download was corrupt or tampered "
                    f"with; nothing was installed.")

        if force and os.path.isdir(root):
            # Existing installations contain read-only 0o555 directories;
            # make entries owner-writable before recursive removal so --force
            # cleanly replaces the previous version rather than silently failing.
            _make_owner_writable(root)
            shutil.rmtree(root)
        _extract(archive, root)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    binary = installed_binary(root)
    if binary is None:
        raise RuntimeError(
            f"unpacked {asset} into {root} but found no {_EXE} afterwards; "
            f"the archive layout may have changed upstream.")
    if owned:
        _write_marker(root, version)
    if sys.platform != "win32":
        # tarfile preserves the executable bit, but a restrictive umask during
        # extraction can still land it non-executable.
        os.chmod(binary, os.stat(binary).st_mode | 0o111)
    # Installing without a checksum is allowed (see _expected_sha256), but it
    # must not look the same as a verified install: both used to return
    # "installed", so no caller could tell the user nothing was checked.
    return binary, "installed" if expected else "installed-unverified"
