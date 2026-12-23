# ovat/core/model_server.py
"""OVMS process lifecycle management: start, health-check, and stop.

Manages the OpenVINO Model Server subprocess (``subprocess.Popen``), polls
health/readiness endpoints over standard-library ``urllib``, and supports
clean model switching via ``stop()`` followed by ``start()`` so prior process
state and memory allocations are reclaimed cleanly.
"""
import ipaddress
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

# Where `ovat serve` records the OVMS process id. A pidfile is the classic
# daemon pattern: the starting process exits, but the NUMBER of the server
# process survives on disk, so a later `ovat serve --stop` can find and stop
# a server it did not start itself.
DEFAULT_PID_PATH = "ovms.pid"


def is_loopback(address: str) -> bool:
    """Does OVMS listening on `address` keep it on this machine only?

    OVMS takes a comma separated list, so every entry has to be loopback.
    "localhost" counts; any other host name does not, because it is not
    known what it resolves to.
    """
    for part in address.split(","):
        part = part.strip().strip("[]")
        if part.lower() == "localhost":
            continue
        try:
            if not ipaddress.ip_address(part).is_loopback:
                return False
        except ValueError:
            return False
    return True


def ovms_env(binary: str, base: dict | None = None) -> dict:
    """The environment OVMS needs to find its own libraries. What setupvars does.

    A module-level function, not inline in start(), so it can be TESTED and
    PROVED. It used to live inside start(), where the only way to exercise it
    was to launch a real server, so on Linux -- where nobody had run it -- the
    claim "OVAT sets the library paths for you" rested on nothing. A clean
    Ubuntu 24.04 container confirms the failure it prevents is real:

        ovms: error while loading shared libraries: libtbb.so.12:
        cannot open shared object file: No such file or directory

    WINDOWS. The python_on build -- the one the README insists on, because
    python_off cannot tool-call -- links python3xx.dll out of <ovms>/python,
    NOT the folder beside ovms.exe, so the "search the exe's own directory"
    rule never finds it. The process dies with 0xC0000135 before writing one
    byte, and `ovat serve` reported "exited without becoming ready" over an
    empty log. setupvars.bat sets PYTHONHOME and adds python/ and
    python/Scripts; all three happen here.

    LINUX. Same failure, different names and a different SHAPE: the archive
    puts the binary at <root>/bin/ovms and its .so files at <root>/lib, so the
    root is the directory ABOVE the binary, not the binary's own folder as on
    Windows. Getting that one level wrong is the whole bug.

    Every branch is guarded on the directory existing, so a layout that does
    not have it is left exactly as it was rather than pointed at nothing.
    """
    env = dict(os.environ if base is None else base)
    binary_dir = os.path.dirname(os.path.abspath(binary))
    if not os.path.isdir(binary_dir):
        return env

    extra = [binary_dir]
    python_home = os.path.join(binary_dir, "python")
    if os.path.isdir(python_home):
        extra += [python_home, os.path.join(python_home, "Scripts")]
        env["PYTHONHOME"] = python_home
    env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])

    if sys.platform != "win32":
        root = os.path.dirname(binary_dir)
        lib = os.path.join(root, "lib")
        if os.path.isdir(lib):
            env["LD_LIBRARY_PATH"] = os.pathsep.join(
                p for p in (lib, env.get("LD_LIBRARY_PATH", "")) if p)
            lib_python = os.path.join(lib, "python")
            if os.path.isdir(lib_python):
                env["PYTHONPATH"] = os.pathsep.join(
                    p for p in (lib_python, env.get("PYTHONPATH", "")) if p)
    return env


# What OVMS's own bare-metal guide (docs/deploying_server_baremetal.md, tag
# v2026.4.1) tells every Linux python_on user to run. The embedded Python runs
# against the SYSTEM python3 (Ubuntu) or python3.12 (RHEL 9.6), and the Linux
# archives ship neither Jinja2 nor MarkupSafe (checked in the archive listing).
# Without them OVMS loads fine, says "ready", then answers every chat request
# with a 400.
JINJA_PIP = 'pip3 install "Jinja2==3.1.6" "MarkupSafe==3.0.2"'
JINJA_PIP_RHEL = JINJA_PIP.replace("pip3 ", "pip3.12 ", 1)

# The line OVMS writes to its log at load time when it cannot apply the chat
# template. `ovat serve` looks for it, so the user hears about it at startup.
CHAT_TEMPLATE_LOG_LINE = "Chat template has not been loaded properly"


def chat_template_failed(log_path: str) -> bool:
    """Did OVMS log that it could not load the chat template?

    When it did, the server still reports ready but answers every
    /chat/completions request with a 400 ("Chat template not loaded
    correctly"), so serve checks this once the server is up. False when the
    log cannot be read.
    """
    try:
        with open(log_path, encoding="utf-8", errors="replace") as handle:
            return any(CHAT_TEMPLATE_LOG_LINE in line for line in handle)
    except OSError:
        return False


def _linked_python_minor(binary: str) -> str | None:
    """Which libpython the ovms binary was linked against, e.g. "3.12".

    Read from the binary's own bytes (the NEEDED name sits in its dynamic
    string table), so nothing is run. Measured on the 2026.4.1 archives:
    ubuntu24 and redhat name libpython3.12.so.1.0, ubuntu22 names
    libpython3.10.so.1.0. None when the file cannot be read or names none.
    """
    pattern = re.compile(rb"libpython(3\.\d+)\.so")
    try:
        with open(binary, "rb") as handle:
            tail = b""
            while True:
                chunk = handle.read(1 << 20)
                if not chunk:
                    return None
                found = pattern.search(tail + chunk)
                if found:
                    return found.group(1).decode("ascii")
                tail = chunk[-32:]
    except OSError:
        return None


def _find_system_python(name: str) -> str | None:
    """The system interpreter called `name`, or None.

    /usr/bin first: a virtualenv earlier on PATH is not the Python OVMS uses.
    """
    for candidate in (os.path.join("/usr/bin", name), shutil.which(name)):
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def jinja_status(binary: str) -> tuple[str, str]:
    """Can the system Python that OVMS embeds import Jinja2 and MarkupSafe?

    Returns (state, python) where state is:
      "n/a"      not Linux, or not a python_on layout (no <root>/lib/python)
      "ok"       that Python imported both
      "missing"  that Python ran and could not import one of them
      "unknown"  could not tell (no such Python found, it timed out, ...)
    `python` is the interpreter name, for the message ("python3.12").

    What this checks and what it does not. It starts the same-version system
    Python under ovms_env() (so a PYTHONPATH folder holding Jinja2 counts) and
    imports both modules. Not verified: that this is byte for byte the
    interpreter OVMS embeds; it is the one OVMS's libpython comes from, and
    ovms.log of a broken run printed sys.path entries under /usr/lib/python3.12.
    Windows is "n/a" on purpose: its python_on zip ships its own python folder
    with jinja2 3.1.6 and MarkupSafe 3.0.2 inside (checked in the listing).
    """
    if sys.platform != "linux":
        return "n/a", ""
    root = os.path.dirname(os.path.dirname(os.path.abspath(binary)))
    if not os.path.isdir(os.path.join(root, "lib", "python")):
        return "n/a", ""
    minor = _linked_python_minor(binary)
    name = f"python{minor}" if minor else "python3"
    exe = _find_system_python(name)
    if exe is None:
        return "unknown", name
    try:
        done = subprocess.run([exe, "-c", "import jinja2, markupsafe"],
                              capture_output=True, text=True, timeout=30,
                              env=ovms_env(binary))
    except (OSError, subprocess.SubprocessError, ValueError):
        return "unknown", name
    if done.returncode == 0:
        return "ok", name
    if "No module named" in done.stderr:
        return "missing", name
    return "unknown", name


def jinja_fix_lines(python: str = "python3") -> list[str]:
    """The fix, as plain lines: OVMS's own command, then a way around pip's refusal.

    The first line is OVMS's documented command. On Ubuntu 24.04 it fails with
    "externally-managed-environment" (PEP 668; measured with pip 24.0 on
    24.04.5), so the second form installs into a folder and points PYTHONPATH
    at it, which `ovat serve` passes on to OVMS (ovms_env keeps it).
    """
    from ovat.core.ovms_installer import _linux_flavour
    pip = JINJA_PIP_RHEL if _linux_flavour() == "redhat" else JINJA_PIP
    return [
        pip,
        f'If pip refuses ("externally-managed-environment"): {python} -m pip '
        f'install --target "$HOME/.ovat/pylibs" "Jinja2==3.1.6" '
        f'"MarkupSafe==3.0.2" and then export PYTHONPATH="$HOME/.ovat/pylibs" '
        f'before ovat serve',
    ]


class ModelServer:
    """Manages the OVMS process: start, wait-until-ready, stop."""

    def __init__(self, model_name: str, source_model: str | None = None,
                 model_repository_path: str = "models", device: str = "CPU",
                 port: int = 8000, tool_parser: str = "hermes3",
                 reasoning_parser: str | None = None,
                 task: str = "text_generation",
                 enable_prefix_caching: bool = True,
                 cache_size_gb: int | None = None,
                 max_prompt_len: int | None = None,
                 tool_guided_generation: bool = False,
                 bind_address: str = "127.0.0.1",
                 api_key: str | None = None,
                 binary: str = "ovms"):
        self.model_name = model_name
        # HF repository ID OVMS downloads when the model is not already on disk.
        self.source_model = source_model
        # Local folder containing model weights for OVMS to serve.
        self.model_repository_path = model_repository_path
        self.device = device
        self.port = port
        self.tool_parser = tool_parser
        self.reasoning_parser = reasoning_parser
        # The text_generation task enables OpenAI-compatible chat endpoints.
        self.task = task
        self.enable_prefix_caching = enable_prefix_caching
        self.cache_size_gb = cache_size_gb
        self.max_prompt_len = max_prompt_len
        self.tool_guided_generation = tool_guided_generation
        # Where OVMS listens. OVMS's own default is 0.0.0.0, every interface,
        # so leaving the flag out put the model on the whole network.
        self.bind_address = bind_address
        # None means OVMS asks for no key, as before. The key goes to OVMS in
        # a file (see start), never on the command line, where any user on
        # the machine can read it in the process list.
        self.api_key = api_key
        self._api_key_file: str | None = None
        # The resolved executable ("ovms" if on PATH, or a full path found by
        # ovms_locator). Launching by full path means no setupvars.bat needed.
        self.binary = binary
        self.process: subprocess.Popen | None = None

    @property
    def _host(self) -> str:
        """Where this server answers, as a client reaches it. A server bound
        to one address (--host 192.168.1.5) does not answer on localhost, so
        probing localhost never saw it ready."""
        address = (self.bind_address or "").strip()
        if address in ("", "0.0.0.0", "::", "[::]") or is_loopback(address):
            return "localhost"
        return f"[{address}]" if ":" in address and not address.startswith(
            "[") else address

    @property
    def base_url(self) -> str:
        return f"http://{self._host}:{self.port}/v3"

    @property
    def health_url(self) -> str:
        return f"http://{self._host}:{self.port}/v2/health/ready"

    @property
    def models_url(self) -> str:
        return f"http://{self._host}:{self.port}/v3/models"

    def already_serving(self) -> str | None:
        """Which model is already answering on this port, or None.

        WHY THIS EXISTS, and why it is not paranoia. On Windows two sockets
        can bind the SAME address and port unless one asks for
        SO_EXCLUSIVEADDRUSE: "without setting any options it is possible for
        two sockets to be bound to the same address and port"
        (learn.microsoft.com/en-us/windows/win32/winsock/
        using-so-reuseaddr-and-so-exclusiveaddruse). Linux answers EADDRINUSE
        instead, so this cannot happen there and was never noticed.

        Measured here: running `ovat serve` twice left TWO ovms.exe processes
        both LISTENING on 0.0.0.0:8000. The pidfile records only the second,
        so `ovat serve --stop` orphans the first permanently -- holding the
        port and 4 GB of RSS. Requests then land on whichever socket Windows
        picks, and the two servers need not be serving the same model: one
        such orphan was still serving an NPU model from an earlier session,
        which made a live test suite fail against a "running" server that was
        the wrong one. That is precisely the kind of intermittent, inexplicable
        failure this project keeps having to chase down.

        Returns the model name when possible, because "something is already
        there" and "the NPU model from this morning is already there" are
        different problems.
        """
        try:
            # Same proxy bypass as wait_until_ready: on a machine with
            # HTTP_PROXY set, a plain urlopen for localhost is routed to the
            # proxy and refused, which would report the port as free.
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}))
            with opener.open(self.models_url, timeout=2) as response:
                if response.status != 200:
                    return "an unidentified server"
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError):
            return None
        names = [item.get("id") for item in payload.get("data", [])
                 if item.get("id")]
        return ", ".join(names) if names else "an unidentified server"

    def why_it_ended(self) -> str:
        """The line of the log that says why OVMS ended, "" when none does.

        The FIRST error, with the line after it: OVMS reports the cause once
        and then every layer above it reports that something failed. Without
        any error line, the last thing written (the loader's complaint about
        a missing library is not in OVMS's own format)."""
        try:
            with open(self.log_path, encoding="utf-8",
                      errors="replace") as handle:
                lines = [x.strip() for x in handle if x.strip()]
        except (OSError, AttributeError):
            return ""
        for i, line in enumerate(lines):
            if "[error]" in line:
                # "[time][thread][module][error][file:line] what happened"
                what = re.sub(r"^(\[[^\]]*\])+\s*", "", line)
                after = [x for x in lines[i + 1:i + 4]
                         if not x.startswith("[")]
                return " ".join([what, *after])[:600]
        return lines[-1][:400] if lines else ""

    def start(self, log_path: str = "ovms.log",
              pid_path: str = DEFAULT_PID_PATH) -> None:
        """Launch OVMS in the background with configured serving flags."""
        # model_repository_path, source_model, and task are essential; without a
        # resolvable model, OVMS exits immediately after startup.
        cmd = [
            self.binary,
            "--rest_port", str(self.port),
            "--rest_bind_address", self.bind_address,
            "--model_repository_path", self.model_repository_path,
            "--model_name", self.model_name,
            "--task", self.task,
            "--target_device", self.device,
        ]
        # "auto" means "say nothing and let OVMS decide". OVMS inspects the
        # model's chat template at startup and picks the parser itself, but an
        # explicit --tool_parser always wins, so passing one unconditionally
        # made auto-detection unreachable. That matters for any family newer
        # than OVAT's own list: Qwen3.5 emits qwen3coder-shaped tool calls
        # (<function=..><parameter=..>), not hermes3 JSON, and OVMS ships no
        # qwen3_5 parser -- forcing hermes3 there decodes nothing at all.
        if self.tool_parser and self.tool_parser != "auto":
            cmd += ["--tool_parser", self.tool_parser]
        # A knob, not a constant: some OVMS builds/devices reject the flag,
        # and turning it off should be a YAML edit, not a code edit.
        if self.enable_prefix_caching:
            cmd += ["--enable_prefix_caching", "true"]
        if self.cache_size_gb:
            # int(), because OVMS declares cache_size as uint64 and its option
            # parser rejects "1.0" outright -- the server then exits before
            # logging anything, and serve could only report that it "exited
            # without becoming ready". Belt and braces with the config type:
            # this is also reached by callers constructing ModelServer
            # directly rather than through a WorkflowConfig.
            cmd += ["--cache_size", str(int(self.cache_size_gb))]
        if self.max_prompt_len:
            # Without this OVMS caps an NPU prompt at 1024 tokens and the
            # first agent turn fails with a Mediapipe graph error that names
            # neither the cap nor this flag. See ModelConfig for the measured
            # failure.
            cmd += ["--max_prompt_len", str(int(self.max_prompt_len))]
        if self.tool_guided_generation:
            # Constrains generation to the request's tool schema (XGrammar).
            # OVMS documents it as requiring a response parser; it has one
            # whenever tool_parser is set, which ModelConfig always derives.
            cmd += ["--enable_tool_guided_generation", "true"]
        if self.reasoning_parser:
            cmd += ["--reasoning_parser", self.reasoning_parser]
        # Only pass --source_model when configured so offline local models work.
        if self.source_model:
            cmd += ["--source_model", self.source_model]
        if self.api_key:
            cmd += ["--api_key_file", self._write_api_key_file()]
        # Send OVMS logs to a file rather than subprocess.PIPE to avoid
        # deadlocking OVMS once the OS pipe buffer (~64 KB) fills up.
        self.log_path = log_path
        self._log_file = open(log_path, "w", encoding="utf-8")
        try:
            # Give the child what setupvars.bat would have given it, so no
            # user has to source anything by hand.
            #
            # The binary's own folder is not enough. The python_on build --
            # which the README tells users to download, because python_off
            # cannot do tool calling -- links python3xx.dll out of
            # <ovms>/python, NOT the folder next to ovms.exe. Windows' "search
            # the exe's own directory first" rule therefore never finds it,
            # and the process dies instantly with 0xC0000135 DLL_NOT_FOUND,
            # before it can write one byte to the log. `ovat serve` reported
            # "OVMS exited without becoming ready" over an empty file.
            #
            # setupvars.bat sets PYTHONHOME and adds python/ and
            # python/Scripts; all three are needed and all three are done here.
            # Only when that folder EXISTS: a python_off install has no
            # python/ directory, and pointing PYTHONHOME at a missing path
            # would break the build that currently works.
            env = ovms_env(self.binary)
            # Windows console semantics: a child launched from a console is
            # ATTACHED to it. Closing that window sends CTRL_CLOSE_EVENT to every
            # attached process, and a Ctrl-C typed at the parent goes to the whole
            # process group. serve is meant to hand the prompt back and leave OVMS
            # running, so both of those would take the server down with the shell.
            # DETACHED_PROCESS gives OVMS no console to be attached to;
            # CREATE_NEW_PROCESS_GROUP puts it outside the parent's Ctrl-C group.
            # (This does NOT cover a parent inside a job object with
            # KILL_ON_JOB_CLOSE; that would need CREATE_BREAKAWAY_FROM_JOB.)
            # POSIX has no equivalent and subprocess REJECTS a non-zero value
            # there with ValueError, so off Windows it stays exactly 0.
            creationflags = 0
            if os.name == "nt":
                creationflags = (subprocess.DETACHED_PROCESS
                                 | subprocess.CREATE_NEW_PROCESS_GROUP)
            self.process = subprocess.Popen(
                cmd, stdout=self._log_file, stderr=subprocess.STDOUT, env=env,
                creationflags=creationflags,
            )
            # Record the pid so `ovat serve --stop` (a NEW process, long after this
            # one exited) can still find and stop the server.
            self.pid_path = pid_path
            with open(pid_path, "w", encoding="utf-8") as f:
                f.write(str(self.process.pid))
        except Exception:
            self.stop()
            raise

    # How long NOTHING may happen before we call it stalled. This is a stall
    # budget, not a deadline: it restarts every time the server makes visible
    # progress, so a download that keeps moving is never interrupted.
    #
    # There is deliberately no absolute cap. A first run has to fetch the
    # model, and that time is unbounded -- gigabytes over whatever link the
    # user has, which can be all night. The old code used a fixed 120s and so
    # could not survive even a fast first run (measured: ~185s for Qwen3.5-4B
    # on the AI PC). Raising the number does not fix the shape of the problem:
    # any fixed value is either too small for a slow link or too large to
    # notice a real hang. Watching progress instead is what curl does with
    # --speed-time/--speed-limit and wget with --read-timeout.
    DEFAULT_STALL_TIMEOUT = 300

    def _progress_marker(self) -> tuple:
        """A cheap fingerprint of "is anything still happening".

        The log file grows as OVMS reports what it is doing, and the model
        repository grows as bytes land on disk. Either moving means the server
        is alive and working, even when the health endpoint is still refusing
        connections. Both are wrapped in try/except because the log may not
        exist yet and the repository may not exist at all on a first run.
        """
        log_size = 0
        try:
            log_size = os.path.getsize(self.log_path)
        except OSError:
            pass
        repo_size = 0
        try:
            for root, _dirs, files in os.walk(self.model_repository_path):
                for name in files:
                    try:
                        repo_size += os.path.getsize(os.path.join(root, name))
                    except OSError:
                        pass
        except OSError:
            pass
        return (log_size, repo_size)

    def wait_until_ready(self, stall_timeout: float = DEFAULT_STALL_TIMEOUT,
                         on_progress=None, max_polls: int | None = None) -> bool:
        """Wait for OVMS to answer its health endpoint.

        Returns False only when the server EXITS, or when it makes no visible
        progress for `stall_timeout` seconds. A download that keeps advancing
        is waited on for as long as it takes.

        on_progress(elapsed_seconds) fires on every poll, so a caller can show
        that something is still happening; silence followed by a failure reads
        as a hang even when it was a download working normally.

        max_polls bounds the loop for tests, which drive a fake clock.
        """
        start = time.time()
        last_change = start
        marker = self._progress_marker()
        polls = 0
        while True:
            # If OVMS already exited, stop waiting. The reason is in the log
            # file (self.log_path) instead of being hidden.
            if self.process is not None and self.process.poll() is not None:
                self.forget_api_key_file()
                return False
            try:
                # An opener with an EMPTY ProxyHandler, not urlopen. urlopen
                # honours getproxies(), which reads HTTP_PROXY / ALL_PROXY from
                # the environment -- so on a work laptop behind a proxy or VPN
                # the check for http://localhost:8000 is routed out to that
                # proxy, which refuses it. OVMS would be serving perfectly and
                # `ovat serve` would report that it never came up.
                opener = urllib.request.build_opener(
                    urllib.request.ProxyHandler({}))
                with opener.open(self.health_url, timeout=2) as r:
                    if r.status == 200:
                        self.forget_api_key_file()
                        return True
            except (urllib.error.URLError, OSError):
                pass  # not up yet, keep waiting

            current = self._progress_marker()
            if current != marker:
                marker = current
                last_change = time.time()      # still working: reset the clock
            elif time.time() - last_change >= stall_timeout:
                self.forget_api_key_file()
                return False                   # nothing has moved: really stuck

            if on_progress is not None:
                on_progress(time.time() - start)
            polls += 1
            if max_polls is not None and polls >= max_polls:
                self.forget_api_key_file()
                return False
            time.sleep(2)

    def stop(self) -> None:
        """Stop OVMS: ask politely (SIGTERM), then force (SIGKILL).

        terminate() is only a REQUEST the process may ignore; kill() cannot be
        ignored. The finally makes sure the log file handle is released even if
        the process fights the whole way down; before this, a TimeoutExpired
        skipped the close() and leaked the handle.
        """
        try:
            if self.process:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()      # escalation: no more asking
                    self.process.wait()
                self.process = None
        finally:
            if getattr(self, "_log_file", None):
                self._log_file.close()
                self._log_file = None
            pid_path = getattr(self, "pid_path", None)
            if pid_path and os.path.exists(pid_path):
                os.remove(pid_path)
            self.forget_api_key_file()

    def _write_api_key_file(self) -> str:
        """Put the key in a file only this user can read; return its path.

        mkstemp creates the file with mode 0600 on POSIX. OVMS reads the
        first line once, while it parses its options at startup, so the file
        is only needed until the server is up (forget_api_key_file).
        """
        fd, path = tempfile.mkstemp(prefix="ovat-ovms-key-", suffix=".txt")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(self.api_key + "\n")
        self._api_key_file = path
        return path

    def forget_api_key_file(self) -> None:
        """Delete the key file. Safe to call more than once."""
        path, self._api_key_file = self._api_key_file, None
        if path and os.path.exists(path):
            os.remove(path)


def _pid_is_running(pid: int) -> bool:
    """Is this pid alive? Asked WITHOUT signalling anything.

    The obvious implementation is `os.kill(pid, 0)`, and on POSIX that is
    exactly right: signal 0 is the classic existence check and delivers
    nothing. On Windows it is a console grenade.

    Windows has no signals. CPython implements os.kill by mapping sig 0 and 1
    onto GenerateConsoleCtrlEvent, because signal.CTRL_C_EVENT == 0 and
    CTRL_BREAK_EVENT == 1. That call is not addressed to `pid` at all: it
    delivers Ctrl-C to EVERY process sharing the console. The caller, the
    shell it was typed into, and anything running above them.

    Measured on the AI PC: a single os.kill(pid, 0) killed both the probing
    process and its child with KeyboardInterrupt. Since the caller below
    polls this every 0.2s for wait_seconds, `ovat serve --stop` was firing
    roughly fifty console Ctrl-Cs, and a full `pytest -q` died with exit 137
    the moment it reached tests/test_model_server.py.

    psutil is a core dependency (pyproject) and answers the question by
    looking, not by poking.
    """
    try:
        import psutil
    except ImportError:
        # Without psutil, liveness cannot be verified safely; treating it as
        # alive avoids deleting a running server's pidfile.
        return True
    return psutil.pid_exists(pid)


def _pid_is_our_server(pid: int) -> bool:
    """Is this pid alive AND actually an ovms process?

    Separate from _pid_is_running on purpose. That one answers a general
    liveness question and has other callers; THIS one is the question to ask
    before signalling, because existence is not identity.

    A pidfile records a NUMBER. Once the process it named has gone, the OS is
    free to hand that number to something else -- explorer.exe, svchost, a
    database. Acting on existence alone therefore pointed `ovat serve --stop`
    at a stranger and killed it.

    Unknown status is treated conservatively as non-owned: without psutil or
    when inspection is denied, signaling is skipped.
    """
    try:
        import psutil
    except ImportError:
        return False
    if not psutil.pid_exists(pid):
        return False
    try:
        return "ovms" in psutil.Process(pid).name().lower()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def stop_from_pidfile(pid_path: str = DEFAULT_PID_PATH, wait_seconds: float = 10.0) -> str:
    """Stop an OVMS process recorded in a pidfile and return a status message.

    Designed for CLI invocations where the launching process has exited and only
    the pidfile remains. Uses SIGTERM followed by `wait_seconds` and SIGKILL.
    Missing pidfiles or already-stopped processes return informational status
    strings rather than raising exceptions.
    """
    if not os.path.exists(pid_path):
        return f"No pidfile at {pid_path}; nothing to stop (server not started here?)."
    try:
        # `with`, not a bare open(). CPython's refcounting happens to close
        # the temporary before os.remove() runs below, so this is correctness
        # by implementation detail rather than by contract -- and every other
        # file in this project opens with a context manager.
        with open(pid_path, encoding="utf-8") as handle:
            pid = int(handle.read().strip())
    except ValueError:
        os.remove(pid_path)
        return f"Pidfile {pid_path} was corrupt; removed it."

    def _alive() -> bool:
        return _pid_is_running(pid)

    if not _alive():
        os.remove(pid_path)
        return f"OVMS (pid {pid}) is not running; removed the stale pidfile."

    # Confirm the PID belongs to an ovms executable before signaling in case the
    # OS recycled the identifier to an unrelated process after a crash.
    if not _pid_is_our_server(pid):
        os.remove(pid_path)
        return (f"pid {pid} is running but is not an ovms process, so the "
                f"pidfile is stale and something else now owns that number. "
                f"Removed the pidfile and left that process alone.")

    os.kill(pid, signal.SIGTERM)    # ask politely first
    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        if not _alive():
            os.remove(pid_path)
            return f"Stopped OVMS (pid {pid})."
        time.sleep(0.2)
    # Windows has no SIGKILL (its SIGTERM already TerminateProcess-es), so
    # fall back to SIGTERM there; on Linux/macOS this is the real force-kill.
    os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    os.remove(pid_path)
    return f"OVMS (pid {pid}) ignored SIGTERM for {wait_seconds:.0f}s; killed it."
