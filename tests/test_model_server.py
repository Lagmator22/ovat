# tests/test_model_server.py
"""Tests for OVMS process lifecycle management (pidfiles, startup polling, and stop escalation)."""
import os
import subprocess
import sys

import pytest

from ovat.core import model_server
from ovat.core.model_server import ModelServer, stop_from_pidfile


class FakePopen:
    """A stand-in process: records what stop() did to it."""

    def __init__(self, pid=4242, stubborn=False):
        self.pid = pid
        self.stubborn = stubborn        # ignores terminate() like a hung OVMS
        self.terminated = False
        self.killed = False

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        # A stubborn process survives terminate(); only kill() ends it.
        if self.stubborn and not self.killed:
            raise subprocess.TimeoutExpired(cmd="ovms", timeout=timeout)
        return 0


def _server():
    return ModelServer(model_name="m", model_repository_path="models")


def _start_with_fake(monkeypatch, tmp_path, fake):
    # Patch Popen where model_server looks it up so start() launches the fake.
    monkeypatch.setattr("ovat.core.model_server.subprocess.Popen",
                        lambda *a, **k: fake)
    server = _server()
    log = str(tmp_path / "ovms.log")
    pid = str(tmp_path / "ovms.pid")
    server.start(log_path=log, pid_path=pid)
    return server, log, pid


def test_start_writes_the_pidfile(monkeypatch, tmp_path):
    server, _, pid_path = _start_with_fake(monkeypatch, tmp_path, FakePopen(pid=777))
    assert open(pid_path, encoding="utf-8").read() == "777"


def test_prefix_caching_is_a_knob_not_a_constant(monkeypatch, tmp_path):
    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        return FakePopen()

    monkeypatch.setattr("ovat.core.model_server.subprocess.Popen", fake_popen)

    on = ModelServer(model_name="m")                      # default: enabled
    on.start(log_path=str(tmp_path / "a.log"), pid_path=str(tmp_path / "a.pid"))
    assert "--enable_prefix_caching" in captured["cmd"]

    off = ModelServer(model_name="m", enable_prefix_caching=False)
    off.start(log_path=str(tmp_path / "b.log"), pid_path=str(tmp_path / "b.pid"))
    assert "--enable_prefix_caching" not in captured["cmd"]


def test_cache_size_is_passed_as_an_integer_not_a_float(monkeypatch, tmp_path):
    """OVMS declares cache_size as uint64 and rejects "1.0".

    This is not cosmetic. With a float the server never started at all:

        error parsing options: Argument '1.0' failed to parse

    and because OVMS exits before opening its log, `ovat serve` could only
    say "OVMS exited without becoming ready". Every value of
    ovms_cache_size_gb was broken, so the one setting offered as the remedy
    for a full KV cache could not be used.
    """
    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        return FakePopen()

    monkeypatch.setattr("ovat.core.model_server.subprocess.Popen", fake_popen)

    server = ModelServer(model_name="m", cache_size_gb=1)
    server.start(log_path=str(tmp_path / "c.log"),
                 pid_path=str(tmp_path / "c.pid"))
    cmd = captured["cmd"]
    value = cmd[cmd.index("--cache_size") + 1]
    assert value == "1", f"OVMS cannot parse {value!r}"
    assert "." not in value

    # A float reaching the constructor directly must not regrow the decimal
    # point either: this path does not go through the config's int field.
    loose = ModelServer(model_name="m", cache_size_gb=8.0)
    loose.start(log_path=str(tmp_path / "d.log"),
                pid_path=str(tmp_path / "d.pid"))
    cmd = captured["cmd"]
    assert cmd[cmd.index("--cache_size") + 1] == "8"


def _never_ready(monkeypatch):
    """Make the health probe always refuse.

    Without this these tests call the REAL health URL on the default port, so
    on a machine where `ovat serve` happens to be running OVMS answers 200 and
    wait_until_ready returns on the first poll -- the test then fails claiming
    the stall budget gave up instantly. Found on the AI PC, where three of
    these failed for exactly that reason. And with nothing listening they each
    burned a 2s connect timeout per poll, making the file take minutes.
    """
    def refuse(*args, **kwargs):
        raise OSError("no server in this test")
    # build_opener().open(), NOT urlopen: the proxy fix changed the call and
    # this guard was not updated, so the probe reached real localhost:8000. A
    # live OVMS answered 200 and wait_until_ready returned on the first poll;
    # with nothing listening it burned a 2s connect timeout per poll and hung
    # the file. Both halves of one dead patch.
    class _Opener:
        def open(self, *a, **k):
            return refuse(*a, **k)

    monkeypatch.setattr("ovat.core.model_server.urllib.request.build_opener",
                        lambda *a, **k: _Opener())
    monkeypatch.setattr("ovat.core.model_server.urllib.request.urlopen", refuse)


def test_a_python_on_ovms_gets_the_env_setupvars_would_give_it(monkeypatch, tmp_path):
    """The python_on OVMS build cannot start without its python folder.

    Measured on the AI PC, 2026-08-03. The README tells users to download the
    python_on archive -- correctly, because python_off cannot do tool calling
    at all -- and OVAT then could not launch it:

        ovms.exe --version  ->  exit -1073741515 (0xC0000135 DLL_NOT_FOUND)

    and `ovat serve` reported "OVMS exited without becoming ready" over a
    ZERO-BYTE log, because the process died before writing anything.

    The cause: python_on links python312.dll, which lives in <ovms>\\python\\,
    not beside ovms.exe. Prepending only the binary's own folder is therefore
    NOT "what setupvars.bat does", as the old comment claimed -- setupvars
    also sets PYTHONHOME and puts <ovms>\\python and <ovms>\\python\\Scripts
    on PATH.

    It went unnoticed because the machine that tested it had a python_off
    build installed elsewhere, and only became reachable once the locator was
    fixed to find the README's own <repo>/ovms folder.
    """
    from ovat.core.model_server import ModelServer

    ovms_dir = tmp_path / "ovms"
    (ovms_dir / "python" / "Scripts").mkdir(parents=True)
    exe = ovms_dir / "ovms.exe"
    exe.write_text("")

    captured = {}

    class FakePopen:
        pid = 1

    def fake_popen(cmd, env=None, **kwargs):
        captured["env"] = env
        return FakePopen()

    monkeypatch.setattr("ovat.core.model_server.subprocess.Popen", fake_popen)
    server = ModelServer(model_name="m", binary=str(exe))
    server.start(log_path=str(tmp_path / "l.log"), pid_path=str(tmp_path / "p.pid"))

    path = captured["env"]["PATH"]
    assert str(ovms_dir) in path                       # the binary's own folder
    assert str(ovms_dir / "python") in path, \
        "python_on needs <ovms>/python on PATH for python3xx.dll"
    assert str(ovms_dir / "python" / "Scripts") in path
    assert captured["env"].get("PYTHONHOME") == str(ovms_dir / "python")


def test_a_python_off_ovms_is_left_alone(monkeypatch, tmp_path):
    """No python folder means a C++-only build: do not invent PYTHONHOME.

    Setting it unconditionally would point a python_off server at a directory
    that does not exist, which is a new way to break the build that currently
    works.
    """
    from ovat.core.model_server import ModelServer

    ovms_dir = tmp_path / "ovms"
    ovms_dir.mkdir()
    exe = ovms_dir / "ovms.exe"
    exe.write_text("")
    captured = {}

    class FakePopen:
        pid = 1

    monkeypatch.setattr("ovat.core.model_server.subprocess.Popen",
                        lambda cmd, env=None, **k: captured.update(env=env) or FakePopen())
    server = ModelServer(model_name="m", binary=str(exe))
    server.start(log_path=str(tmp_path / "l.log"), pid_path=str(tmp_path / "p.pid"))
    assert "PYTHONHOME" not in captured["env"]


def test_a_download_that_keeps_moving_is_never_timed_out(monkeypatch, tmp_path):
    """No absolute cap: a model download can legitimately take all night.

    The old 120s cap could not cover even a fast first run. Measured on the
    AI PC, 2026-08-03, serving Qwen3.5-4B from scratch: ~185s needed against
    that 120s cap, so `ovat serve` could not succeed on any machine that had
    to download -- i.e. every new machine.

    Raising the number is not the fix either. Download time is unbounded: it
    depends on the link, and on a slow one this is hours. Any fixed value is
    either too small for a slow link or so large it is useless for detecting
    a genuine hang. This is the same reason curl grew --speed-time/-limit and
    wget grew --read-timeout: watch PROGRESS, not elapsed time.

    So the clock only runs while nothing is happening. Here the server keeps
    writing to its log, so it must still be waiting after well past any fixed
    cap would have fired.
    """
    from ovat.core.model_server import ModelServer

    server = ModelServer(model_name="m")
    server.process = None
    _never_ready(monkeypatch)
    log = tmp_path / "ovms.log"
    log.write_text("start")
    server.log_path = str(log)

    ticks = {"n": 0}
    clock = {"t": 0.0}

    def fake_sleep(seconds):
        clock["t"] += seconds
        ticks["n"] += 1
        # Still downloading: the log grows on every poll.
        log.write_text("x" * (ticks["n"] * 1000))

    monkeypatch.setattr("ovat.core.model_server.time.sleep", fake_sleep)
    monkeypatch.setattr("ovat.core.model_server.time.time", lambda: clock["t"])

    # A 60s stall budget, but progress every poll, so it must run far past it.
    server.wait_until_ready(stall_timeout=60, max_polls=200)
    # The real assertion is about TIME, not poll count: it kept waiting for
    # simulated minutes, well beyond both the 60s stall budget and the old
    # 120s hard cap, purely because the download kept moving.
    assert clock["t"] > 300, (
        f"gave up after {clock['t']}s despite continuous progress; a stall "
        f"budget must not behave like a deadline")


def test_a_genuinely_stalled_server_still_gives_up(monkeypatch, tmp_path):
    """The other half: no progress at all must not wait forever."""
    from ovat.core.model_server import ModelServer

    server = ModelServer(model_name="m")
    server.process = None
    _never_ready(monkeypatch)
    log = tmp_path / "ovms.log"
    log.write_text("start")          # never grows again
    server.log_path = str(log)

    clock = {"t": 0.0}
    monkeypatch.setattr("ovat.core.model_server.time.sleep",
                        lambda s: clock.__setitem__("t", clock["t"] + s))
    monkeypatch.setattr("ovat.core.model_server.time.time", lambda: clock["t"])

    assert server.wait_until_ready(stall_timeout=60) is False
    assert clock["t"] < 200, "waited far longer than the stall budget"


def test_readiness_reports_progress_while_it_waits(monkeypatch, tmp_path):
    """Silence then a failure reads as a hang, not as a download."""
    from ovat.core.model_server import ModelServer

    server = ModelServer(model_name="m")
    server.process = None
    _never_ready(monkeypatch)
    server.log_path = str(tmp_path / "missing.log")
    seen = []
    clock = {"t": 0.0}
    monkeypatch.setattr("ovat.core.model_server.time.sleep",
                        lambda s: clock.__setitem__("t", clock["t"] + s))
    monkeypatch.setattr("ovat.core.model_server.time.time", lambda: clock["t"])
    server.wait_until_ready(stall_timeout=10,
                            on_progress=lambda elapsed: seen.append(elapsed))
    assert seen, "wait_until_ready never reported progress"


def test_tool_parser_auto_lets_ovms_choose(monkeypatch, tmp_path):
    """`auto` must OMIT --tool_parser, not pass the string "auto".

    OVMS reads the model's chat template at startup and picks the right
    parser itself, but only when the flag is absent -- an explicit value
    always wins. OVAT passed --tool_parser unconditionally, so a config that
    still said "hermes3" would override a correct auto-detection with a wrong
    parser and tool calls would silently stop being decoded.

    This is not hypothetical. Qwen3.5 emits

        <tool_call><function=name><parameter=k>v</parameter></function></tool_call>

    which is the qwen3coder shape, NOT hermes3's JSON body. OVMS ships no
    qwen3_5 parser at all, so letting the server decide is the only forward
    compatible answer for a family newer than OVAT's own parser list.
    """
    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        return FakePopen()

    monkeypatch.setattr("ovat.core.model_server.subprocess.Popen", fake_popen)

    auto = ModelServer(model_name="m", tool_parser="auto")
    auto.start(log_path=str(tmp_path / "a.log"), pid_path=str(tmp_path / "a.pid"))
    assert "--tool_parser" not in captured["cmd"]
    assert "auto" not in captured["cmd"]           # never passed as a value

    explicit = ModelServer(model_name="m", tool_parser="hermes3")
    explicit.start(log_path=str(tmp_path / "b.log"), pid_path=str(tmp_path / "b.pid"))
    assert "--tool_parser" in captured["cmd"]      # an override still works
    assert "hermes3" in captured["cmd"]


def test_creation_flags_detach_ovms_on_windows_only(monkeypatch, tmp_path):
    """serve must leave OVMS running after the console that started it goes.

    On Windows a child is attached to the parent's console, so closing the
    window or Ctrl-C would take OVMS with it. Off Windows the value must stay
    0: subprocess raises ValueError on POSIX for any non-zero creationflags,
    so getting this wrong breaks `ovat serve` on Linux, not just Windows.
    """
    captured = {}

    def fake_popen(cmd, **kwargs):
        captured.update(kwargs)
        return FakePopen()

    monkeypatch.setattr("ovat.core.model_server.subprocess.Popen", fake_popen)

    monkeypatch.setattr("ovat.core.model_server.os.name", "posix")
    _server().start(log_path=str(tmp_path / "a.log"),
                    pid_path=str(tmp_path / "a.pid"))
    assert captured["creationflags"] == 0

    # The real Win32 values; they do not exist as attributes off Windows,
    # which is why the lookup has to stay inside the os.name guard.
    monkeypatch.setattr("ovat.core.model_server.os.name", "nt")
    monkeypatch.setattr("ovat.core.model_server.subprocess.DETACHED_PROCESS",
                        0x00000008, raising=False)
    monkeypatch.setattr(
        "ovat.core.model_server.subprocess.CREATE_NEW_PROCESS_GROUP",
        0x00000200, raising=False)
    _server().start(log_path=str(tmp_path / "b.log"),
                    pid_path=str(tmp_path / "b.pid"))
    assert captured["creationflags"] == 0x00000008 | 0x00000200


def test_stop_polite_path_closes_log_and_removes_pidfile(monkeypatch, tmp_path):
    fake = FakePopen()
    server, log_path, pid_path = _start_with_fake(monkeypatch, tmp_path, fake)
    server.stop()
    assert fake.terminated and not fake.killed     # SIGTERM was enough
    assert server._log_file is None                # handle released
    assert not os.path.exists(pid_path)            # no stale pidfile left


def test_stop_escalates_to_kill_and_still_cleans_up(monkeypatch, tmp_path):
    fake = FakePopen(stubborn=True)
    server, log_path, pid_path = _start_with_fake(monkeypatch, tmp_path, fake)
    server.stop()
    assert fake.terminated and fake.killed         # asked, then forced
    # The old bug: TimeoutExpired skipped the close and leaked the handle.
    assert server._log_file is None
    assert not os.path.exists(pid_path)


# stop_from_pidfile: the `ovat serve --stop` path, against a real process

def test_stop_from_pidfile_stops_a_real_process(tmp_path, monkeypatch):
    # Stubbed because this test covers signaling rather than identity. The
    # stand-in is a Python sleeper process, which the identity probe correctly
    # declines to treat as a managed ovms server (tested separately).
    monkeypatch.setattr("ovat.core.model_server._pid_is_our_server",
                        lambda pid: True)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    pid_path = str(tmp_path / "ovms.pid")
    with open(pid_path, "w", encoding="utf-8") as f:
        f.write(str(proc.pid))

    # This sleeper is a child process, and a dead-but-unreaped zombie child
    # still answers os.kill(pid, 0) as alive. Spawn a reaper thread so the
    # process exits cleanly instead of polling until timeout.
    import threading
    threading.Thread(target=proc.wait, daemon=True).start()

    message = stop_from_pidfile(pid_path)

    assert "Stopped" in message
    assert proc.wait(timeout=5) is not None        # it is really gone
    assert not os.path.exists(pid_path)


def test_liveness_never_sends_signal_zero(tmp_path, monkeypatch):
    """`os.kill(pid, 0)` is the classic POSIX existence check that sends
    nothing. On Windows it is a console grenade.

    Windows has no signals, so CPython maps os.kill(pid, sig) onto
    GenerateConsoleCtrlEvent whenever sig is 0 or 1, because
    signal.CTRL_C_EVENT == 0 and CTRL_BREAK_EVENT == 1. The call therefore
    delivers Ctrl-C to EVERY process attached to the console, not to `pid`:
    the caller, the shell it was typed into, and any test runner above it.

    Measured on the AI PC: one os.kill(pid, 0) killed both the probe process
    and its child with KeyboardInterrupt, and because the stale-check below
    polls every 0.2s for wait_seconds, `ovat serve --stop` fired about fifty
    of them. It is why a full `pytest -q` died with exit 137 the moment it
    reached this file, and it took the developer's shell with it.

    os.kill is stubbed here so the test is safe to RUN while red: it records
    the signals the code would have sent instead of sending them.

    The stub records the CALLER, and only OVAT's own frames are asserted on.
    psutil.pid_exists() legitimately uses os.kill(pid, 0) on POSIX, where it
    really is the harmless existence check; the danger is Windows-only, and
    psutil uses a different mechanism there. Patching os.kill catches psutil
    too, so without the caller filter this test failed on macOS and Linux
    while passing on the one platform the bug actually affects, which is the
    worst possible way round.
    """
    # Identity probe stubbed so the test isolates signal selection.
    monkeypatch.setattr("ovat.core.model_server._pid_is_our_server",
                        lambda pid: True)
    import sys

    calls = []

    def recording_kill(pid, sig):
        calls.append((pid, sig, sys._getframe(1).f_code.co_filename))

    monkeypatch.setattr(model_server.os, "kill", recording_kill)

    pid_path = tmp_path / "ovms.pid"
    # Current interpreter PID is guaranteed live so the liveness probe runs.
    pid_path.write_text(str(os.getpid()), encoding="utf-8")

    stop_from_pidfile(str(pid_path), wait_seconds=0)

    signals_sent = [sig for _pid, sig, caller in calls
                    if caller.endswith("model_server.py")]
    assert 0 not in signals_sent, (
        "liveness was probed with signal 0, which is CTRL_C_EVENT on Windows "
        "and Ctrl-Cs the whole console")
    # It must still have done its job, or the assertion above is vacuous.
    assert signals_sent, "no signal reached the process at all"
    assert 1 not in signals_sent, "signal 1 is CTRL_BREAK_EVENT on Windows"


def test_a_live_pid_reads_as_running_and_a_dead_one_does_not():
    """The general liveness probe keeps its general meaning.

    The identity check deliberately did NOT move in here: this function has
    other callers that only want to know whether a pid exists. It lives in
    _pid_is_our_server, which is the question asked before signalling.
    """
    assert model_server._pid_is_running(os.getpid()) is True

    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    assert model_server._pid_is_running(dead.pid) is False


def test_stop_from_pidfile_refuses_to_kill_a_process_that_is_not_ovms(tmp_path):
    """End to end: a recycled pid is left alone and the pidfile cleaned up."""
    pid_file = tmp_path / "ovms.pid"
    # This interpreter: alive, and definitely not ovms.
    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    message = stop_from_pidfile(str(pid_file))
    assert "not an ovms process" in message
    assert not pid_file.exists()            # stale file cleaned up
    assert os.getpid()                       # current process remains untouched


def test_stop_from_pidfile_missing_file_is_a_calm_message(tmp_path):
    message = stop_from_pidfile(str(tmp_path / "nope.pid"))
    assert "nothing to stop" in message


def test_stop_from_pidfile_stale_pid_removes_the_file(tmp_path):
    # A pid that is certainly dead: spawn something and let it finish first.
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    pid_path = str(tmp_path / "ovms.pid")
    with open(pid_path, "w", encoding="utf-8") as f:
        f.write(str(proc.pid))

    message = stop_from_pidfile(pid_path)

    assert "not running" in message
    assert not os.path.exists(pid_path)


def test_stop_from_pidfile_corrupt_file_is_removed(tmp_path):
    pid_path = str(tmp_path / "ovms.pid")
    with open(pid_path, "w", encoding="utf-8") as f:
        f.write("not-a-number")
    assert "corrupt" in stop_from_pidfile(pid_path)
    assert not os.path.exists(pid_path)


def test_ovat_never_passes_signal_zero_or_one_anywhere():
    """A source-level backstop for the whole module.

    The behavioural test above only covers stop_from_pidfile. Signals 0 and 1
    are CTRL_C_EVENT and CTRL_BREAK_EVENT on Windows, so ANY os.kill with
    either value is a console grenade wherever it appears, and the next one
    would be just as invisible from a POSIX machine as the last one was.
    """
    import re
    from pathlib import Path

    source = Path(model_server.__file__).read_text(encoding="utf-8")
    # Strip comments and docstrings: this file EXPLAINS the bug at length.
    code = re.sub(r"#.*", "", source)
    code = re.sub(r'"""[\s\S]*?"""', "", code)
    for match in re.finditer(r"os\.kill\([^,]+,\s*([^)]+)\)", code):
        argument = match.group(1).strip()
        assert argument not in {"0", "1"}, (
            f"os.kill(..., {argument}) sends a console Ctrl-C on Windows")


def test_the_health_check_bypasses_os_proxies(monkeypatch, tmp_path):
    """A corporate proxy must not be consulted for a localhost health check.

    urllib.request.urlopen honours getproxies(), which reads HTTP_PROXY /
    ALL_PROXY from the environment. On a work laptop behind a proxy or VPN,
    the check for http://localhost:8000 gets routed OUT to that proxy, which
    refuses it -- so OVMS is serving perfectly and `ovat serve` reports it
    never came up. An opener built with an empty ProxyHandler never consults
    them.
    """
    from ovat.core.model_server import ModelServer

    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("ALL_PROXY", "http://proxy.invalid:3128")

    seen = {}

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class FakeOpener:
        def open(self, url, timeout=None):
            seen["url"] = url
            return FakeResponse()

    def fake_build_opener(*handlers):
        seen["handlers"] = handlers
        return FakeOpener()

    monkeypatch.setattr("ovat.core.model_server.urllib.request.build_opener",
                        fake_build_opener)
    server = ModelServer(model_name="m")
    server.process = None
    server.log_path = str(tmp_path / "ovms.log")   # start() normally sets this
    assert server.wait_until_ready(stall_timeout=5) is True
    # A ProxyHandler was installed, and it was built with NO proxies.
    handlers = seen.get("handlers") or ()
    assert any(type(h).__name__ == "ProxyHandler" for h in handlers), \
        "no ProxyHandler: OS proxy settings would still apply to localhost"


def test_a_recycled_pid_is_not_killed(monkeypatch, tmp_path):
    """pid_exists() alone will happily point SIGKILL at a stranger.

    If the machine crashed and OVMS died, the OS is free to hand that pid to
    something else -- explorer.exe, svchost, a database. `ovat serve --stop`
    read the number out of ovms.pid, saw pid_exists() say True, and killed
    whatever now owns it. The pidfile records a number, not an identity, so the
    identity has to be checked before signalling.
    """
    from ovat.core import model_server

    class NotOvms:
        def name(self):
            return "explorer.exe"

    fake_psutil = type("psutil", (), {
        "pid_exists": staticmethod(lambda pid: True),
        "Process": staticmethod(lambda pid: NotOvms()),
        "NoSuchProcess": type("NoSuchProcess", (Exception,), {}),
        "AccessDenied": type("AccessDenied", (Exception,), {}),
    })
    monkeypatch.setitem(__import__("sys").modules, "psutil", fake_psutil)

    assert model_server._pid_is_our_server(4242) is False, \
        "a live process that is NOT ovms was claimed as our server"


def test_ovms_env_points_at_the_lib_dir_beside_the_binary_on_linux(tmp_path,
                                                                   monkeypatch):
    """The Linux archive puts .so files one level ABOVE the binary's folder.

    Measured in a clean ubuntu:24.04 container: without LD_LIBRARY_PATH the
    binary dies with "libtbb.so.12: cannot open shared object file" before
    logging anything. Getting the level wrong is the whole bug -- <root>/lib,
    not <root>/bin/lib.
    """
    from ovat.core.model_server import ovms_env

    monkeypatch.setattr(sys, "platform", "linux")
    root = tmp_path / "ovms"
    (root / "bin").mkdir(parents=True)
    (root / "lib" / "python").mkdir(parents=True)
    binary = root / "bin" / "ovms"
    binary.write_text("", encoding="utf-8")

    env = ovms_env(str(binary), base={})
    assert env["LD_LIBRARY_PATH"].split(os.pathsep)[0] == str(root / "lib")
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(root / "lib" / "python")


def test_ovms_env_keeps_any_library_path_the_user_already_had(tmp_path,
                                                              monkeypatch):
    """Prepend, never replace: clobbering LD_LIBRARY_PATH would break whatever
    else the caller's shell needed."""
    from ovat.core.model_server import ovms_env

    monkeypatch.setattr(sys, "platform", "linux")
    root = tmp_path / "ovms"
    (root / "bin").mkdir(parents=True)
    (root / "lib").mkdir()
    binary = root / "bin" / "ovms"
    binary.write_text("", encoding="utf-8")

    env = ovms_env(str(binary), base={"LD_LIBRARY_PATH": "/opt/mine"})
    assert env["LD_LIBRARY_PATH"] == f"{root / 'lib'}{os.pathsep}/opt/mine"


def test_ovms_env_leaves_a_layout_without_lib_alone(tmp_path, monkeypatch):
    """A build with no lib/ must not get a variable pointing at nothing."""
    from ovat.core.model_server import ovms_env

    monkeypatch.setattr(sys, "platform", "linux")
    binary = tmp_path / "ovms"
    binary.write_text("", encoding="utf-8")

    env = ovms_env(str(binary), base={})
    assert "LD_LIBRARY_PATH" not in env


# --- refusing to start a second server on an occupied port -------------------
#
# WINDOWS ONLY, and invisible everywhere else. Two sockets can bind the same
# address and port on Windows unless one asks for SO_EXCLUSIVEADDRUSE --
# "without setting any options it is possible for two sockets to be bound to
# the same address and port" (learn.microsoft.com, Using SO_REUSEADDR and
# SO_EXCLUSIVEADDRUSE). Linux answers EADDRINUSE, so nothing here ever showed.
#
# Measured: `ovat serve` twice left two ovms.exe both LISTENING on
# 0.0.0.0:8000, with the pidfile naming only the second, so `--stop` orphaned
# the first holding the port and 4 GB. One such orphan was serving a different
# model from an earlier session, and a live test run then failed against a
# "running" server that was the wrong one.

def _fake_models_endpoint(monkeypatch, payload=None, status=200, boom=None):
    """Point ModelServer's HTTP probe at a canned /v3/models response."""
    import json as _json

    class _Response:
        status = None

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return _json.dumps(payload or {}).encode("utf-8")

    class _Opener:
        def open(self, *a, **k):
            if boom is not None:
                raise boom
            response = _Response()
            response.status = status
            return response

    monkeypatch.setattr("ovat.core.model_server.urllib.request.build_opener",
                        lambda *a, **k: _Opener())


def test_already_serving_names_the_model_on_the_port(monkeypatch):
    _fake_models_endpoint(monkeypatch, {"data": [{"id": "Qwen3.5-4B-int4-ov"}]})
    assert ModelServer(model_name="m").already_serving() == "Qwen3.5-4B-int4-ov"


def test_already_serving_is_none_when_the_port_is_free(monkeypatch):
    _fake_models_endpoint(monkeypatch, boom=OSError("nothing listening"))
    assert ModelServer(model_name="m").already_serving() is None


def test_already_serving_says_something_when_the_reply_is_not_a_model_list(
        monkeypatch):
    """A port answering with something else is still an occupied port."""
    _fake_models_endpoint(monkeypatch, {"data": []})
    assert ModelServer(model_name="m").already_serving() == \
        "an unidentified server"
def test_max_prompt_len_reaches_the_command_line(monkeypatch, tmp_path):
    """Without it OVMS caps an NPU prompt at 1024 tokens.

    MEASURED on an AI PC serving Qwen3-8B-int4-cw-ov on NPU: the first agent
    message came back as a Mediapipe graph failure -- "Input length exceeds
    the maximum allowed length" -- naming neither the cap nor the flag that
    raises it. The flag was documented in two comments and passed by nothing,
    so NPU serving could not answer a single agent question.
    """
    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        return FakePopen()

    monkeypatch.setattr("ovat.core.model_server.subprocess.Popen", fake_popen)

    server = ModelServer(model_name="m", device="NPU", max_prompt_len=4096)
    server.start(log_path=str(tmp_path / "n.log"),
                 pid_path=str(tmp_path / "n.pid"))
    cmd = captured["cmd"]
    assert "--max_prompt_len" in cmd
    assert cmd[cmd.index("--max_prompt_len") + 1] == "4096"


def test_max_prompt_len_is_omitted_when_unset(monkeypatch, tmp_path):
    """An absent flag leaves OVMS's own default in charge, which is right
    everywhere except NPU."""
    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        return FakePopen()

    monkeypatch.setattr("ovat.core.model_server.subprocess.Popen", fake_popen)

    ModelServer(model_name="m").start(log_path=str(tmp_path / "o.log"),
                                      pid_path=str(tmp_path / "o.pid"))
    assert "--max_prompt_len" not in captured["cmd"]


def test_tool_guided_generation_reaches_the_command_line(monkeypatch, tmp_path):
    """OVMS has had --enable_tool_guided_generation since July 2025 (it is in
    the 2026.2.1 parameter table): it constrains generation to the request's
    tool schema with XGrammar. OVAT never passed it, while the AI PC measured
    Qwen3.5 writing malformed <parameter> markup 4 times in 5. Off unless
    asked for: whether it fixes that is an A/B still to run."""
    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        return FakePopen()

    monkeypatch.setattr("ovat.core.model_server.subprocess.Popen", fake_popen)

    ModelServer(model_name="m").start(log_path=str(tmp_path / "a.log"),
                                      pid_path=str(tmp_path / "a.pid"))
    assert "--enable_tool_guided_generation" not in captured["cmd"]

    ModelServer(model_name="m", tool_guided_generation=True).start(
        log_path=str(tmp_path / "b.log"), pid_path=str(tmp_path / "b.pid"))
    cmd = captured["cmd"]
    assert cmd[cmd.index("--enable_tool_guided_generation") + 1] == "true"


# --- who can reach the server ----------------------------------------------
#
# OVMS's parameter table: rest_bind_address "Default: all interfaces:
# 0.0.0.0", and without api_key_file or API_KEY "requests will not require
# authorization". serve passed neither, so the model was open to the network.


def _captured_cmd(monkeypatch, tmp_path, **kwargs):
    captured = {}

    def fake_popen(cmd, **popen_kwargs):
        captured["cmd"] = cmd
        return FakePopen()

    monkeypatch.setattr("ovat.core.model_server.subprocess.Popen", fake_popen)
    server = ModelServer(model_name="m", **kwargs)
    server.start(log_path=str(tmp_path / "k.log"),
                 pid_path=str(tmp_path / "k.pid"))
    return server, captured["cmd"]


def test_ovms_listens_on_this_machine_only_by_default(monkeypatch, tmp_path):
    _server, cmd = _captured_cmd(monkeypatch, tmp_path)
    assert cmd[cmd.index("--rest_bind_address") + 1] == "127.0.0.1"
    assert "--api_key_file" not in cmd


def test_a_wider_bind_address_reaches_the_command_line(monkeypatch, tmp_path):
    _server, cmd = _captured_cmd(monkeypatch, tmp_path,
                                 bind_address="0.0.0.0")
    assert cmd[cmd.index("--rest_bind_address") + 1] == "0.0.0.0"


def test_an_api_key_goes_to_ovms_in_a_private_file(monkeypatch, tmp_path):
    server, cmd = _captured_cmd(monkeypatch, tmp_path, api_key="s3cret")
    key_file = cmd[cmd.index("--api_key_file") + 1]
    # In a file, never on the command line, where `ps` shows it to everyone.
    assert "s3cret" not in cmd
    with open(key_file, encoding="utf-8") as f:
        assert f.readline().strip() == "s3cret"   # OVMS reads the first line
    if os.name != "nt":
        assert os.stat(key_file).st_mode & 0o777 == 0o600

    server.forget_api_key_file()
    assert not os.path.exists(key_file)
    server.forget_api_key_file()                    # twice is fine


def test_stop_deletes_the_api_key_file(monkeypatch, tmp_path):
    server, cmd = _captured_cmd(monkeypatch, tmp_path, api_key="s3cret")
    key_file = cmd[cmd.index("--api_key_file") + 1]
    server.stop()
    assert not os.path.exists(key_file)


def test_wait_until_ready_deletes_the_api_key_file_once_ready(monkeypatch, tmp_path):
    """_write_api_key_file documents that the key file is only needed until the
    server is up. wait_until_ready must unlink it as soon as readiness succeeds."""
    server, cmd = _captured_cmd(monkeypatch, tmp_path, api_key="s3cret")
    key_file = cmd[cmd.index("--api_key_file") + 1]
    assert os.path.exists(key_file)

    class _ReadyResponse:
        status = 200
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            return False

    class _ReadyOpener:
        def open(self, *a, **k):
            return _ReadyResponse()

    monkeypatch.setattr("ovat.core.model_server.urllib.request.build_opener",
                        lambda *a, **k: _ReadyOpener())
    server.process = None
    try:
        assert server.wait_until_ready(stall_timeout=5) is True
        assert not os.path.exists(key_file), "key file lingered in /tmp after server became ready"
    finally:
        server.forget_api_key_file()


@pytest.mark.parametrize("address, expected", [
    ("127.0.0.1", True), ("127.0.0.2", True), ("::1", True), ("[::1]", True),
    ("localhost", True), ("127.0.0.1,::1", True),
    ("0.0.0.0", False), ("::", False), ("192.168.1.20", False),
    ("127.0.0.1,0.0.0.0", False), ("my-ai-pc", False),
])
def test_is_loopback(address, expected):
    assert model_server.is_loopback(address) is expected


@pytest.mark.parametrize("bind, host", [
    ("127.0.0.1", "localhost"), ("localhost", "localhost"),
    ("0.0.0.0", "localhost"), ("::", "localhost"),
    ("192.168.1.5", "192.168.1.5"), ("fd00::5", "[fd00::5]")])
def test_the_server_is_probed_where_it_listens(bind, host):
    """--host 192.168.1.5 made OVMS listen on that address only, and the
    readiness check asked localhost, which never answered."""
    server = model_server.ModelServer("m", bind_address=bind)
    assert server.health_url == f"http://{host}:8000/v2/health/ready"
    assert server.models_url == f"http://{host}:8000/v3/models"
    assert server.base_url == f"http://{host}:8000/v3"


def test_why_ovms_ended_is_its_first_error_not_its_last_line(tmp_path):
    """The last line of a failed start is "C-APIModule shutdown"."""
    server = model_server.ModelServer("m")
    assert server.why_it_ended() == ""               # never started
    log = tmp_path / "ovms.log"
    server.log_path = str(log)
    log.write_text("one\nlibx.so: not found\n\n")
    assert server.why_it_ended() == "libx.so: not found"
    log.write_text(
        "[2026-12-23 13:28:16.05][2667][serving][info][a.cpp:1] starting\n"
        "[2026-12-23 13:28:16.05][2667][serving][error][b.cpp:284] Error "
        "during llm node initialization exception: Exception from core.cpp:\n"
        "Device with \"GPU\" name is not registered in the OpenVINO Runtime\n"
        "[2026-12-23 13:28:16.05][2664][serving][error][c.cpp:58] failed\n"
        "[2026-12-23 13:28:16.06][2664][serving][info][d.cpp:52] shutdown\n")
    why = server.why_it_ended()
    assert why.startswith("Error during llm node") and "not registered" in why
    assert "shutdown" not in why
