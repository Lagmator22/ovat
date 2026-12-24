# ovat/tools/shell.py
"""The shell tool: run one command in the project folder.

Returns separated stdout and stderr, exit code, timeout enforcement, and capped
output. Execution permission is governed directly by the workflow permission
gate (default: ask).

Process management guarantees:
- Full process-tree termination: timed-out `sh -c "sleep ..."` commands kill the
  entire process group on POSIX or walk descendants with `ovat.cli.shell.kill`
  on Windows (the same path used when interrupting via Esc in the TUI).
- Concurrent stream draining on worker threads to avoid pipe buffer deadlocks.
"""
import locale
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

from ovat.agent.events import CANCELLED_TEXT
from ovat.cli import shell as cli_shell
from ovat.tools.project import Shown, fail

DEFAULT_TIMEOUT = 120
MAX_TIMEOUT = 600
MAX_OUTPUT_CHARS = 30_000        # per stream; its start and its end are kept


def _decode(data: bytes) -> str:
    """UTF-8 if it is, else the console's own code page (Windows)."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        if exc.reason == "unexpected end of data":
            # Cut in the middle of a character by the size cap. Reading the
            # whole text as another code page over that turned every accent
            # in it to noise on Windows.
            return data[:exc.start].decode("utf-8")
        return data.decode(locale.getpreferredencoding(False),
                           errors="replace")


class _Capture(threading.Thread):
    """Reads one pipe to the end, keeping at most `cap` bytes of it: a third
    from the start and the rest from the end. Tests and compilers say what
    went wrong last, and only the start used to be kept."""

    def __init__(self, stream, cap: int):
        super().__init__(daemon=True, name="ovat-shell-pipe")
        self.stream = stream
        # 100 less: the line that says what is missing counts too.
        self.first, self.last = cap // 3, cap - cap // 3 - 100
        self.head = b""
        self.tail = b""
        self.left_out = 0

    def run(self) -> None:
        for chunk in iter(lambda: self.stream.read1(65536), b""):
            room = self.first - len(self.head)
            if room > 0:
                self.head, chunk = self.head + chunk[:room], chunk[room:]
            self.tail += chunk
            if len(self.tail) > self.last:
                self.left_out += len(self.tail) - self.last
                self.tail = self.tail[-self.last:]

    @property
    def truncated(self) -> bool:
        return self.left_out > 0

    def text(self) -> str:
        if not self.left_out:
            return _decode(self.head + self.tail)
        # Whole lines on both sides of the gap; a character cut in two would
        # make the rest look like another encoding.
        head = self.head[:self.head.rfind(b"\n") + 1] or self.head
        tail = self.tail[self.tail.find(b"\n") + 1:] or self.tail
        return (f"{_decode(head)}[... {self.left_out} bytes left out of the "
                f"middle ...]\n{_decode(tail)}")


def _kill_tree(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        cli_shell.kill(proc)
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


def shell_impl(command: str, root: Path, timeout: int | None = None,
               stop: threading.Event | None = None) -> str:
    if not (command or "").strip():
        return fail("shell", "the command is empty.")
    try:
        seconds = int(timeout) if timeout else DEFAULT_TIMEOUT
    except (TypeError, ValueError):
        seconds = DEFAULT_TIMEOUT
    seconds = max(1, min(seconds, MAX_TIMEOUT))
    if stop is not None and stop.is_set():
        return CANCELLED_TEXT
    # shell=True: cmd.exe on Windows, /bin/sh elsewhere, so pipes and && work
    # as the person expects. stdin is closed so a command that waits for
    # input gets EOF instead of hanging until the timeout.
    extra = {"start_new_session": True} if os.name != "nt" else {}
    try:
        proc = subprocess.Popen(
            command, shell=True, cwd=root, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, **extra)
    except OSError as exc:
        return fail("shell", f"could not start the command: {exc}")
    out = _Capture(proc.stdout, MAX_OUTPUT_CHARS)
    err = _Capture(proc.stderr, MAX_OUTPUT_CHARS)
    out.start()
    err.start()

    deadline = time.monotonic() + seconds
    ended = None                     # "timeout" | "cancelled" | None
    while proc.poll() is None:
        if stop is not None and stop.is_set():
            ended = "cancelled"
        elif time.monotonic() >= deadline:
            ended = "timeout"
        if ended:
            _kill_tree(proc)
            break
        time.sleep(0.05)
    proc.wait()
    out.join(5)
    err.join(5)
    for pipe in (proc.stdout, proc.stderr):
        pipe.close()

    stdout, stderr = out.text(), err.text()
    truncated = out.truncated or err.truncated
    code = proc.returncode
    shown = {"kind": "shell", "command": command, "stdout": stdout,
             "stderr": stderr, "exit_code": code, "truncated": truncated}

    parts = []
    if stdout:
        parts.append(stdout.rstrip("\n"))
    if stderr:
        parts.append("[stderr]\n" + stderr.rstrip("\n"))
    if truncated:
        parts.append(f"[long output: the middle was left out, at most "
                     f"{MAX_OUTPUT_CHARS} characters are kept]")
    body = "\n".join(parts)

    if ended == "cancelled":
        return Shown(CANCELLED_TEXT, {**shown, "failed": True,
                                      "error": CANCELLED_TEXT})
    if ended == "timeout":
        message = (f"Error: the command timed out after {seconds} s and was "
                   f"stopped.")
        return Shown(f"{message}\n{body}".rstrip(), {
            **shown, "failed": True, "error": message})
    if code != 0:
        message = f"Error: the command exited with code {code}."
        return Shown(f"{message}\n{body}".rstrip(), {
            **shown, "failed": True, "error": message})
    return Shown(body or "(the command succeeded and printed nothing)", shown)


SCHEMA = {
    "type": "function",
    "function": {
        "name": "shell",
        "description": "Run a shell command in the user's project folder and "
                       "return its output and exit code. Use it to run tests, "
                       "git, or build tools. The command must not wait for "
                       "keyboard input.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string",
                            "description": "the command line to run"},
                "timeout": {"type": "integer",
                            "description": "seconds before the command is "
                                           "stopped (at most 600)",
                            "default": DEFAULT_TIMEOUT},
            },
            "required": ["command"],
        },
    },
}
