"""`ovat a2a serve` says "listening" only once its port is bound."""
import socket
import subprocess
import sys
import time

import pytest

pytest.importorskip("a2a")
pytest.importorskip("uvicorn")


def _serve(tmp_path, port):
    (tmp_path / "w.yml").write_text("model: {name: m}\n", encoding="utf-8")
    return subprocess.Popen(
        [sys.executable, "-m", "ovat.cli.main", "a2a", "serve",
         str(tmp_path / "w.yml"), "--port", str(port)],
        cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, text=True)


def test_a_port_that_is_taken_is_never_reported_as_listening(tmp_path):
    taken = socket.socket()
    taken.bind(("127.0.0.1", 0))
    taken.listen()
    try:
        proc = _serve(tmp_path, taken.getsockname()[1])
        out, _ = proc.communicate(timeout=60)
    finally:
        taken.close()
    assert proc.returncode != 0
    assert "listening" not in out


def test_a_free_port_is_reported_once_it_is_bound(tmp_path):
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    proc = _serve(tmp_path, port)
    try:
        deadline = time.monotonic() + 60
        seen = ""
        while time.monotonic() < deadline and "listening on" not in seen:
            line = proc.stdout.readline()
            if not line:
                break
            seen += line
        assert "listening on" in seen, seen
        # the claim is true: something answers on that port right now
        with socket.create_connection(("127.0.0.1", port), timeout=5):
            pass
    finally:
        proc.terminate()
        proc.wait(timeout=20)
