"""What a person reads when the model server is the problem."""
import http.server
import socket
import threading
import time

import openai
import pytest

from ovat.providers import backend
from ovat.providers.llm_ovms import OVMSLLMProvider


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _failure(provider):
    provider.client = provider.client.with_options(max_retries=0)
    with pytest.raises(openai.APIError) as err:
        provider.chat([{"role": "user", "content": "hi"}])
    return err.value


def test_a_server_that_is_not_started_names_the_command_that_starts_it():
    url = f"http://localhost:{_free_port()}/v3"
    started = time.monotonic()
    exc = _failure(OVMSLLMProvider(url, "m", timeout=1200.0))
    assert time.monotonic() - started < backend.LOCAL_CONNECT_TIMEOUT + 5
    text = backend.explain_error(exc, url, "m", 1200.0, "agent.yml")
    assert url in text and "ovat serve agent.yml" in text
    # another machine cannot be started from here
    away = backend.explain_error(exc, "http://10.0.0.5:8000/v3", "m", 1.0)
    assert "ovat serve" not in away and "model.ovms_url" in away


@pytest.fixture
def server():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path.startswith("/slow"):
                time.sleep(3)
            code = 401 if self.path.startswith("/key") else 404
            try:
                self.send_response(code)
                self.send_header("Content-Length", "0")
                self.end_headers()
            except OSError:
                pass

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


@pytest.mark.parametrize("path, timeout, needle", [
    ("/slow", 1.0, "model.request_timeout"),
    ("/key", 5.0, "API key"),
    ("/none/v3", 5.0, "does not serve m")])
def test_each_server_failure_says_its_own_thing(server, path, timeout, needle):
    exc = _failure(OVMSLLMProvider(server + path, "m", timeout=timeout))
    text = backend.explain_error(exc, server, "m", timeout)
    assert needle in text and "ovat serve agent" not in text


def test_a_failure_that_is_not_the_servers_is_left_alone():
    assert backend.explain_error(ValueError("bad tool"), "http://localhost:1",
                                 "m", 1.0) is None


def test_a_timeout_with_no_cause_is_settled_by_asking_the_port(server):
    """openai 3 raises the same bare APITimeoutError when nothing picks up."""
    import httpx
    try:
        bare = openai.APITimeoutError(request=httpx.Request("POST", server))
    except TypeError:
        bare = openai.APITimeoutError(None)
    nobody = f"http://127.0.0.1:{_free_port()}/v3"
    assert "not answering" in backend.explain_error(bare, nobody, "m", 600.0)
    assert "request_timeout" in backend.explain_error(bare, server, "m", 600.0)


def test_only_a_local_server_is_asked_once():
    here = OVMSLLMProvider("http://127.0.0.1:1/v3", "m").client
    cloud = OVMSLLMProvider("https://api.example/v1", "m").client
    assert (here.max_retries, cloud.max_retries) == (0, 2)
    assert here.timeout.connect < cloud.timeout.connect
