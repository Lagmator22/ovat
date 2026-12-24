"""examples/plano/ovms_id_bridge.py, against a stand-in for OVMS."""
import http.server
import importlib.util
import json
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from ovat.providers.llm_ovms import OVMSLLMProvider

FILE = Path(__file__).parents[1] / "examples" / "plano" / "ovms_id_bridge.py"


@pytest.fixture
def bridge():
    spec = importlib.util.spec_from_file_location("ovms_id_bridge", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class OVMS(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _json(self, code, data):
            out = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_GET(self):
            self._json(200, {"object": "list", "data": [{"id": "m"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(
                int(self.headers["Content-Length"])))
            if body["model"] != "m":
                self._json(404, {"error": "no such model"})
            elif not body.get("stream"):
                self._json(200, {"choices": [{"index": 0, "message": {
                    "role": "assistant", "content": "plain"},
                    "finish_reason": "stop"}]})
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for word in ("one ", "two"):
                    self._chunk({"choices": [{"index": 0, "delta": {
                        "content": word}, "finish_reason": None}]})
                    time.sleep(0.4)
                self._chunk("[DONE]")
                self.wfile.write(b"0\r\n\r\n")

        def _chunk(self, data):
            out = data if isinstance(data, str) else json.dumps(data)
            line = f"data: {out}\n\n".encode()
            self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
            self.wfile.flush()

    servers = [http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
               for h in (OVMS, module.OVMSBridgeHandler)]
    module.OVMSBridgeHandler.target_port = servers[0].server_port
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{servers[1].server_port}/v3"
    for server in servers:
        server.shutdown()


def test_the_check_in_the_readme_answers(bridge):
    """`curl .../v3/models` got "501 Unsupported method ('GET')"."""
    with urllib.request.urlopen(f"{bridge}/models", timeout=5) as resp:
        assert json.load(resp)["data"] == [{"id": "m"}]


def _post(url, **body):
    request = urllib.request.Request(
        f"{url}/chat/completions", json.dumps(
            {"model": "m", "messages": [], **body}).encode(),
        {"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=10)


def test_every_reply_and_every_streamed_chunk_has_an_id(bridge):
    with _post(bridge) as resp:
        assert json.load(resp)["id"]
    with _post(bridge, stream=True) as resp:
        assert "event-stream" in resp.headers["Content-Type"]
        lines = [x for x in resp.read().decode().splitlines() if x]
    assert lines[-1] == "data: [DONE]"
    assert all(json.loads(x[6:])["id"] for x in lines[:-1])


def test_a_streamed_answer_arrives_as_it_is_written(bridge):
    """The bridge read the whole answer before it sent the first word."""
    heard = []
    llm = OVMSLLMProvider(bridge, "m", timeout=10)
    out = llm.chat([{"role": "user", "content": "x"}],
                   on_token=lambda p: heard.append(time.monotonic()) or False)
    assert out["content"] == "one two"
    assert heard[1] - heard[0] > 0.2


def test_an_error_from_ovms_keeps_its_status(bridge):
    with pytest.raises(urllib.error.HTTPError) as err:
        _post(bridge, model="other")
    assert err.value.code == 404 and b"no such model" in err.value.read()


def test_a_get_with_a_body_does_not_leave_it_for_the_next_request(bridge):
    import http.client
    conn = http.client.HTTPConnection(bridge.split("/")[2], timeout=5)
    for _ in range(2):                      # the same connection
        conn.request("GET", "/v3/models", body=b"POST /evil HTTP/1.1\r\n\r\n")
        reply = conn.getresponse()
        assert reply.status == 200
        assert json.load(reply)["data"] == [{"id": "m"}]
    conn.close()
