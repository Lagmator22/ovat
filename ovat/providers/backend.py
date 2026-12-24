# ovat/providers/backend.py
"""One description of an OpenAI-compatible backend, read by every engine.

The problem this solves: OVAT has ONE backend (OVMS) and FOUR engines that each
wrap it in their own client class. LangChain wants a ChatOpenAI, LlamaIndex an
OpenAILike, the Agents SDK an OpenAIChatCompletionsModel, the native loop an
OVMSLLMProvider. Each of those four sites separately knew the url, the model
name, the timeout and the sampling temperature.

Four places that must agree, with nothing making them agree, is not a style
problem: `temperature` was set in two of the four and omitted in the other two
for an entire release. The benchmark then compared determinism against
sampling and reported it as a latency difference between frameworks.

So the connection is described ONCE here, and each engine reads it. Adding a
setting (top_p, seed, a header) becomes one edit instead of four, and the four
cannot silently drift apart again.

Deliberately a plain frozen dataclass, not a class with behaviour: it holds no
client, opens no socket, and is safe to build on a machine with no server. The
engines own their own client construction, because each framework's client
takes different arguments; what they share is the endpoint, model, timeout,
and sampling configuration.
"""
import socket
from dataclasses import dataclass
from urllib.parse import urlsplit

from ovat.config.workflow import WorkflowConfig


@dataclass(frozen=True)
class LLMBackend:
    """Everything needed to reach an OpenAI-compatible LLM endpoint.

    frozen=True so an engine cannot mutate the shared description out from
    under the others; anything that needs a variant makes its own copy.
    """

    url: str
    model: str
    temperature: float
    timeout: float
    # The ceiling on ONE reply. Lives here, beside temperature, because all
    # four engines read this description -- and an unbounded generation is not
    # an engine's problem to solve four times.
    max_tokens: int | None = None
    # Every OpenAI-shaped SDK requires the field. OVMS ignores it unless it
    # was started with an API key (model.ovms_api_key_env), and then the
    # real key has to be here, for all four engines alike.
    api_key: str = "not-needed"
    # Optional sampling settings; None means "do not send". See ModelConfig.
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    seed: int | None = None
    enable_thinking: bool | None = None

    @classmethod
    def from_config(cls, config: WorkflowConfig) -> "LLMBackend":
        """The one place the model: section becomes a connection."""
        m = config.model
        return cls(url=m.ovms_url, model=m.name, temperature=m.temperature,
                   timeout=m.request_timeout, max_tokens=m.max_tokens,
                   top_p=m.top_p, top_k=m.top_k, min_p=m.min_p,
                   presence_penalty=m.presence_penalty, seed=m.seed,
                   enable_thinking=m.enable_thinking,
                   api_key=m.ovms_api_key() or "not-needed")

    def openai_kwargs(self) -> dict:
        """Settings the OpenAI chat-completions API names itself.

        Only the ones that are set: an unset value is left out entirely so
        the server's default applies, rather than sent as null.
        """
        return {k: v for k, v in (("top_p", self.top_p),
                                  ("presence_penalty", self.presence_penalty),
                                  ("seed", self.seed)) if v is not None}

    def extra_body(self) -> dict:
        """Settings OVMS accepts that the OpenAI API does not name.

        They travel in the request body beside the standard ones, which is
        what every OpenAI-shaped client's `extra_body` is for.
        """
        body = {k: v for k, v in (("top_k", self.top_k),
                                  ("min_p", self.min_p)) if v is not None}
        if self.enable_thinking is not None:
            # OVMS hands these to the chat template engine.
            body["chat_template_kwargs"] = {
                "enable_thinking": self.enable_thinking}
        return body


#: Seconds to wait for the server to pick up at all. Apart from the budget for
#: an ANSWER (model.request_timeout, twenty minutes by default): a server that
#: is not running does not deserve the same patience, and where a closed port
#: is not refused (WSL2, a firewall) the wait was over two minutes.
CONNECT_TIMEOUT = 10.0
LOCAL_CONNECT_TIMEOUT = 5.0


def is_local(url: str) -> bool:
    return (urlsplit(url).hostname or "") in ("localhost", "127.0.0.1", "::1")


def client_options(url: str, seconds: float) -> dict:
    """`timeout` and `max_retries` for every OpenAI-shaped client.

    The SDK tries three times. Against a cloud API that rides out a busy
    moment; against OVMS on this machine it only meant half a minute before
    someone heard that they had not started it."""
    # The class comes from the SDK itself: which HTTP library is under it
    # depends on its version, and the SDK refuses the other one's.
    from openai import Timeout
    local = is_local(url)
    connect = LOCAL_CONNECT_TIMEOUT if local else CONNECT_TIMEOUT
    return {"timeout": Timeout(seconds, connect=min(seconds, connect)),
            "max_retries": 0 if local else 2}


def _chain(exc: BaseException | None):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def _picks_up(url: str) -> bool:
    """Does anything accept a connection at `url` right now?"""
    parts = urlsplit(url)
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
        with socket.create_connection((parts.hostname or "", port),
                                      timeout=2.0):
            return True
    except (OSError, ValueError):
        return False


def is_unreachable(exc: BaseException, url: str) -> bool:
    """The server did not pick up (not started, wrong port, firewall), as
    opposed to one that did and then took too long."""
    names = {type(e).__name__ for e in _chain(exc)}
    if names & {"ReadTimeout", "WriteTimeout"}:
        return False
    if names & {"ConnectError", "ConnectTimeout", "APIConnectionError"}:
        return True
    # openai 3 raises a bare APITimeoutError for both, with no cause attached
    # to tell them apart. Asking the port settles it.
    return "APITimeoutError" in names and not _picks_up(url)


def explain_error(exc: BaseException, url: str, model: str,
                  timeout: float, workflow: str | None = None) -> str | None:
    """What a failed model call means and what to do, in a sentence or two.
    None when it is not the model server's failure."""
    names = {type(e).__name__ for e in _chain(exc)}
    local = is_local(url)
    if is_unreachable(exc, url):
        start = (f" Start it with `ovat serve {workflow or 'workflow.yml'}`, "
                 f"then ask again." if local
                 else " Check that machine, and model.ovms_url.")
        return f"The model server is not answering at {url}.{start}"
    if "APITimeoutError" in names:
        return (f"The model server at {url} did not finish within "
                f"{timeout:g} s. Raise model.request_timeout, or use a "
                f"smaller model.")
    if type(exc).__name__ == "NotFoundError":
        # (the native provider words a wrong URL path itself, better)
        return (f"The model server at {url} does not serve {model}. "
                f"Check model.name, or run `ovat serve` for this workflow.")
    if names & {"AuthenticationError", "PermissionDeniedError"}:
        return (f"The model server at {url} refused the API key. Check the "
                f"variable model.ovms_api_key_env names.")
    return None
