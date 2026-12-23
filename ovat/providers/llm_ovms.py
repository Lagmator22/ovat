# ovat/providers/llm_ovms.py
"""LLM provider backed by OVMS OpenAI-compatible ``/v3`` endpoints.

Uses the OpenAI Python SDK to call OVMS chat completions with server-side tool
call decoding (``--tool_parser``) and returns normalized responses including
token usage.
"""
import uuid
from dataclasses import dataclass

from openai import OpenAI

from ovat.providers.backend import client_options
from ovat.providers.base import MAX_CALLS_PER_REPLY, LLMProvider


@dataclass
class _StreamFunction:
    name: str = ""
    arguments: str = ""


@dataclass
class _StreamToolCall:
    id: str = ""
    function: _StreamFunction = None
    type: str = "function"

    def __post_init__(self) -> None:
        if self.function is None:
            self.function = _StreamFunction()


#: Default ceiling on one reply. Mirrored by ModelConfig.max_tokens, and a
#: test asserts the two agree -- see tests/test_config.py.
#:
#: It lives HERE as well as in the config because the config is not the only
#: door. Anything constructing this provider directly used to get an unbounded
#: generation, and tests/test_ovms_live.py does exactly that: measured, the KV
#: cache climbed monotonically to 13.6 GB over an hour on a single request
#: that was never going to stop. A safe default belongs at the plug that talks
#: to the server, not only at the config that usually configures it.
DEFAULT_MAX_TOKENS = 4096


class OVMSLLMProvider(LLMProvider):
    """Talks to OVMS /v3 using the OpenAI SDK (as OVMS is OpenAI-compatible)."""

    def __init__(self, base_url: str = "http://localhost:8000/v3",
                 model: str = "Qwen3-8B-int4-ov", timeout: float = 120.0,
                 max_tokens: int | None = DEFAULT_MAX_TOKENS,
                 temperature: float = 0.0,
                 sampling: dict | None = None,
                 extra_body: dict | None = None,
                 api_key: str = "not-needed",
                 stream: bool = True):
        # api_key is required by the SDK. OVMS ignores it unless it was
        # started with a key, so any string works by default. A real one is
        # passed for a cloud subagent (ovat/agentic), which reuses this class
        # because any OpenAI-compatible API speaks the same protocol.
        # timeout caps each request; the SDK default (~600s) would freeze the
        # CLI for ten minutes on a hung server before erroring.
        self.client = OpenAI(base_url=base_url, api_key=api_key,
                             **client_options(base_url, timeout))
        self.model = model
        # None still means "do not send the field, let the server decide",
        # but it is no longer the DEFAULT: see DEFAULT_MAX_TOKENS above for
        # what an unbounded default actually cost. Read fresh on every call,
        # so the TUI can retune it live.
        self.max_tokens = max_tokens
        # Sent on every request. It comes from model.temperature so all four
        # engines sample identically; two of them used to hardcode 0 while
        # this one took the server default, which made cross-engine timings
        # compare determinism against sampling rather than framework against
        # framework.
        self.temperature = temperature
        # Optional settings from LLMBackend: standard OpenAI ones go as
        # keywords, OVMS-only ones (top_k, min_p, ...) in the request body.
        # Both empty by default, so nothing extra is sent.
        self.sampling = dict(sampling or {})
        self.extra_body = dict(extra_body or {})
        # OVMS documents stream_options.include_usage for continuous-batching
        # servables only, and usage as not working for streaming on stateful
        # NPU servables. Setting stream=False on NPU keeps token usage intact.
        self.stream = stream

    def close(self) -> None:
        """Close the underlying OpenAI HTTP client pool."""
        try:
            self.client.close()
        except Exception:
            pass

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             on_token=None) -> dict:
        extra = {} if self.max_tokens is None else {"max_tokens": self.max_tokens}
        extra["temperature"] = self.temperature
        extra.update(self.sampling)
        if self.extra_body:
            extra["extra_body"] = self.extra_body
        try:
            if on_token is not None and self.stream:
                return self._ask_stream(messages, tools, extra, on_token)
            return self._ask(messages, tools, extra)
        except Exception as exc:
            raise self._explain(exc) from exc

    def _explain(self, exc: Exception) -> Exception:
        """Turn OVMS's "Invalid request URL" into the sentence behind it.

        OVMS serves its OpenAI API under /v3. A base_url ending in /v1 is
        plano's listener path, not OVMS's, so pointing a client at
        localhost:8000/v1 with no gateway running reaches OVMS and gets

            Error code: 400 - {'error': 'Invalid request URL'}

        which names neither the path nor the fix. This is easy to hit because
        the plano example config legitimately uses /v1 -- copy it, run without
        plano, and the server is healthy while every request 400s.
        """
        text = str(exc)
        # The NPU prompt cap, which arrives as a Mediapipe graph failure and
        # names nothing a user can act on:
        #
        #   Mediapipe execution failed. MP status - INVALID_ARGUMENT:
        #   CalculatorGraph::Run() failed: Calculator::Process() for node
        #   "LLMExecutor" failed: Input length exceeds the maximum allowed
        #   length
        #
        # OVMS caps an NPU prompt at 1024 tokens unless --max_prompt_len says
        # otherwise, and an agent turn is a system prompt plus every tool
        # schema plus the history, which passes 1024 almost immediately. The
        # server is healthy and the model is fine; the cap is simply too low.
        if "Input length exceeds the maximum allowed length" in text:
            return RuntimeError(
                "the prompt was longer than this server allows.\n"
                "On NPU, OVMS caps the prompt at 1024 tokens unless it is "
                "started with --max_prompt_len, and one agent turn -- system "
                "prompt + every tool schema + the history -- passes that "
                "almost immediately.\n"
                "Fix: set model.ovms_max_prompt_len in the workflow (4096 is "
                "a reasonable start) and restart the server. Nothing is wrong "
                "with the model or the server; the cap is too low.\n"
                "Shortening the question will not help much: the tool "
                "schemas are most of the prompt.")
        if "Invalid request URL" not in text and "404" not in text:
            return exc
        url = str(getattr(self.client, "base_url", "")).rstrip("/")
        if url.endswith("/v1"):
            return RuntimeError(
                f"OVMS rejected the request URL. model.ovms_url ends in /v1, "
                f"which is the plano gateway's path -- OVMS itself serves its "
                f"OpenAI API under /v3.\n"
                f"  now:  {url}\n"
                f"  try:  {url[:-3]}/v3\n"
                f"Use /v1 only when plano is actually running in front of "
                f"OVMS; otherwise point straight at /v3.")
        if not url.endswith("/v3"):
            return RuntimeError(
                f"OVMS rejected the request URL: {text}\n"
                f"model.ovms_url is {url!r}; OVMS serves its OpenAI API under "
                f"/v3, so the URL normally ends there.")
        return exc

    def _ask(self, messages: list[dict], tools: list[dict] | None,
             extra: dict) -> dict:
        response = self.client.chat.completions.create(
            model=self.model, #model name is pulled from the YAML config file
            messages=messages,
            tools=tools,
            tool_choice="auto" if tools else None,
            **extra,
        )
        choice = response.choices[0]
        # Retain token usage reported by OVMS so the agent loop can record it.
        usage = getattr(response, "usage", None)
        return {
            "finish_reason": choice.finish_reason,    # "stop" or "tool_calls"
            "content": choice.message.content,
            "tool_calls": choice.message.tool_calls,  # None or a list
            "usage": {
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
            } if usage is not None else None,
            "raw": response,
        }

    def _ask_stream(self, messages: list[dict], tools: list[dict] | None,
                    extra: dict, on_token) -> dict:
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice="auto" if tools else None,
            stream=True,
            stream_options={"include_usage": True},
            **extra,
        )
        parts: list[str] = []
        calls_by_index: dict[int, _StreamToolCall] = {}
        finish_reason: str | None = None
        usage = None
        try:
            for chunk in stream:
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage = chunk_usage
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                choice = choices[0]
                if getattr(choice, "finish_reason", None):
                    finish_reason = choice.finish_reason
                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue
                too_many = False
                for tc in getattr(delta, "tool_calls", None) or ():
                    idx = getattr(tc, "index", 0) or 0
                    slot = calls_by_index.get(idx)
                    if slot is None:
                        if len(calls_by_index) >= MAX_CALLS_PER_REPLY:
                            too_many = True
                            break
                        # A placeholder until the server sends its own
                        # id. Unique, because "call_0" on every reply
                        # gave two turns of one conversation the same
                        # tool-call id when a server sent none.
                        slot = _StreamToolCall(
                            id=f"call_{uuid.uuid4().hex[:24]}")
                        calls_by_index[idx] = slot
                    if getattr(tc, "id", None):
                        slot.id = tc.id
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None):
                            slot.function.name += fn.name
                        if getattr(fn, "arguments", None):
                            slot.function.arguments += fn.arguments
                if too_many:
                    # Hanging up ends the generation on the server. A small
                    # model that had lost the thread spent two minutes writing
                    # 68 calls nobody would run (seen live).
                    finish_reason = "tool_calls"
                    break
                piece = getattr(delta, "content", None)
                if piece:
                    parts.append(piece)
                    if not calls_by_index and on_token(piece):
                        break
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        tool_calls = ([calls_by_index[i] for i in sorted(calls_by_index)]
                      if calls_by_index else None)
        return {
            "finish_reason": (finish_reason
                              or ("tool_calls" if tool_calls else "stop")),
            "content": "".join(parts) if parts else None,
            "tool_calls": tool_calls,
            "usage": {
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
            } if usage is not None else None,
            "raw": None,
        }

