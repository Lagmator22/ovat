# ovat/agent/loop.py
"""Native tool-calling agent loop.

Implements the four-step execution cycle per turn:
  1. ASK: send conversation history and tool schemas to the LLM provider.
  2. READ: inspect whether the response payload carries ``tool_calls``.
  3. ACT: execute requested Python/MCP tools.
  4. REPORT: append tool results to history and continue until no calls remain.

Dispatching checks ``tool_calls`` in the payload rather than ``finish_reason``
because some backends (including OVMS on NPU) report ``finish_reason="stop"``
even when returning decoded tool calls. Bounded by ``max_iterations``.
"""
import inspect
import contextvars
import json
import re
import threading
import time

from ovat.agent import room
from ovat.agent.events import (ANSWER_DELTA, CANCELLED_TEXT, REASONING_DELTA,
                               STEER_TAKEN, EventBus)
from ovat.agent.session import Session
from ovat.agent.usage import context_after, sum_known
from ovat.text import (GO_ON, NEXT_STEP, NOTHING_CAME, SMALLER_CALL,
                       THINK_CLOSE, THINK_OPEN, looks_like_undecoded_tool_call, says_nothing, split_thinking, strip_code_fence)
from ovat.providers.base import MAX_CALLS_PER_REPLY, LLMProvider

# How often one run goes on after a reply that was cut at model.max_tokens. A
# model stuck in a loop is cut every time, so this has to end.
MAX_CUTS = 3

# A trailing '<', '</', '<th', '</tool_call' etc. at the end of a token chunk
# may be the start of a <think> or <tool_call> tag split across tokens. Hold it
# back until the next token completes or disproves the tag.
_PARTIAL_TAG = re.compile(r"</?[a-zA-Z_]*$")


def _untag_thinking(text: str) -> str:
    return THINK_CLOSE.sub("", THINK_OPEN.sub("", text or "")).strip()


def _answer_in(text: str | None) -> str:
    """The reply without its reasoning, spaces kept: it is joined to more."""
    text = text or ""
    if THINK_OPEN.search(text) or THINK_CLOSE.search(text):
        return split_thinking(text)[1]
    return text


def _accepts_on_token(fn) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "on_token" or p.kind is inspect.Parameter.VAR_KEYWORD
               for p in params)


def _parse_args(arguments: str) -> dict | None:
    """Parse a JSON tool-arguments string into a dict, returning ``None`` on invalid JSON.

    Empty strings normalize to ``{}`` for zero-argument tools, while malformed
    JSON returns ``None`` so the caller can feed a structured error back to the
    model instead of silently running with empty arguments.
    """
    if not arguments:
        return {}
    # Models sometimes wrap the JSON in a markdown fence; see strip_code_fence
    # for why that is worth unwrapping rather than rejecting.
    arguments = strip_code_fence(arguments)
    try:
        parsed = json.loads(arguments)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _wrong_arguments(name: str, tool: dict, args: dict) -> str | None:
    """What is wrong with the names of these arguments, for the model to fix.

    Python's own words for it were "TypeError: <lambda>() got an unexpected
    keyword argument". A model read that as a broken tool, gave up on a right
    edit and reported it as done (seen live)."""
    function = (tool.get("schema") or {}).get("function") or {}
    parameters = function.get("parameters") or {}
    known = parameters.get("properties") or {}
    if not known:
        return None
    missing = [n for n in parameters.get("required") or [] if n not in args]
    # An MCP server may take more names than its schema has: it says so itself.
    unknown = [] if str(tool.get("kind") or "").startswith("mcp") else [
        n for n in args if n not in known]
    if not missing and not unknown:
        return None
    said = ([f"missing: {', '.join(missing)}"] if missing else []) + (
        [f"not known: {', '.join(unknown)}"] if unknown else [])
    return (f"Error: nothing was done, because the arguments of {name} are not "
            f"right ({'; '.join(said)}). It takes: {', '.join(known)}. Call it "
            f"again with these names.")


def mended(args: dict, tool: dict) -> dict | None:
    """The arguments a model meant when it wrote name="value" instead of its own
    format, or None when that is not certain.

    The server cuts such a call at the first ":" it finds, so for an edit of
    Python code half the text ends up in the NAME of an argument. Seen live: a
    small model had the right fix and sent it this way eight times. The pieces
    are put together again, and count only when they are whole name="value"
    pairs with nothing left over."""
    function = (tool.get("schema") or {}).get("function") or {}
    known = (function.get("parameters") or {}).get("properties") or {}
    broken = [n for n in args if n not in known]
    if not broken or not any(n.startswith(f"{k}=") for n in broken for k in known):
        return None
    text = ",".join(f"{n}:{args[n]}" for n in broken)
    names = "|".join(map(re.escape, known))
    pair = re.compile(rf'({names})="(.*?)"(?:<\|"\|>)?(?=,(?:{names})=|$),?', re.S)
    out, at = {n: v for n, v in args.items() if n in known}, 0
    while at < len(text):
        found = pair.match(text, at)
        if (not found or found[1] in out or '\\"' in found[2]
                or known[found[1]].get("type") != "string"):
            return None
        out[found[1]] = found[2]
        at = found.end()
    return out


def replayable_arguments(arguments) -> str:
    """Tool arguments that every later request can carry.

    A chat template reads the arguments of old calls as JSON, and OVMS refuses
    the whole request when one of them is not ("tool_calls[].function.arguments
    must be a JSON object"). One broken call in the memory made every question
    after it fail. The model still sees what it sent, inside valid JSON."""
    parsed = _parse_args(arguments)
    if parsed is None:
        return json.dumps({"not_valid_json": str(arguments)[:2000]},
                          ensure_ascii=False)
    try:
        if isinstance(json.loads(arguments), dict):
            return arguments                # as it came: the prompt cache fits
    except (TypeError, ValueError):
        pass                                # empty, or in a code fence
    return json.dumps(parsed, ensure_ascii=False)


def _serialize_tool_calls(tool_calls) -> list[dict]:
    """Serialize OpenAI SDK ``tool_call`` objects into plain JSON-safe dicts for history replay."""
    serialized = []
    for call in tool_calls:
        serialized.append({
            "id": call.id,
            "type": "function",
            "function": {
                "name": call.function.name,
                "arguments": replayable_arguments(call.function.arguments),
            },
        })
    return serialized


class AgentLoop:
    """One agent: an LLM, a set of tools, and the loop that connects them."""

    def __init__(self, llm: LLMProvider, tools: dict,
                 system_prompt: str | None = None, max_iterations: int = 10,
                 engine_name: str = "native",
                 stop: threading.Event | None = None,
                 events: EventBus | None = None):
        # llm is any provider that honors the chat() contract (OVMS or a fake).
        self.llm = llm
        self.tools = tools
        self.max_iterations = max_iterations
        self.engine_name = engine_name
        self.events = events
        self._left_behind: threading.Thread | None = None
        # The agent TUI sets this (ovat/agent/pictures.py). A remote caller's
        # text must not make this machine open files, so nobody else does.
        self.pictures = None
        # When to make room (ovat/agent/room.py), in tokens; 0: never. Whoever
        # builds the agent from a workflow sets it.
        self.room_at = 0
        self.on_room = None                 # told when the memory was summarized
        self._question: dict | None = None  # the message this run answers
        self._counted = (0, 0)              # (messages, tokens) the server saw
        # Set from another thread to cancel the run in progress (the TUI's
        # Esc, an A2A CancelTask). Checked before every model call; the
        # request already in flight still finishes, because a cancelled OVMS
        # request keeps generating anyway. None: cannot be cancelled.
        self.stop = (stop if stop is not None
                     else (events.stop if events is not None else None))
        # Each agent owns one conversation memory.
        self.session = Session(system_prompt=system_prompt)
        # Extra guidance for the run in progress (the TUI's Ctrl+Enter). A
        # person types it on another thread while this one waits on the
        # model, so it sits in a locked list and the loop reads it only at
        # the top of an iteration, never between a tool call and its result.
        self._steering: list[str] = []
        self._steering_lock = threading.Lock()
        # Open while a run can still take guidance. It closes, under the same
        # lock, at the moment the loop decides it is done, so a message is
        # either taken or refused, never accepted and then silently dropped.
        self._steering_open = False
        # Telemetry trace for the most recent run: per-turn latency, reported
        # token usage, and executed tool calls (dumped by `ovat run --trace`).
        self.last_trace: dict = {}

    def steer(self, text: str) -> bool:
        """Hand the running turn one more instruction. It joins the memory as
        a user message before the NEXT model call. False when the run has
        already decided it is done (or none is running): the caller then
        sends the text as a new question instead."""
        with self._steering_lock:
            if not self._steering_open:
                return False
            self._steering.append(text)
            return True

    def _take_steering(self) -> None:
        """Move waiting guidance into the memory. The bus hears where each
        message landed, so a rewind to it can cut the memory just before."""
        with self._steering_lock:
            waiting, self._steering = self._steering, []
        for text in waiting:
            index = len(self.session.snapshot())
            self.session.add_user(text)
            if self.events is not None:
                self.events.emit(STEER_TAKEN, text=text, index=index)

    def _menu(self) -> list[dict] | None:
        """Return tool schemas exposed to the model, or ``None`` if no tools exist."""
        menu = [tool["schema"] for tool in self.tools.values()]
        return menu or None

    def _ask_llm(self, extra: list[dict] | None = None) -> dict:
        """Ask the provider for one turn, streaming deltas onto `self.events`
        when both the bus and the provider's `on_token` parameter are there."""
        bus = self.events
        if bus is None or not _accepts_on_token(self.llm.chat):
            return self._chat(None, extra)
        parts: list[str] = []
        sent_reasoning = ""
        sent_answer = ""
        suppressed = False

        def on_token(piece: str) -> bool:
            nonlocal sent_reasoning, sent_answer, suppressed
            if self.stop is not None and self.stop.is_set():
                return True
            if not piece:
                return False
            parts.append(piece)
            if suppressed:
                return False
            raw = "".join(parts)
            if looks_like_undecoded_tool_call(raw):
                suppressed = True
                return False
            safe = _PARTIAL_TAG.sub("", raw)
            if not safe:
                return False
            raw_reasoning, answer = split_thinking(safe)
            reasoning = _untag_thinking(raw_reasoning)
            if (len(reasoning) > len(sent_reasoning)
                    and reasoning.startswith(sent_reasoning)):
                bus.emit(REASONING_DELTA,
                         text=reasoning[len(sent_reasoning):])
                sent_reasoning = reasoning
            if (len(answer) > len(sent_answer)
                    and answer.startswith(sent_answer)):
                bus.emit(ANSWER_DELTA, text=answer[len(sent_answer):])
                sent_answer = answer
            return False

        return self._chat(on_token, extra)

    def wait_model_idle(self) -> None:
        """Wait until a call that a stop left behind has really ended.

        For whoever rations the model: run() returns at once on a stop, and
        the server is still busy with that request until it hears back."""
        left = self._left_behind
        if left is not None:
            left.join()
            self._left_behind = None

    def _used(self) -> int:
        """About how many tokens the next request has."""
        messages = self.session.messages
        seen, counted = self._counted
        if not counted or seen > len(messages):
            return room.tokens(messages) + len(str(self._menu() or "")) // 4
        return counted + room.tokens(messages[seen:])

    def _make_room(self, now: bool = False) -> bool:
        """Shorten the memory when it is nearly full (`now`: whatever the
        numbers say). True when it is shorter than before."""
        if not self.room_at or not (now or self._used() > self.room_at):
            return False
        before = self.session.snapshot()
        shorter = room.without_old_results(before)
        saved = room.tokens(before) - room.tokens(shorter)
        told = None
        if now or self._used() - saved > 0.7 * self.room_at:
            shorter = room.without_old_results(before, keep=2)
            try:
                # Refused by the server: the window is smaller than we were
                # told, so what there is now is the measure.
                space = (min(self.room_at, room.tokens(shorter) // 2)
                         if now else self.room_at)
                rewritten = room.summarized(
                    shorter, self._question, space,
                    lambda asked: self.call_model(asked, None, (
                        None if self.stop is None else lambda piece: False)))
                if rewritten is not shorter:
                    shorter = rewritten
                    told = room.tokens(before), room.tokens(shorter)
            except Exception:
                pass            # no summary: the shorter results have to do
        if self.stop is not None and self.stop.is_set():
            return False        # Esc: the memory stays as it was
        if room.tokens(shorter) >= room.tokens(before):
            return False
        self.session.replace(shorter)
        self._counted = (0, 0)
        if told and self.on_room is not None:
            self.on_room(*told)
        return True

    def _chat(self, on_token, extra: list[dict] | None = None) -> dict:
        """One model call that a stop ends at once.

        The stop flag used to be read when a token arrived. None arrives while
        the server reads a long prompt, nor while a tool call is being
        written, nor at all without streaming, so Esc took nine seconds on an
        8B model (measured) and could take minutes on a slow one. The call
        runs on a helper thread; on a stop this returns and the helper closes
        its connection at the first thing it hears. `extra`: messages for this
        call only, which the memory does not keep.
        """
        messages = [*self.session.messages, *(extra or [])]
        if self.pictures is None:
            return self.call_model(messages, self._menu(), on_token)
        return self.pictures.ask(
            lambda asked: self.call_model(asked, self._menu(), on_token),
            messages)

    def call_model(self, messages: list[dict], tools, on_token) -> dict:
        """`_chat` for any messages: /compact asks for its summary here."""
        if self.stop is None:
            return (self.llm.chat(messages, tools=tools) if on_token is None
                    else self.llm.chat(messages, tools=tools,
                                       on_token=on_token))
        abandoned = threading.Event()
        box: dict = {}

        def heard(piece: str) -> bool:
            # Its own flag, not self.stop: that one is cleared for the next
            # question, and a call left behind must not write into it.
            return True if abandoned.is_set() else on_token(piece)

        def call() -> None:
            try:
                box["reply"] = (
                    self.llm.chat(messages, tools=tools) if on_token is None
                    else self.llm.chat(messages, tools=tools, on_token=heard))
            except BaseException as exc:
                box["error"] = exc

        worker = threading.Thread(
            target=contextvars.copy_context().run, args=(call,), daemon=True,
            name="ovat-model-call")
        worker.start()
        while worker.is_alive():
            worker.join(0.05)
            if self.stop.is_set() and worker.is_alive():
                abandoned.set()
                self._left_behind = worker
                return {"finish_reason": "stop", "content": None,
                        "tool_calls": None, "usage": None}
        if "error" in box:
            raise box["error"]
        return box["reply"]

    @staticmethod
    def _sources_in(result) -> list[str]:
        """Source paths carried by a tool result, in order, deduplicated.

        Retrieval tools return [{"text", "source", "distance"}, ...]. The loop
        stringifies that for the model, so the paths were lost to everything
        downstream -- and the CITATION then depended on the model choosing to
        repeat them, which on live hardware it did most of the time but not
        always. Capturing them here means OVAT can state the sources itself.
        """
        if not isinstance(result, list):
            return []
        found = []
        for item in result:
            if isinstance(item, dict):
                source = item.get("source")
                if source and source not in found:
                    found.append(source)
        return found

    def _execute(self, name: str, args: dict) -> str:
        """Run one tool by name and always return a string result for the model.

        Missing tools, runtime exceptions, and non-string outputs are converted
        into readable messages so the model can recover on the next turn.
        """
        # An unknown name is refused, never swapped for the closest one: by
        # spelling alone "search" is nearer to web_search than to search_docs,
        # and a swap runs a tool nobody asked for. The model reads the list
        # and asks again.
        if name not in self.tools:
            available = ", ".join(self.tools.keys())
            return f"Error: tool '{name}' is not available. Available tools: {available}"
        wrong = _wrong_arguments(name, self.tools[name], args)
        if wrong:
            self._last_sources = []
            return wrong
        try:
            result = self.tools[name]["function"](**args)
        except Exception as exc:
            self._last_sources = []
            return f"Error: tool '{name}' raised {type(exc).__name__}: {exc}"
        self._last_sources = self._sources_in(result)
        return str(result)

    def run(self, user_message: str) -> str:
        """Run the full agent loop for one user message and return the final text."""
        with self._steering_lock:
            self._steering.clear()
            self._steering_open = True
        self.session.add_user(user_message)
        self._question = self.session.messages[-1]
        if self._counted[0] >= len(self.session.messages):
            self._counted = (0, 0)          # another conversation since then

        # Telemetry trace for the run (latency, token usage, tool calls).
        run_started = time.monotonic()
        turns: list[dict] = []
        # A one-element list so the nested _finish closure can set it without
        # a `nonlocal` declaration, matching how `turns` is shared.
        undecoded = [False]
        empty = [False]
        self.last_trace = {"engine": self.engine_name, "turns": turns, "totals": {}}

        def _total(key: str):
            """Sum a per-turn count, or None if NO turn reported one.
            Absent is not zero; see ovat/agent/usage.py."""
            return sum_known(t[key] for t in turns)

        def _finish(answer: str) -> str:
            # No more guidance for this run. A run that ends some other way
            # (cancelled, cut off, out of steps) drops what it had not used.
            with self._steering_lock:
                self._steering_open = False
                self._steering.clear()
            self.last_trace["context_tokens"] = context_after(
                (t["prompt_tokens"], t["completion_tokens"]) for t in turns)
            self.last_trace["totals"] = {
                "turns": len(turns),
                "latency_s": round(time.monotonic() - run_started, 3),
                "prompt_tokens": _total("prompt_tokens"),
                "completion_tokens": _total("completion_tokens"),
                "tool_calls": sum(len(t["tool_calls"]) for t in turns),
                # True when a tool call came back as text and was never run.
                # Without this the trace shows tool_calls: 0, which reads as
                # "the model chose not to use a tool" rather than "the request
                # could not be decoded".
                "undecoded_tool_call": undecoded[0],
                # True when the reply carried no answer once reasoning was
                # removed. Distinct from undecoded_tool_call: there the markup
                # survives, here the parser ate it.
                "empty_answer": empty[0],
                # True when the LAST turn was CUT at model.max_tokens rather than
                # ending on its own (an earlier cut was gone on from). It travels beside undecoded_tool_call
                # because the two arrive together and mean different things:
                # the markup is a fragment because the reply was truncated,
                # not because the parser is wrong. Reading a trace without
                # this, the only visible symptom is the parser one.
                "truncated": bool(turns
                                  and turns[-1]["finish_reason"] == "length"),
                # Flag failed runs ("Error: ...") so CLI exit codes and callers
                # can distinguish failure from successful plain-text answers.
                "failed": bool(undecoded[0] or empty[0]
                               or answer.startswith("Error: ")),
            }
            return answer

        nudged = False
        extra: list[dict] = []          # goes with the next request only
        partial = ""                    # the answer so far, when it was cut
        cuts = 0
        # How often the same call has failed the same way in this run.
        failures: dict[tuple, int] = {}
        for step in range(1, self.max_iterations + 1):
            if self.stop is not None and self.stop.is_set():
                # Recorded as the assistant's turn so the history still
                # alternates: it can end on a tool result here, and the next
                # question would otherwise follow it directly.
                self.session.add_assistant(content=CANCELLED_TEXT)
                return _finish(CANCELLED_TEXT)
            self._take_steering()
            # BEAT 1, ASK: timed, and the token usage OVMS reports per
            # response is kept instead of dropped.
            ask_started = time.monotonic()
            self._make_room()
            try:
                reply = self._ask_llm(extra)
            except Exception as exc:
                # The estimate was too low, or the window smaller than said.
                if not (self.room_at and room.too_long(exc)
                        and self._make_room(now=True)):
                    raise
                reply = self._ask_llm(extra)
            extra = []
            usage = reply.get("usage") or {}
            if usage.get("prompt_tokens"):
                self._counted = (len(self.session.messages),
                                 usage["prompt_tokens"])
            turn = {
                "latency_s": round(time.monotonic() - ask_started, 3),
                "finish_reason": reply["finish_reason"],
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "tool_calls": [],
            }
            turns.append(turn)

            # BEAT 2, READ. The DECIDER is the payload, not the label.
            #
            # A server can decode a tool call perfectly and still report
            # finish_reason "stop". OVMS documents exactly that for NPU
            # serving -- "finish reason is always set to stop" -- in the same
            # demo whose own pull command passes --tool_parser hermes3. So the
            # call IS decoded and IS sitting in message.tool_calls while the
            # label says the model stopped talking.
            #
            # Keying the decision on the label meant that call was read as
            # prose and answered around: no tool ran, and it looked identical
            # to the wrong-parser failure handled below while having the
            # opposite cause. finish_reason is still recorded in the trace,
            # and still used -- but only for the malformed case just below.
            tool_calls = reply.get("tool_calls") or []
            for call in tool_calls:
                # Before anything else sees them: the memory, the person who is
                # asked and the tool all get the call as it was meant.
                better = mended(_parse_args(call.function.arguments) or {},
                                self.tools.get(call.function.name) or {})
                if better:
                    call.function.arguments = json.dumps(
                        better, ensure_ascii=False)
            if partial:
                # One message in the memory, as if it had never been cut.
                reply = {**reply, "content":
                         partial + _answer_in(reply["content"])}

            # The label says tools, the payload carries none. Re-asking with
            # unchanged history would spin the same reply until
            # max_iterations, so surface it immediately instead.
            if not tool_calls and reply["finish_reason"] == "tool_calls":
                self.session.add_assistant(content=reply["content"])
                return _finish(reply["content"] or (
                    "Error: the model reported tool_calls but sent none."
                ))

            # Final text answer; normalize None content to "" so CLI output never prints "None".
            if not tool_calls:
                if self.stop is not None and self.stop.is_set():
                    self.session.add_assistant(content=CANCELLED_TEXT)
                    return _finish(CANCELLED_TEXT)
                if (reply["finish_reason"] == "length" and cuts < MAX_CUTS
                        and step < self.max_iterations):
                    so_far = reply["content"] or ""
                    if looks_like_undecoded_tool_call(so_far):
                        cuts += 1
                        extra = [{"role": "assistant", "content":
                                  "(a tool call that was cut off)"},
                                 {"role": "user", "content": SMALLER_CALL}]
                        continue
                    if says_nothing(so_far):
                        # Reasoning, or a call the server kept to itself. The
                        # same again is likely, so once has to do.
                        if not cuts:
                            cuts = MAX_CUTS
                            extra = [{"role": "assistant", "content": "..."},
                                     {"role": "user", "content": NOTHING_CAME}]
                            continue
                    else:
                        cuts += 1
                        partial = _answer_in(so_far)
                        extra = [{"role": "assistant", "content": partial},
                                 {"role": "user", "content": GO_ON}]
                        continue
                if (not nudged and reply["finish_reason"] != "length"
                        and any(t["tool_calls"] for t in turns)
                        and says_nothing(reply["content"] or "")):
                    # Small models now and then go quiet right after a tool
                    # result (seen live with Gemma 4 E4B). At temperature 0
                    # the same messages give the same silence, so it is asked
                    # once more with one line added. Neither the line nor the
                    # empty reply is kept in the conversation.
                    nudged = True
                    extra = [{"role": "user", "content": NEXT_STEP}]
                    continue
                self.session.add_assistant(content=reply["content"])
                partial = ""
                # Guidance that arrived while the model was writing its
                # answer is not dropped: ask again, now with it. Checked and
                # closed in one step, so nothing can slip in between.
                with self._steering_lock:
                    more = bool(self._steering)
                    self._steering_open = more
                if more:
                    continue
                content = reply["content"] or ""
                # A tool call the server could not decode arrives HERE, as
                # prose, and handing it back as the answer is the worst
                # available outcome: it reads as a fluent reply while no tool
                # ran. Seen live with malformed qwen3coder markup the parser
                # correctly refused. Report it as the failure it is, and mark
                # the trace so `--trace` does not show a clean tool_calls: 0.
                #
                # The markup is deliberately NOT parsed into a real call.
                # Guessing at broken output trades a loud failure for a silent
                # wrong answer.
                if looks_like_undecoded_tool_call(content):
                    undecoded[0] = True
                    # A reply that hit the max_tokens ceiling was CUT, and a
                    # cut tool call is a fragment for exactly that reason.
                    # Blaming the parser or the KV cache here sends the reader
                    # to check two things that are both fine -- measured: a
                    # runaway generation stopped dead on completion_tokens ==
                    # max_tokens and reported "usually a tool_parser that does
                    # not match", with the parser correct and the cache at 15%.
                    # finish_reason "length" is the server saying so outright.
                    if reply["finish_reason"] == "length":
                        return _finish(
                            "Error: the reply hit the model.max_tokens "
                            "ceiling mid-tool-call, so the markup was cut off "
                            "and no tool ran. This is NOT a tool_parser or a "
                            "KV cache problem.\n"
                            "A model that generates this much before asking "
                            "for a tool is usually stuck repeating itself; "
                            "greedy decoding (temperature: 0.0) makes that "
                            "likelier. Raising model.max_tokens lets it run "
                            "longer, but the run that needs raising is "
                            "normally the run that has gone wrong.")
                    return _finish(
                        "Error: the model asked for a tool but the server "
                        "could not decode the request, so no tool ran.\n"
                        "Three causes, commonest first:\n"
                        "  1. the MODEL emitted malformed markup. Measured on "
                        "an AI PC with Qwen3.5-4B and the correct "
                        "qwen3coder parser, on a healthy server: it wrote "
                        "<parameter=city> and then closed </function> without "
                        "ever closing </parameter>. The block was complete "
                        "and finish_reason was a clean \"stop\" -- nothing was "
                        "cut off, the markup was simply wrong, and the parser "
                        "was right to refuse it. Nothing on this machine can "
                        "fix that; retry, or use a model that emits the "
                        "format cleanly.\n"
                        "  2. the wrong tool_parser for this model family "
                        "(Qwen3.5 needs qwen3coder, Qwen3 needs hermes3). "
                        "Check it once; if it is right, it is not this.\n"
                        "  3. a full STATIC KV cache. OVMS terminates a "
                        "request when no more cache can be assigned to it, "
                        "'even before reaching stopping criteria', which cuts "
                        "the markup mid-block. This applies only when "
                        "model.ovms_cache_size_gb is set: an unset cache is "
                        "dynamic, grows, and reads near 100% as its normal "
                        "state. Check `ovat telemetry` for the cache TYPE "
                        "before believing this one.\n"
                        "The raw reply is in the session history and the "
                        "trace; it is deliberately not repeated here, because "
                        "printing it is what made this look like an answer in "
                        "the first place.")
                # Third shape of the same failure, and the quietest. A parser
                # that does not match the model's format can SWALLOW the call
                # instead of passing it through: measured live with hermes3
                # forced onto Qwen3.5, the reply was reasoning, then </think>,
                # then nothing. Zero tool calls, no markup for the check above
                # to find, finish_reason a clean "stop" -- and bench scored the
                # row ok. An empty answer is the only evidence left, so it is
                # treated as evidence.
                if says_nothing(content):
                    empty[0] = True
                    if reply["finish_reason"] == "length":
                        # Cut at the token ceiling: the model was still
                        # reasoning. A tool_parser has nothing to do with it
                        # (measured: a Qwen3.5 API subagent at temperature 0
                        # spent all 2048 tokens thinking about "Say PONG").
                        return _finish(
                            "Error: the model used all of its max_tokens "
                            "without an answer or a complete tool call: most "
                            "likely it was still thinking. Turn "
                            "thinking off (model.enable_thinking: false, or "
                            "enable_thinking: false on an api subagent) or "
                            "raise max_tokens. This is NOT a tool_parser "
                            "problem.")
                    hint = (" Ask again. If it keeps happening, the model "
                            "may be too small to use tools (Qwen3.5-0.8B "
                            "does this; a 4B one does not), or model."
                            "tool_parser does not match it (Qwen3.5 needs "
                            "qwen3coder, Qwen3 needs hermes3)." if self.tools
                            else "")
                    return _finish(
                        "Error: the model returned no answer. Its reply "
                        "contained only reasoning, or nothing at all." + hint)
                return _finish(content)

            # Record the assistant's tool requests serialized as plain JSON dicts.
            self.session.add_assistant(
                content=reply["content"],
                tool_calls=_serialize_tool_calls(tool_calls),
            )
            partial = ""
            nudged = False              # it went on, so it may be asked again

            # ACT and REPORT: execute each requested tool and append its output
            # before starting the next model turn.
            in_this_reply: set[tuple[str, str]] = set()
            for position, call in enumerate(tool_calls):
                name = call.function.name
                args = _parse_args(call.function.arguments)
                same = (name, json.dumps(args, sort_keys=True, default=str))
                # Several calls in one reply are made blind: the model has
                # seen none of their results yet. A 4B model working on code
                # sent 112 in one go, most of them the same failing read
                # (seen live), and the turn never came back.
                held = None
                if args is not None and same in in_this_reply:
                    held = ("Error: not run again: this is the same call as "
                            "one above in this reply. Use that result.")
                elif position >= MAX_CALLS_PER_REPLY:
                    held = (f"Error: not run: more than {MAX_CALLS_PER_REPLY} "
                            f"calls in one reply. Read the results above, "
                            f"then decide on the next step.")
                if held is not None:
                    turn["tool_calls"].append({
                        "name": name, "arguments": args, "duration_s": 0.0,
                        "result_chars": len(held), "sources": []})
                    self.session.add_tool_result(call.id, held)
                    continue
                in_this_reply.add(same)
                tool_started = time.monotonic()
                # Cleared per CALL. _execute only sets it on paths where a
                # tool actually ran, so a call that never did -- broken JSON,
                # or a tool that does not exist -- otherwise reported the
                # PREVIOUS call's sources, and `ovat run` printed those as the
                # citations for this answer.
                self._last_sources = []
                if args is None and reply["finish_reason"] == "length":
                    result = f"Error: {SMALLER_CALL}"
                elif args is None:
                    # Broken JSON from the model: report it AS the tool result
                    # so the model reads its own mistake and can retry.
                    result = (f"Error: arguments for tool '{name}' were not "
                              f"valid JSON: {call.function.arguments!r}")
                else:
                    result = self._execute(name, args)
                    if result.startswith("Error:"):
                        failures[same, result] = failures.get(
                            (same, result), 0) + 1
                        if failures[same, result] >= 3:
                            result += (" You have now made this exact call "
                                       f"{failures[same, result]} times with "
                                       "this result. Do something different, "
                                       "or tell the user what is in the way.")
                entry = {
                    "name": name,
                    "arguments": args,
                    "duration_s": round(time.monotonic() - tool_started, 3),
                    "result_chars": len(result),
                    # So a caller can cite sources without relying on the
                    # model to have repeated them in its prose.
                    "sources": self._last_sources,
                }
                turn["tool_calls"].append(entry)
                self.session.add_tool_result(call.id, result)

        # Exhausted max_iterations without reaching a final text response.
        msg = (f"Error: I reached my max of {self.max_iterations} "
               f"steps without a final answer.")
        self.session.add_assistant(content=msg)
        return _finish(msg)
