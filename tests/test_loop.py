# tests/test_loop.py
"""Tests for ``AgentLoop`` using ``FakeLLMProvider`` without live model inference."""
from ovat.agent.loop import AgentLoop
from tests.conftest import FakeLLMProvider, make_tool_call, reply


def _weather_tool(calls_log=None):
    """Minimal dummy tool for agent loop unit tests."""
    def get_weather(city: str) -> str:
        if calls_log is not None:
            calls_log.append(city)
        return f"It is sunny in {city}."

    schema = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    return {"get_weather": {"schema": schema, "function": get_weather}}


def test_loop_answers_directly_when_no_tool_needed():
    llm = FakeLLMProvider([reply("stop", content="Hello there.")])
    agent = AgentLoop(llm, tools={})
    assert agent.run("hi") == "Hello there."


def test_loop_runs_a_tool_then_answers():
    called = []
    llm = FakeLLMProvider([
        reply("tool_calls", tool_calls=[make_tool_call("tc_1", "get_weather", {"city": "Tokyo"})]),
        reply("stop", content="It is sunny in Tokyo."),
    ])
    agent = AgentLoop(llm, tools=_weather_tool(called))
    out = agent.run("weather in Tokyo?")

    assert out == "It is sunny in Tokyo."
    assert called == ["Tokyo"]                       # underlying Python callable executed
    roles = [m["role"] for m in agent.session.messages]
    assert roles == ["user", "assistant", "tool", "assistant"]


def test_loop_runs_parallel_tool_calls():
    called = []
    llm = FakeLLMProvider([
        reply("tool_calls", tool_calls=[
            make_tool_call("tc_1", "get_weather", {"city": "Tokyo"}),
            make_tool_call("tc_2", "get_weather", {"city": "Paris"}),
        ]),
        reply("stop", content="done"),
    ])
    agent = AgentLoop(llm, tools=_weather_tool(called))
    agent.run("two cities")

    assert called == ["Tokyo", "Paris"]
    tool_ids = {m["tool_call_id"] for m in agent.session.messages if m["role"] == "tool"}
    assert tool_ids == {"tc_1", "tc_2"}


def test_loop_handles_unknown_tool():
    llm = FakeLLMProvider([
        reply("tool_calls", tool_calls=[make_tool_call("tc_1", "no_such_tool", {})]),
        reply("stop", content="recovered"),
    ])
    agent = AgentLoop(llm, tools={})
    assert agent.run("call a missing tool") == "recovered"
    tool_msg = next(m for m in agent.session.messages if m["role"] == "tool")
    assert "not available" in tool_msg["content"]


def test_loop_handles_tool_that_raises():
    def boom() -> str:
        raise ValueError("kaboom")

    tools = {"boom": {
        "schema": {"type": "function", "function": {
            "name": "boom", "description": "always raises",
            "parameters": {"type": "object", "properties": {}}}},
        "function": boom,
    }}
    llm = FakeLLMProvider([
        reply("tool_calls", tool_calls=[make_tool_call("tc_1", "boom", {})]),
        reply("stop", content="handled"),
    ])
    agent = AgentLoop(llm, tools=tools)
    assert agent.run("trigger an error") == "handled"
    tool_msg = next(m for m in agent.session.messages if m["role"] == "tool")
    assert "kaboom" in tool_msg["content"]


def test_loop_stops_at_max_iterations():
    # The fake always asks for a tool and never says stop. The guard must end it.
    endless = [reply("tool_calls",
                     tool_calls=[make_tool_call(f"tc_{i}", "get_weather", {"city": "X"})])
               for i in range(50)]
    agent = AgentLoop(FakeLLMProvider(endless), tools=_weather_tool(), max_iterations=3)
    assert "max of 3 steps" in agent.run("loop forever")


# The run trace (Layer 7 observability)

def test_run_trace_records_turns_tokens_and_tool_calls():
    tool_reply = reply("tool_calls", tool_calls=[
        make_tool_call("tc_1", "get_weather", {"city": "Tokyo"})])
    tool_reply["usage"] = {"prompt_tokens": 100, "completion_tokens": 20}
    final_reply = reply("stop", content="sunny")
    final_reply["usage"] = {"prompt_tokens": 150, "completion_tokens": 10}

    agent = AgentLoop(FakeLLMProvider([tool_reply, final_reply]),
                      tools=_weather_tool())
    agent.run("weather?")

    trace = agent.last_trace
    assert trace["engine"] == "native"
    assert len(trace["turns"]) == 2
    assert trace["turns"][0]["finish_reason"] == "tool_calls"
    assert trace["turns"][0]["prompt_tokens"] == 100
    (tool_call,) = trace["turns"][0]["tool_calls"]
    assert tool_call["name"] == "get_weather"
    assert tool_call["arguments"] == {"city": "Tokyo"}
    assert tool_call["duration_s"] >= 0
    assert tool_call["result_chars"] > 0
    totals = trace["totals"]
    assert totals == {"turns": 2, "latency_s": totals["latency_s"],
                      "prompt_tokens": 250, "completion_tokens": 30,
                      "tool_calls": 1,
                      # False on a healthy run; True when a tool call came back
                      # as text and never ran. Asserted here as part of the
                      # exact shape so a future key cannot be added silently.
                      "undecoded_tool_call": False,
                      "empty_answer": False,
                      # False when every turn ended on its own. True means a
                      # turn was cut at model.max_tokens, which is why a
                      # tool call can arrive as a fragment without the parser
                      # or the KV cache being at fault.
                      "truncated": False,
                      # False on a healthy run. `ovat run` reads this to decide
                      # its exit code: the loop returns its failures AS the
                      # answer text, so without a flag a failed run exited 0
                      # and no script could tell it apart from a good one.
                      "failed": False}


def test_run_trace_survives_replies_without_usage():
    # conftest.reply() carries no usage key; exactly what a provider that
    # doesn't report tokens looks like. The trace must not crash on it.
    #
    # The total is None, NOT zero. This assertion used to read == 0, which
    # encoded a real bug: a server that sends no usage block would produce
    # "prompt_tokens": 0 in the trace, and that reads as "this run used no
    # tokens" rather than "nobody told us". A benchmark built on that number
    # is quietly wrong, which is the worst kind.
    agent = AgentLoop(FakeLLMProvider([reply("stop", content="hi")]), tools={})
    agent.run("hello")
    assert agent.last_trace["totals"]["prompt_tokens"] is None
    assert agent.last_trace["turns"][0]["prompt_tokens"] is None
    # Turn count is genuinely known, so it stays a number.
    assert agent.last_trace["totals"]["turns"] == 1


# The three "model misbehaves" edge cases


def test_none_content_is_reported_rather_than_returned_as_silence():
    """A server may finish with content=None. Two things must be true.

    The original contract here was only the first: never print the literal
    string "None". That still holds. But it returned "" instead, and an empty
    answer turns out to be a SYMPTOM, not a benign edge case -- on live
    hardware a mismatched tool_parser swallowed a reply and produced exactly
    this, with bench scoring the row ok. Returning silence made that
    indistinguishable from a model that simply had nothing to add.

    So content=None is now reported as the failure it almost always is. The
    literal "None" still never appears.
    """
    agent = AgentLoop(FakeLLMProvider([reply("stop", content=None)]), tools={})
    out = agent.run("hi")
    assert "None" not in out                  # the original guarantee
    assert "Error" in out and "no answer" in out.lower()
    assert agent.last_trace["totals"]["empty_answer"] is True


def test_empty_tool_calls_list_returns_immediately_instead_of_spinning():
    # finish_reason says tool_calls but the list is empty. Re-asking with the
    # same history would replay the same broken reply until max_iterations;
    # the loop must bail after ONE request instead.
    llm = FakeLLMProvider([reply("tool_calls", tool_calls=[])] * 10)
    agent = AgentLoop(llm, tools=_weather_tool(), max_iterations=10)
    out = agent.run("confuse the loop")
    assert "tool_calls but sent none" in out
    assert len(llm.calls) == 1                       # no wasted re-asks


def test_malformed_json_args_are_reported_to_the_model_not_swallowed():
    from types import SimpleNamespace
    called = []
    broken = SimpleNamespace(                        # arguments is NOT valid JSON
        id="tc_1", type="function",
        function=SimpleNamespace(name="get_weather", arguments="{city: Tokyo"),
    )
    llm = FakeLLMProvider([
        reply("tool_calls", tool_calls=[broken]),
        reply("stop", content="recovered"),
    ])
    agent = AgentLoop(llm, tools=_weather_tool(called))
    assert agent.run("broken json") == "recovered"
    assert called == []                              # the tool never ran blind
    tool_msg = next(m for m in agent.session.messages if m["role"] == "tool")
    assert "not valid JSON" in tool_msg["content"]   # the model sees its mistake


def test_an_undecoded_tool_call_is_not_returned_as_the_answer():
    """Raw tool-call markup arriving with finish_reason "stop" is a FAILURE.

    Measured on the AI PC (v0.9.3, tool_parser: qwen3coder): on one OVMS
    instance the model emitted malformed markup -- <parameter=search_docs>
    where it should write <function=search_docs>, plus a closing </function>
    with no opener -- so the server's parser legitimately could not decode it
    and handed the whole thing back as content. finish_reason "stop",
    tool_calls 0, exit 0, and that markup became the ANSWER.

    4/4 consecutive runs on that instance; 12/13 fine after a restart. The
    cause is unresolved and may be unfixable from here -- OVAT cannot stop a
    model emitting bad output. What it CAN stop is presenting the result as a
    fluent answer while no tool ran, which is the worst available outcome.

    The loop already guards the mirror case just below this one (finish_reason
    IS tool_calls but the list is empty), so this is the same treatment for the
    same class of defect.
    """
    from ovat.agent.loop import AgentLoop

    class RawMarkupLLM:
        def chat(self, messages, tools=None):
            return {"finish_reason": "stop",
                    "content": ("<tool_call>\n<parameter=search_docs>\n"
                                "<parameter=query>budget</parameter>\n"
                                "</function>\n</tool_call>"),
                    "tool_calls": None, "usage": None, "raw": None}

    agent = AgentLoop(RawMarkupLLM(), tools={}, max_iterations=3)
    answer = agent.run("what is the memory budget?")

    assert "<tool_call>" not in answer, "raw markup became the answer"
    assert "Error" in answer                      # it is reported AS a failure
    assert "tool_parser" in answer                # and names the likely cause
    # The trace must not read as a clean run that simply used no tools.
    assert agent.last_trace["totals"].get("undecoded_tool_call") is True


def test_a_normal_answer_is_untouched_by_that_guard():
    """The guard must not fire on ordinary prose."""
    from ovat.agent.loop import AgentLoop

    class PlainLLM:
        def chat(self, messages, tools=None):
            return {"finish_reason": "stop", "content": "Under 8 GB.",
                    "tool_calls": None, "usage": None, "raw": None}

    agent = AgentLoop(PlainLLM(), tools={}, max_iterations=3)
    assert agent.run("q") == "Under 8 GB."
    assert not agent.last_trace["totals"].get("undecoded_tool_call")


def test_a_reply_that_says_nothing_is_reported_not_returned_as_an_answer():
    """The quietest member of the no-tool-called family.

    Found on the AI PC (v0.9.6) by deliberately forcing tool_parser: hermes3
    onto a Qwen3.5 model. hermes3 does not merely fail to decode that format --
    it SWALLOWS the call. The reply was reasoning, then </think>, then nothing:

        tool_calls 0, undecoded_tool_call False, and `bench` scored the row ok.

    So neither existing guard sees it. There is no markup left for
    looks_like_undecoded_tool_call to find, and finish_reason is a clean
    "stop". An empty answer is the only remaining evidence, which makes it
    worth treating as evidence: a model with genuinely nothing to say is
    vanishingly rare, a pipeline that ate the reply is not.
    """
    from ovat.agent.loop import AgentLoop

    class SwallowedLLM:
        def chat(self, messages, tools=None):
            # Reasoning, terminator, and then nothing at all.
            return {"finish_reason": "stop",
                    "content": "The user wants the memory budget.</think>",
                    "tool_calls": None, "usage": None, "raw": None}

    agent = AgentLoop(SwallowedLLM(), tools={}, max_iterations=3)
    answer = agent.run("what is the memory budget?")

    assert answer, "an empty answer was returned as if it were a reply"
    assert "Error" in answer
    assert "no answer" in answer.lower()
    assert agent.last_trace["totals"].get("empty_answer") is True


def test_a_real_answer_is_never_mistaken_for_an_empty_one():
    """Reasoning followed by actual content must pass through untouched."""
    from ovat.agent.loop import AgentLoop

    class ThinkingLLM:
        def chat(self, messages, tools=None):
            return {"finish_reason": "stop",
                    "content": "Deciding what they meant.</think>Under 8 GB.",
                    "tool_calls": None, "usage": None, "raw": None}

    agent = AgentLoop(ThinkingLLM(), tools={}, max_iterations=3)
    # The raw text is preserved -- stripping reasoning is a DISPLAY concern,
    # and --trace plus the session must keep what the model actually sent.
    assert "Under 8 GB." in agent.run("q")
    assert not agent.last_trace["totals"].get("empty_answer")


def test_an_undecoded_tool_call_names_the_cache_as_well_as_the_parser():
    """The parser is the obvious cause and often not the real one.

    Measured on an AI PC: 4/4 runs failed with a correct tool_parser on a
    server whose KV cache was at 98-100%, and 17/17 succeeded on a freshly
    started one. The old message named only the parser, which sent a whole
    verification session chasing a component that was working.
    """
    class CutOffMidCall:
        """What a full KV cache produces: generation stops mid-markup, so the
        server has a fragment to parse and correctly refuses it."""

        def chat(self, messages, tools=None):
            return {"finish_reason": "stop",
                    "content": "<tool_call>\n<function=search_docs>\n<parameter=",
                    "tool_calls": None, "usage": None, "raw": None}

    agent = AgentLoop(CutOffMidCall(), tools={}, max_iterations=2)
    answer = agent.run("anything")

    assert agent.last_trace["totals"]["undecoded_tool_call"] is True
    assert agent.last_trace["totals"]["failed"] is True
    # All three causes are offered. The cache one is deliberately qualified
    # as STATIC: an unset cache is dynamic, grows, and sits near 100% as its
    # normal working state, so an unqualified "the cache is full" sent
    # readers to restart a server that was fine.
    assert "tool_parser" in answer
    assert "KV cache" in answer
    assert "ovms_cache_size_gb" in answer
    assert "malformed" in answer


def test_a_decoded_tool_call_runs_even_when_finish_reason_says_stop():
    """The payload decides, not the label. This is the NPU case.

    OVMS's own NPU serving demo states "finish reason is always set to stop"
    as a platform limitation, and the SAME demo pulls the model with
    --tool_parser hermes3. So on NPU a tool call is decoded correctly, arrives
    in message.tool_calls, and is announced with finish_reason "stop".

    The loop used to branch on finish_reason alone, so it read that decoded
    call as prose and answered around it: no tool ran, no error, a fluent
    reply. Indistinguishable from the wrong-parser failure, and caused by the
    opposite thing.

    Back the fix out and this fails: the loop returns "Let me look that up."
    and `called` stays empty.
    """
    called = []
    llm = FakeLLMProvider([
        # Exactly what an NPU-served reply looks like: a real decoded call,
        # labelled "stop".
        reply("stop", content="Let me look that up.",
              tool_calls=[make_tool_call("tc_1", "get_weather",
                                         {"city": "Tokyo"})]),
        reply("stop", content="It is sunny in Tokyo."),
    ])
    agent = AgentLoop(llm, tools=_weather_tool(called))
    out = agent.run("weather in Tokyo?")

    assert called == ["Tokyo"]                 # the tool actually ran
    assert out == "It is sunny in Tokyo."
    assert agent.last_trace["totals"]["tool_calls"] == 1
    assert agent.last_trace["totals"]["failed"] is False


def test_the_label_saying_tool_calls_with_an_empty_payload_still_reports_it():
    """The malformed case must survive the change above.

    finish_reason "tool_calls" with nothing attached is a broken reply, not an
    answer. Re-asking with unchanged history would spin until max_iterations,
    so it is surfaced on the first round.
    """
    llm = FakeLLMProvider([reply("tool_calls", content=None, tool_calls=[])])
    agent = AgentLoop(llm, tools=_weather_tool(), max_iterations=3)
    out = agent.run("weather in Tokyo?")

    assert "reported tool_calls but sent none" in out
    assert len(llm.calls) == 1                 # asked once, did not spin


def test_a_reply_cut_at_max_tokens_blames_the_ceiling_not_the_parser():
    """The same fragment, with finish_reason "length", has a DIFFERENT cause.

    Measured on the AI PC: a runaway generation stopped dead on
    completion_tokens == max_tokens (4096) and the loop reported "usually a
    tool_parser that does not match this model" and "restart OVMS, or raise
    ovms_cache_size_gb" -- with the parser correct and the cache at 15%. Both
    remedies were wrong, and both cost a reader time.

    The server already says which it is; "length" is not "stop".
    """
    class CutAtTheCeiling:
        def chat(self, messages, tools=None):
            return {"finish_reason": "length",
                    "content": "<tool_call>\n<function=search_docs>\n<parameter=",
                    "tool_calls": None,
                    "usage": {"prompt_tokens": 531, "completion_tokens": 4096},
                    "raw": None}

    agent = AgentLoop(CutAtTheCeiling(), tools={}, max_iterations=2)
    answer = agent.run("anything")
    totals = agent.last_trace["totals"]

    assert totals["undecoded_tool_call"] is True
    assert totals["truncated"] is True
    assert totals["failed"] is True
    assert "max_tokens" in answer
    # The two wrong remedies must NOT be recommended here.
    assert "NOT a tool_parser" in answer
    assert "ovms_cache_size_gb" not in answer


def test_an_untruncated_fragment_blames_the_model_first():
    """A complete but MALFORMED block is the commonest cause, and was missing.

    Measured on the AI PC with Qwen3.5-4B, the correct qwen3coder parser and a
    healthy dynamic cache at 18%: the model wrote <parameter=city>, then
    closed </function> and </tool_call> without ever closing </parameter>.
    78 completion tokens, finish_reason "stop" -- nothing was cut off. The
    diagnosis offered only "wrong parser" and "full KV cache", so it sent the
    reader to check two things that were both fine, six times in a row.
    """
    malformed = ("<tool_call>\n<function=get_weather>\n<parameter=city>\n"
                 "Tokyo\n</function>\n</tool_call>\n")

    class MalformedCall:
        def chat(self, messages, tools=None):
            return {"finish_reason": "stop", "content": malformed,
                    "tool_calls": None, "usage": None, "raw": None}

    agent = AgentLoop(MalformedCall(), tools={}, max_iterations=2)
    answer = agent.run("anything")

    assert agent.last_trace["totals"]["truncated"] is False
    assert agent.last_trace["totals"]["undecoded_tool_call"] is True
    # The model's own markup comes first, and the cache caveat is qualified.
    assert "malformed" in answer
    assert answer.index("malformed") < answer.index("tool_parser")
    assert "STATIC" in answer


def test_a_failed_call_never_inherits_the_previous_calls_sources():
    """The trace's per-call `sources` is what `ovat run` prints as citations.

    _last_sources was set only on the success and exception paths, so a call
    to a tool that does not exist, or a call with broken JSON, reported the
    sources of whichever call ran BEFORE it -- and the CLI printed those as
    citations for an answer they had nothing to do with.
    """
    from types import SimpleNamespace

    def search(query, top_k=5):
        return [{"text": "t", "source": "secret/plan.md", "distance": 0.1}]

    tools = {"search_docs": {
        "schema": {"type": "function", "function": {"name": "search_docs"}},
        "function": search}}
    broken = SimpleNamespace(id="tc_3", type="function",
                             function=SimpleNamespace(name="search_docs",
                                                      arguments="{bad json"))
    llm = FakeLLMProvider([
        reply("tool_calls", tool_calls=[
            make_tool_call("tc_1", "search_docs", {"query": "q"})]),
        reply("tool_calls", tool_calls=[
            make_tool_call("tc_2", "zzz_unknown_tool", {}), broken]),
        reply("stop", content="done"),
    ])
    agent = AgentLoop(llm, tools=tools)
    agent.run("q")

    first, second = agent.last_trace["turns"][:2]
    assert first["tool_calls"][0]["sources"] == ["secret/plan.md"]
    assert [c["sources"] for c in second["tool_calls"]] == [[], []], (
        "a call that never ran reported another call's citations")


def test_an_unknown_tool_name_never_runs_a_different_tool():
    """A near-miss name used to run the closest real tool by spelling. With
    both search tools loaded, "search" is closer to web_search than to
    search_docs, so a question about private notes went to the web. No tool
    runs now: the model is told the name is wrong and which names exist."""
    ran = []

    def tool(name):
        return {"schema": {"type": "function", "function": {"name": name}},
                "function": lambda query, top_k=5: ran.append(name) or "hit"}

    tools = {"search_docs": tool("search_docs"), "web_search": tool("web_search")}
    llm = FakeLLMProvider([
        reply("tool_calls", tool_calls=[
            make_tool_call("tc_1", "search", {"query": "budget"})]),
        reply("stop", content="done"),
    ])
    agent = AgentLoop(llm, tools=tools)
    agent.run("q")

    assert ran == [], "a tool the model never named was run"
    tool_msg = next(m for m in agent.session.messages if m["role"] == "tool")
    assert "tool 'search' is not available" in tool_msg["content"]
    assert "search_docs, web_search" in tool_msg["content"]
    (call,) = agent.last_trace["turns"][0]["tool_calls"]
    assert call["name"] == "search"           # traced as asked, nothing ran


# ---- steering: extra guidance for the run in progress --------------------------

def test_steering_is_taken_before_the_next_model_call_and_reported():
    from ovat.agent.events import STEER_TAKEN, EventBus
    bus = EventBus()
    taken = []
    bus.subscribe(lambda e: taken.append(e.data) if e.type == STEER_TAKEN
                  else None)
    agent = None

    def get_weather(city):
        # the person types while the tool runs
        agent.steer("answer in one word")
        return "sunny"
    tools = _weather_tool()
    tools["get_weather"]["function"] = get_weather
    llm = FakeLLMProvider([
        reply("tool_calls", tool_calls=[
            make_tool_call("c1", "get_weather", {"city": "Tokyo"})]),
        reply("stop", content="Sunny.")])
    agent = AgentLoop(llm, tools=tools, events=bus)

    assert agent.run("weather in Tokyo?") == "Sunny."

    # the second model call saw it, after the tool result
    seen = llm.calls[1]["messages"]
    assert seen[-1] == {"role": "user", "content": "answer in one word"}
    assert seen[-2]["role"] == "tool"
    # and the bus said where it sits in the memory
    assert taken == [{"text": "answer in one word", "index": len(seen) - 1}]


def test_steering_that_arrives_during_the_final_answer_is_not_lost():
    agent = None

    class Steering(FakeLLMProvider):
        def chat(self, messages, tools=None):
            if len(self.calls) == 0:
                agent.steer("also mention the date")
            return super().chat(messages, tools=tools)
    llm = Steering([reply("stop", content="First answer."),
                    reply("stop", content="Answer with the date.")])
    agent = AgentLoop(llm, tools={})
    assert agent.run("hi") == "Answer with the date."
    assert len(llm.calls) == 2
    assert llm.calls[1]["messages"][-2:] == [
        {"role": "assistant", "content": "First answer."},
        {"role": "user", "content": "also mention the date"}]


def test_steering_with_no_run_going_is_refused_and_not_kept():
    llm = FakeLLMProvider([reply("stop", content="one")])
    agent = AgentLoop(llm, tools={})
    assert agent.steer("late") is False         # nobody was running
    agent.run("a")
    assert [m["content"] for m in llm.calls[0]["messages"]] == ["a"]
    assert agent.steer("after") is False        # and nobody is now


def test_steering_after_the_answer_is_final_is_refused_not_dropped(
        monkeypatch):
    """Once the loop has decided its answer is final, a steer must come back
    refused (the TUI then sends it as a new question), never be accepted
    and then thrown away with the finished run."""
    from ovat.agent import loop as loop_module
    agent = None
    answers = []
    original = loop_module.looks_like_undecoded_tool_call

    def steer_too_late(text):
        # runs after the final-answer decision, before run() returns
        answers.append(agent.steer("too late"))
        return original(text)
    monkeypatch.setattr(loop_module, "looks_like_undecoded_tool_call",
                        steer_too_late)
    llm = FakeLLMProvider([reply("stop", content="Done.")])
    agent = AgentLoop(llm, tools={})
    assert agent.run("hi") == "Done."
    assert answers == [False] and len(llm.calls) == 1


def _empty_reply_llm(finish_reason):
    class LLM:
        def chat(self, messages, tools=None):
            return {"finish_reason": finish_reason, "content": "",
                    "tool_calls": None, "usage": None, "raw": None}
    return LLM()


def test_an_empty_reply_cut_at_max_tokens_blames_thinking_not_the_parser():
    """A Qwen3.5 API subagent at temperature 0 spent all 2048 tokens
    reasoning about 'Say PONG' and the error pointed at tool_parser."""
    from ovat.agent.loop import AgentLoop
    out = AgentLoop(_empty_reply_llm("length"), tools={},
                    max_iterations=1).run("Say PONG")
    assert "max_tokens" in out and "thinking" in out
    assert "enable_thinking" in out
    assert "tool_parser that does not match" not in out


def test_the_tool_parser_hint_is_only_given_when_there_are_tools():
    from ovat.agent.loop import AgentLoop
    bare = AgentLoop(_empty_reply_llm("stop"), tools={}, max_iterations=1).run("q")
    assert bare.startswith("Error: the model returned no answer")
    assert "tool_parser" not in bare
    with_tool = AgentLoop(_empty_reply_llm("stop"),
                          tools={"t": {"schema": {"type": "function",
                                                  "function": {"name": "t"}},
                                       "fn": lambda **k: "x"}},
                          max_iterations=1).run("q")
    assert "tool_parser" in with_tool


def test_max_iterations_ends_session_with_assistant_turn():
    """When a run hits max_iterations after a tool result, the session must
    still end on an assistant message so the next turn does not send two
    consecutive non-assistant turns or break session.truncate()."""
    endless = [reply("tool_calls",
                     tool_calls=[make_tool_call(f"tc_{i}", "get_weather", {"city": "X"})])
               for i in range(10)]
    agent = AgentLoop(FakeLLMProvider(endless), tools=_weather_tool(), max_iterations=2)
    out = agent.run("loop forever")
    assert "max of 2 steps" in out
    assert agent.session.messages[-1] == {"role": "assistant", "content": out}


def test_stop_during_streaming_returns_cancelled_text_not_partial_or_empty_error():
    """Setting stop while on_token is streaming must return CANCELLED_TEXT,
    not misdiagnose a half-streamed <think> block as an empty answer or
    return a half-sentence as a completed reply."""
    from ovat.agent.events import CANCELLED_TEXT, EventBus

    for first_chunk in ("<think>still thinking", "Half of a sentence"):
        bus = EventBus()

        class MidStreamCancelLLM:
            def chat(self, messages, tools=None, on_token=None):
                parts = []
                for idx, piece in enumerate([first_chunk, " more text"]):
                    if idx == 1:
                        bus.stop.set()
                    parts.append(piece)
                    if on_token is not None and on_token(piece):
                        break
                return {
                    "finish_reason": "stop",
                    "content": "".join(parts),
                    "tool_calls": None,
                    "usage": None,
                }

        loop = AgentLoop(MidStreamCancelLLM(), tools={}, events=bus)
        out = loop.run("question")
        assert out == CANCELLED_TEXT
        assert loop.session.messages[-1] == {
            "role": "assistant", "content": CANCELLED_TEXT}
        assert loop.last_trace["totals"]["empty_answer"] is False
        assert loop.last_trace["totals"]["failed"] is True


def test_loop_treats_non_dict_tool_arguments_as_invalid_json():
    llm = FakeLLMProvider([
        reply("tool_calls", tool_calls=[
            make_tool_call("tc_1", "get_weather", "[1, 2]")]),
        reply("stop", content="recovered"),
    ])
    agent = AgentLoop(llm, tools=_weather_tool())
    assert agent.run("weather?") == "recovered"
    tool_msg = next(m for m in agent.session.messages if m["role"] == "tool")
    assert "not valid JSON" in tool_msg["content"]




def test_a_stop_does_not_wait_for_the_model_to_say_something():
    """Esc was seen only when a token arrived: nine seconds on an 8B model
    still reading its prompt. And the call left behind must not write into
    the next answer."""
    import threading
    import time

    from ovat.agent.events import ANSWER_DELTA, EventBus

    release = threading.Event()
    left_behind = []

    class Slow:
        calls = 0

        def chat(self, messages, tools=None, on_token=None):
            self.calls += 1
            if self.calls == 1:
                release.wait(20)                   # reading a long prompt
                left_behind.append(on_token("late words"))
                return reply("stop", content="late words")
            on_token("fresh")
            return reply("stop", content="fresh")

    bus = EventBus()
    heard = []
    bus.subscribe(lambda e: heard.append(e.data["text"])
                  if e.type == ANSWER_DELTA else None)
    loop = AgentLoop(Slow(), {}, events=bus)
    threading.Timer(0.3, bus.stop.set).start()
    started = time.monotonic()
    assert loop.run("a long one").startswith("Error: cancelled")
    assert time.monotonic() - started < 2

    bus.stop.clear()
    release.set()                       # the first call wakes up only now
    assert loop.run("next") == "fresh"
    deadline = time.monotonic() + 5
    while not left_behind and time.monotonic() < deadline:
        time.sleep(0.01)
    assert left_behind == [True]        # told to close, not listened to
    assert heard == ["fresh"]
    # and the history still alternates for the model
    assert [m["role"] for m in loop.session.messages] == [
        "user", "assistant", "user", "assistant"]


def test_a_model_that_goes_quiet_after_a_tool_is_asked_once_more():
    """Gemma 4 E4B, live: the tool ran, then an empty reply, and the whole
    turn was an error."""
    seen = []

    class Quiet:
        def __init__(self, *replies):
            self.replies = list(replies)

        def chat(self, messages, tools=None):
            seen.append([dict(m) for m in messages])
            return self.replies.pop(0)

    call = reply("tool_calls", tool_calls=[
        make_tool_call("1", "pick", "{}")])
    tools = {"pick": {"schema": {"type": "function",
                                 "function": {"name": "pick"}},
                      "function": lambda: "tea"}}
    loop = AgentLoop(Quiet(call, reply("stop", content=""),
                           reply("stop", content="You picked tea.")), tools)
    assert loop.run("tea or coffee?") == "You picked tea."
    assert seen[2][-1]["role"] == "user" and "answer now" in seen[2][-1][
        "content"]
    # the extra line and the empty reply are not part of the conversation
    assert [m["role"] for m in loop.session.messages] == [
        "user", "assistant", "tool", "assistant"]
    assert not loop.last_trace["totals"]["empty_answer"]

    # twice quiet is still said, and it is asked only once
    loop = AgentLoop(Quiet(call, reply("stop", content=""),
                           reply("stop", content="")), tools)
    assert loop.run("again").startswith("Error: the model returned no answer")


def _calls_loop(replies, ran, fails=False):
    class Model:
        def __init__(self):
            self.replies = list(replies)

        def chat(self, messages, tools=None):
            return self.replies.pop(0)

    def read(path):
        ran.append(path)
        return f"Error: no {path}" if fails else f"text of {path}"

    return AgentLoop(Model(), {"read": {
        "schema": {"type": "function", "function": {"name": "read"}},
        "function": read}})


def _reads(*paths):
    return reply("tool_calls", tool_calls=[
        make_tool_call(str(i), "read", {"path": p})
        for i, p in enumerate(paths)])


def test_a_burst_of_blind_calls_is_cut_and_duplicates_run_once():
    """112 calls in one reply, most of them the same failing read: the turn
    never came back (Qwen3.5-4B on a coding task, live)."""
    from ovat.agent.loop import MAX_CALLS_PER_REPLY
    ran = []
    paths = ["a", "a", "a"] + [f"f{i}" for i in range(20)]
    loop = _calls_loop([_reads(*paths), reply("stop", content="done")], ran)
    assert loop.run("go") == "done"
    assert ran == ["a"] + [f"f{i}" for i in range(MAX_CALLS_PER_REPLY - 3)]
    results = [m for m in loop.session.messages if m["role"] == "tool"]
    # every call still has its answer: the API refuses a history without one
    assert len(results) == len(paths)
    assert "same call as one above" in results[1]["content"]
    assert "Read the results above" in results[-1]["content"]


def test_the_same_failure_three_times_tells_the_model_to_change_course():
    ran = []
    loop = _calls_loop([_reads("x"), _reads("x"), _reads("x"),
                        reply("stop", content="gave up")], ran, fails=True)
    assert loop.run("go") == "gave up"
    results = [m["content"] for m in loop.session.messages
               if m["role"] == "tool"]
    assert "Do something different" not in results[1]
    assert "3 times" in results[2] and "Do something different" in results[2]
