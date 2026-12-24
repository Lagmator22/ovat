"""A long task: room before the context is full, going on after a cut reply."""
import json
from types import SimpleNamespace

import pytest

from ovat.agent import room
from ovat.agent.compaction import ENVELOPE_START
from ovat.agent.loop import AgentLoop, mended
from tests.conftest import FakeLLMProvider, make_tool_call, reply


def _call(n, name="read_file", args='{"file_path": "a.py"}'):
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": f"c{n}", "type": "function",
        "function": {"name": name, "arguments": args}}]}


def _result(n, text):
    return {"role": "tool", "tool_call_id": f"c{n}", "content": text}


def _valid(messages):
    """As a server checks it: every call has its result right after it."""
    waiting = []
    for m in messages:
        if m["role"] == "tool":
            assert waiting and waiting.pop(0) == m["tool_call_id"]
            continue
        assert not waiting, "a call without its result"
        waiting = [c["id"] for c in m.get("tool_calls") or []]
    assert not waiting


def test_old_tool_output_goes_first_and_the_newest_stays():
    messages = [{"role": "user", "content": "q"}]
    for n in range(10):
        messages += [_call(n), _result(n, f"{n} " + "x" * 5000)]
    shorter = room.without_old_results(messages, keep=3)
    _valid(shorter)
    assert [len(m["content"]) > 5000 for m in shorter if m["role"] == "tool"] == (
        [False] * 7 + [True] * 3)
    assert "Use the tool again" in shorter[2]["content"]
    assert len(messages[2]["content"]) > 5000       # the original is untouched


def test_a_summary_keeps_the_request_and_the_newest_steps():
    question = {"role": "user", "content": "Rename foo to bar everywhere."}
    messages = [{"role": "system", "content": "sys"},
                {"role": "user", "content": "earlier"},
                {"role": "assistant", "content": "done"}, question]
    for n in range(8):
        messages += [_call(n), _result(n, "y" * 2000)]
    asked = []

    def ask(request):
        asked.append(request)
        return reply("stop", "<summary>Changed a.py. Next: b.py.</summary>")
    made = room.summarized(messages, question, 4000, ask)
    _valid(made)
    assert made[0] == messages[0] and made[3] is question
    assert made[1]["content"].startswith(ENVELOPE_START)
    assert "Next: b.py." in made[1]["content"] and "earlier" in made[1]["content"]
    assert made[4:] == messages[-len(made[4:]):] and len(made) > 5
    assert room.tokens(made) < room.tokens(messages) / 2
    assert "very next step" in asked[0][-1]["content"]
    # nothing but the question: there is nothing to summarize
    assert room.summarized(messages[:1] + [question], question, 4000, ask) == (
        messages[:1] + [question])


class Small(FakeLLMProvider):
    """A server with a small window that counts what it gets."""

    def __init__(self, replies, window):
        super().__init__(replies)
        self.window, self.biggest, self.summaries = window, 0, 0

    def chat(self, messages, tools=None, on_token=None):
        _valid(messages)
        size = room.tokens(messages)
        self.biggest = max(self.biggest, size)
        if size > self.window:
            raise RuntimeError("Input length exceeds the maximum allowed length")
        if "CONTEXT CHECKPOINT" in str(messages[-1]["content"]):
            self.summaries += 1
            return reply("stop", "<summary>Read many files.</summary>")
        return {**super().chat(messages, tools),
                "usage": {"prompt_tokens": size, "completion_tokens": 5}}


def test_wrong_argument_names_are_said_in_plain_words():
    """"TypeError: <lambda>() got an unexpected keyword argument" made a model
    give up on a right edit and report it as done."""
    done = []
    tool = {"function": lambda a, b=1: done.append((a, b)) or "ok",
            "schema": {"type": "function", "function": {
                "name": "t", "parameters": {
                    "type": "object", "required": ["a"],
                    "properties": {"a": {"type": "string"},
                                   "b": {"type": "integer"}}}}}}
    agent = AgentLoop(FakeLLMProvider([]), tools={"t": tool})
    said = agent._execute("t", {"line": 3})
    assert said.startswith("Error: nothing was done")
    assert "missing: a" in said and "not known: line" in said
    assert "It takes: a, b" in said and done == []
    assert agent._execute("t", {"a": "x"}) == "ok" and done == [("x", 1)]
    # An MCP server decides about names its schema does not have.
    served = {**tool, "kind": "mcp_stdio", "function": lambda **k: str(sorted(k))}
    assert AgentLoop(FakeLLMProvider([]), tools={"t": served})._execute(
        "t", {"a": 1, "more": 2}) == "['a', 'more']"


_BODY = "\n            self._update(lambda table: table.clear())"


@pytest.mark.parametrize("broken", [
    # both from a real run: cut at the first ":" of the code
    {"file_path": "t.py", 'new_string="        if empty and new': _BODY + '"',
     'old_string="        if empty': _BODY + '"'},
    {"file_path": "t.py", 'new_string="        if empty and new':
     _BODY + '"<|"|>,old_string="        if empty:' + _BODY + '"<|"|>'},
])
def test_a_call_written_with_equals_signs_is_put_together_again(broken):
    from ovat.tools.edit import SCHEMA
    done = []
    tools = {"edit": {"schema": SCHEMA, "function": lambda **a: done.append(a) or "ok"}}
    llm = FakeLLMProvider([
        reply("tool_calls", tool_calls=[make_tool_call("c1", "edit", broken)]),
        reply("stop", "Done.")])
    agent = AgentLoop(llm, tools=tools)
    assert agent.run("fix") == "Done."
    meant = {"file_path": "t.py", "old_string": "        if empty:" + _BODY,
             "new_string": "        if empty and new:" + _BODY}
    assert done == [meant]
    kept = agent.session.messages[1]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(kept) == meant


@pytest.mark.parametrize("args", [
    {"file_path": "t.py", 'new_string="a': 'b"', "old_string": "x", "more": "y"},
    {"file_path": "t.py", 'new_string="a': "never closed"},
    {'new_string="say \\"hi': 'x"'},                  # escaped: which text?
    {'new_string="a': 'b"', "new_string": "c"},         # said twice
    {"file_path": "t.py", "line": 3},
])
def test_a_call_that_is_not_clear_is_not_guessed(args):
    from ovat.tools.edit import SCHEMA
    assert mended(args, {"schema": SCHEMA}) is None


def test_a_model_that_goes_quiet_twice_is_asked_twice():
    call = [make_tool_call("c1", "write", {"x": 1})]
    llm = FakeLLMProvider([
        reply("tool_calls", tool_calls=call), reply("stop", ""),
        reply("tool_calls", tool_calls=call), reply("stop", ""),
        reply("stop", "Done.")])
    assert AgentLoop(llm, tools=_writer([])).run("go") == "Done."


def _worker(steps, window, room_at):
    replies = [reply("tool_calls", None, [make_tool_call(f"c{n}", "look", {"n": n})])
               for n in range(steps)] + [reply("stop", "all done")]
    agent = AgentLoop(
        Small(replies, window),
        {"look": {"schema": {"type": "function", "function": {"name": "look"}},
                  "function": lambda n: "code " * 600}},
        system_prompt="sys", max_iterations=steps + 5)
    agent.room_at = room_at
    return agent


def test_a_task_much_longer_than_the_window_is_finished():
    agent = _worker(60, window=9000, room_at=int(9000 * room.FULL))
    told = []
    agent.on_room = lambda before, after: told.append((before, after))
    assert agent.run("Look at sixty files.") == "all done"
    assert agent.llm.biggest <= 9000
    assert any(m["content"] == "Look at sixty files." for m in agent.session.messages)
    _valid(agent.session.messages)
    assert all(after < before for before, after in told)


def test_without_it_the_same_task_is_lost():
    agent = _worker(60, window=9000, room_at=0)
    with pytest.raises(RuntimeError, match="maximum allowed length"):
        agent.run("Look at sixty files.")


def test_a_window_smaller_than_thought_costs_one_more_try():
    agent = _worker(30, window=9000, room_at=500_000)
    assert agent.run("Look at thirty files.") == "all done"
    assert agent.llm.summaries >= 1
    # any other error is not a reason to shorten the memory
    agent = _worker(1, window=9000, room_at=500_000)
    agent.llm.chat = lambda *a, **k: (_ for _ in ()).throw(OSError("down"))
    with pytest.raises(OSError):
        agent.run("hello")


def test_a_summary_that_fails_does_not_lose_the_task():
    agent = _worker(40, window=9000, room_at=int(9000 * room.FULL))
    real = agent.llm.chat

    def chat(messages, tools=None, on_token=None):
        if "CONTEXT CHECKPOINT" in str(messages[-1]["content"]):
            return reply("stop", "")
        return real(messages, tools)
    agent.llm.chat = chat
    assert agent.run("Look at forty files.") == "all done"


def test_how_much_of_the_window_is_used():
    from ovat.config.workflow import WorkflowConfig
    config = WorkflowConfig(model={"name": "nobody-has-this"})
    assert room.context_window(config) == (0, False)
    assert room.limit(0, False) == 48_000
    assert room.limit(262_144, False) == 60_000         # kind to a small machine
    big = WorkflowConfig(model={"name": "x", "context_window": 1_000_000})
    assert room.limit(*room.context_window(big)) == 750_000     # said: used
    npu = WorkflowConfig(model={"name": "x", "device": "NPU"})
    assert room.limit(*room.context_window(npu)) == 3072
    assert room.too_long(ValueError("This model's maximum context length is 8192"))
    assert not room.too_long(ValueError("connection refused"))


# ---- a reply cut at model.max_tokens --------------------------------------

def _writer(done):
    return {"write": {"function": lambda **a: done.append(a) or "ok",
                      "schema": {"type": "function", "function": {
                          "name": "write", "parameters": {}}}}}


def test_a_cut_off_thought_goes_on_to_the_tool_it_was_about_to_use():
    """Seen live three times out of three: "I will change the check to be",
    cut at max_tokens, was handed over as the answer and nothing was fixed."""
    done = []
    llm = FakeLLMProvider([
        reply("length", "I will change the check to be "),
        reply("tool_calls", tool_calls=[make_tool_call("c1", "write", {"x": 1})]),
        reply("stop", "Fixed.")])
    agent = AgentLoop(llm, tools=_writer(done))
    assert agent.run("fix it") == "Fixed."
    assert done == [{"x": 1}]
    assert agent.last_trace["totals"]["truncated"] is False
    # The memory has one message for it, and not the line that said to go on.
    assert [m["role"] for m in agent.session.messages] == [
        "user", "assistant", "tool", "assistant"]
    assert agent.session.messages[1]["content"].startswith("I will change")


def test_a_long_answer_is_joined():
    llm = FakeLLMProvider([reply("length", "one two "), reply("length", "three "),
                           reply("stop", "four")])
    agent = AgentLoop(llm, tools={})
    assert agent.run("count") == "one two three four"
    assert agent.session.messages[-1]["content"] == "one two three four"
    assert len(agent.session.messages) == 2


def test_a_model_that_never_stops_is_stopped():
    llm = FakeLLMProvider([reply("length", "la ") for _ in range(20)])
    agent = AgentLoop(llm, tools={}, max_iterations=30)
    assert agent.run("sing") == "la la la la "
    assert agent.last_trace["totals"]["truncated"] is True


@pytest.mark.parametrize("cut", [
    reply("length", "<tool_call>\n<function=write>\n<parameter="),
    reply("length", tool_calls=[SimpleNamespace(
        id="c0", type="function", function=SimpleNamespace(
            name="write", arguments='{"x": "half a fi'))]),
])
def test_a_tool_call_that_was_too_long_is_made_smaller(cut):
    done = []
    llm = FakeLLMProvider([
        cut, reply("tool_calls", tool_calls=[make_tool_call("c1", "write", {"x": 2})]),
        reply("stop", "Done.")])
    assert AgentLoop(llm, tools=_writer(done)).run("write a long file") == "Done."
    assert done == [{"x": 2}]
    assert "smaller parts" in str(llm.calls[1])


def test_a_reply_cut_before_anything_came_gets_one_more_try():
    done = []
    llm = FakeLLMProvider([
        reply("length", ""),
        reply("tool_calls", tool_calls=[make_tool_call("c1", "write", {"x": 3})]),
        reply("stop", "Done.")])
    assert AgentLoop(llm, tools=_writer(done)).run("fix it") == "Done."
    assert done == [{"x": 3}]
    # Twice in a row is a model that does not get out of it.
    llm = FakeLLMProvider([reply("length", "") for _ in range(9)])
    agent = AgentLoop(llm, tools=_writer(done), max_iterations=9)
    assert "max_tokens" in agent.run("fix it") and len(llm.calls) == 2
