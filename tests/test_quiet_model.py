"""A model that ends its turn with nothing: every engine says so.

Seen live with Gemma 4 E4B: the LangChain engine showed a blank answer, and
LlamaIndex the word "None"."""
import pytest

from ovat.text import NO_ANSWER


@pytest.mark.parametrize("content", ["", "<think>hm</think>\n"])
def test_langchain_says_the_model_was_quiet_and_forgets_the_exchange(content):
    pytest.importorskip("langgraph")
    from langchain_core.messages import AIMessage
    from ovat.agent.langchain_agent import LangChainAgent

    class Graph:
        def invoke(self, state, config=None):
            return {"messages": [*state["messages"],
                                 AIMessage(content=content)]}

    agent = LangChainAgent(Graph(), {}, 5, None)
    assert agent.run("q") == NO_ANSWER
    assert agent.last_failed and agent.last_trace["totals"]["failed"]
    assert agent._messages == []


def test_llamaindex_says_it_too_and_never_prints_none():
    pytest.importorskip("llama_index.core")
    from llama_index.core.base.llms.types import ChatMessage, MessageRole
    from ovat.agent.llamaindex_agent import LlamaIndexAgent

    class Response:
        response = ChatMessage(role=MessageRole.ASSISTANT, content=None)

    class Agent:
        async def run(self, message, chat_history=None, **kwargs):
            return Response()

    agent = LlamaIndexAgent(Agent(), {}, 5, None)
    assert agent.run("q") == NO_ANSWER
    assert agent.last_failed and agent._history == []


def test_the_agents_sdk_engine_says_it_too(monkeypatch):
    agents = pytest.importorskip("agents")
    from ovat.agent.openai_agents_agent import OpenAIAgentsAgent

    class Result:
        final_output, raw_responses, new_items = "", [], []

        def to_input_list(self):
            return [{"role": "user", "content": "q"}]

    async def fake_run(agent, items, max_turns=None):
        return Result()

    monkeypatch.setattr(agents.Runner, "run", fake_run)
    agent = OpenAIAgentsAgent(object(), {}, 3, None)
    assert agent.run("q") == NO_ANSWER
    assert agent.last_failed and agent._input_items == []


class _LLM:
    """The extra call: what it was sent, and what it says."""

    def __init__(self, text):
        self.text, self.sent, self.closed = text, [], False

    def chat(self, messages, tools=None, on_token=None):
        assert tools is None                    # nothing it could run again
        self.sent.append(messages)
        return {"finish_reason": "stop", "content": self.text,
                "tool_calls": None,
                "usage": {"prompt_tokens": 9, "completion_tokens": 3}}

    def close(self):
        self.closed = True


def _finisher(text="140 euros."):
    from ovat.agent.quiet import QuietFinish
    llm, ran = _LLM(text), []
    quiet = QuietFinish(lambda: llm, "be brief")
    tools = quiet.watch({"shell": {"kind": "builtin", "function":
                                   lambda command: ran.append(command)
                                   or "limit 140"}})
    return quiet, tools["shell"]["function"], llm, ran


def _check(answer, llm, ran):
    """Answered from the results; the tool ran ONCE. Asking the question
    again would have run the command a second time."""
    assert answer == "140 euros."
    assert ran == ["charge the card"]
    assert "limit 140" in llm.sent[0][-1]["content"] and llm.closed


def test_langchain_answers_from_its_tool_results_without_running_them_again():
    pytest.importorskip("langgraph")
    from langchain_core.messages import AIMessage
    from ovat.agent.langchain_agent import LangChainAgent
    quiet, tool, llm, ran = _finisher()

    class Graph:
        def invoke(self, state, config=None):
            tool(command="charge the card")
            return {"messages": [*state["messages"], AIMessage(content="")]}

    agent = LangChainAgent(Graph(), {}, 5, None)
    agent.quiet = quiet
    _check(agent.run("hotel limit?"), llm, ran)
    assert not agent.last_failed
    assert agent._messages[-1] == ("assistant", "140 euros.")
    assert agent.last_trace["totals"]["completion_tokens"] == 3


def test_llamaindex_answers_from_its_tool_results_too():
    pytest.importorskip("llama_index.core")
    from ovat.agent.llamaindex_agent import LlamaIndexAgent
    quiet, tool, llm, ran = _finisher()

    class Agent:
        async def run(self, message, chat_history=None, **kwargs):
            tool(command="charge the card")
            return ""

    agent = LlamaIndexAgent(Agent(), {}, 5, None)
    agent.quiet = quiet
    _check(agent.run("hotel limit?"), llm, ran)
    assert [m.content for m in agent._history] == ["hotel limit?",
                                                   "140 euros."]


def test_the_agents_sdk_engine_answers_from_its_tool_results_too(monkeypatch):
    agents = pytest.importorskip("agents")
    from ovat.agent.openai_agents_agent import OpenAIAgentsAgent
    quiet, tool, llm, ran = _finisher()

    class Result:
        final_output, raw_responses, new_items = "", [], []

        def to_input_list(self):
            return [{"role": "user", "content": "q"}]

    async def fake_run(agent, items, max_turns=None):
        tool(command="charge the card")
        return Result()

    monkeypatch.setattr(agents.Runner, "run", fake_run)
    agent = OpenAIAgentsAgent(object(), {}, 3, None)
    agent.quiet = quiet
    _check(agent.run("q"), llm, ran)
    assert agent._input_items[-1] == {"role": "assistant",
                                      "content": "140 euros."}


def test_nothing_is_asked_again_without_tool_results_or_after_a_stop():
    import threading
    from ovat.agent.quiet import QuietFinish
    llm, stop = _LLM("x"), threading.Event()
    quiet = QuietFinish(lambda: llm, None, stop)
    assert quiet.answer("q") is None                 # no tool ran
    quiet.watch({"t": {"function": lambda: "r"}})["t"]["function"]()
    stop.set()
    assert quiet.answer("q") is None and llm.sent == []
    stop.clear()
    assert quiet.answer("q") == "x"
    quiet.start()                                    # the next question
    assert quiet.answer("q") is None
