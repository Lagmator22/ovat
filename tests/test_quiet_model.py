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


def test_langchain_asks_once_more_after_a_tool_and_keeps_the_history_clean():
    pytest.importorskip("langgraph")
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from ovat.agent.langchain_agent import LangChainAgent
    asked = []

    class Graph:
        def invoke(self, state, config=None):
            messages = [HumanMessage(m[1]) if isinstance(m, tuple) else m
                        for m in state["messages"]]
            asked.append(messages[-1].content)
            added = ([AIMessage(content="140 euros.")] if len(asked) > 1 else
                     [AIMessage(content="", tool_calls=[
                         {"name": "search", "args": {}, "id": "1"}]),
                      ToolMessage("limit 140", tool_call_id="1"),
                      AIMessage(content="")])
            return {"messages": [*messages, *added]}

    agent = LangChainAgent(Graph(), {}, 5, None)
    assert agent.run("hotel limit?") == "140 euros."
    assert len(asked) == 2 and not agent.last_failed
    assert [type(m).__name__ for m in agent._messages] == [
        "HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    assert agent.last_trace["totals"]["tool_calls"] == 1


def test_llamaindex_asks_once_more_only_when_tools_ran():
    pytest.importorskip("llama_index.core")
    from ovat.agent.llamaindex_agent import LlamaIndexAgent
    asked = []

    class Agent:
        async def run(self, message, chat_history=None, **kwargs):
            asked.append(message)
            holder[0]._tools_ran += 1
            return "" if len(asked) == 1 else "140 euros."

    holder = [LlamaIndexAgent(Agent(), {}, 5, None)]
    assert holder[0].run("hotel limit?") == "140 euros."
    assert len(asked) == 2
    assert holder[0]._history[0].content == "hotel limit?"
