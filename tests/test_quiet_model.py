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
