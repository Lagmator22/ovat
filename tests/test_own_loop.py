"""An async engine that is closed leaves nothing behind to complain later."""
import asyncio

from ovat.agent.own_loop import close_loop


def test_clients_are_closed_inside_their_loop_and_tasks_ended():
    loop, seen = asyncio.new_event_loop(), []

    class Client:
        async def close(self):
            seen.append(asyncio.get_running_loop() is loop)

    class Broken:
        async def close(self):
            raise OSError("gone")

    async def start():
        asyncio.get_running_loop().create_task(asyncio.sleep(60), name="left")
    loop.run_until_complete(start())
    close_loop(loop, Broken(), None, Client())
    assert seen == [True] and loop.is_closed()
    close_loop(loop, Client())                    # twice is fine
    close_loop(None)
    assert seen == [True]


def test_the_agents_sdk_engine_closes_its_connection(monkeypatch):
    import pytest
    agents = pytest.importorskip("agents")
    from ovat.agent.factory import build_agent, close_agent
    from ovat.config.workflow import WorkflowConfig

    class Result:
        final_output, raw_responses, new_items = "hi", [], []

        def to_input_list(self):
            return []

    async def fake_run(agent, items, max_turns=None):
        return Result()
    monkeypatch.setattr(agents.Runner, "run", fake_run)
    agent = build_agent(WorkflowConfig(model={"name": "m"},
                                       agent={"type": "openai-agents"}))
    assert agent.run("q") == "hi"
    client = agent._agent.model._client
    assert not client.is_closed()
    close_agent(agent)
    assert client.is_closed()
