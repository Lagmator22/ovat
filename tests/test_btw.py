"""/btw: a side question that leaves no trace in the conversation."""
import threading
import time

import pytest

from ovat.agentic import aside
from ovat.agentic import session as s
from ovat.config.workflow import WorkflowConfig


def test_the_side_call_carries_the_talk_as_text_and_the_thread_in_order():
    said = [("you", "limit?"), ("tool", "search(limit)"), ("agent", "140")]
    sent = aside.messages(said, [("why?", "policy")], "since when?")
    assert [m["role"] for m in sent] == ["system", "user", "assistant",
                                         "user"]
    assert "you: limit?\n\ntool: search(limit)\n\nagent: 140" in sent[1][
        "content"] and sent[1]["content"].endswith("why?")
    assert sent[-1]["content"] == "since when?"
    long = aside.transcript([("you", "old"), ("agent", "x" * 90_000 + "END")])
    assert long.endswith("END") and "you: old" not in long
    assert len(long) < aside.MAX_CHARS + 100


class _LLM:
    def __init__(self, wait=None):
        self.wait, self.closed = wait, threading.Event()

    def chat(self, messages, tools=None, on_token=None):
        assert tools is None
        if self.wait:
            assert self.closed.wait(10), "nobody closed it"
            raise ConnectionError("client closed")
        on_token("a")
        return {"content": "<think>hm</think>aside",
                "usage": {"prompt_tokens": 7, "completion_tokens": 2}}

    def close(self):
        self.closed.set()


def _session(monkeypatch, llm, **model):
    import ovat.agent.factory as factory
    monkeypatch.setattr(factory, "build_llm", lambda config: llm)
    session = s.AgentSession("w.yml", lambda e: None)
    session.config = WorkflowConfig(model={"name": "m", **model})
    return session


def test_ask_aside_answers_without_the_reasoning_and_counts_its_tokens(
        monkeypatch):
    llm, heard = _LLM(), []
    session = _session(monkeypatch, llm)
    assert session.ask_aside([], heard.append, threading.Event()) == "aside"
    assert heard == ["a"] and llm.closed.is_set() and not session.busy
    assert session.totals == {"turns": 0, "prompt_tokens": 7,
                              "completion_tokens": 2}


def test_closing_the_panel_ends_the_call_before_a_first_token(monkeypatch):
    session, stop = _session(monkeypatch, _LLM(wait=True)), threading.Event()
    threading.Timer(0.2, stop.set).start()
    started = time.monotonic()
    assert session.ask_aside([], lambda p: None, stop) == ""
    assert time.monotonic() - started < 3


def test_a_local_pipeline_says_why_it_cannot():
    session = s.AgentSession("w.yml", lambda e: None)
    session.config = WorkflowConfig(model={"name": "m", "provider": "genai"})
    with pytest.raises(RuntimeError, match="OVMS"):
        session.ask_aside([], lambda p: None, threading.Event())


# ---- in the app ----------------------------------------------------------------

pytest.importorskip("textual")

from tests.test_vibe_agent_tui import (run, running, say,  # noqa: E402
                                       screen_text, type_text, until)


def test_btw_answers_while_the_agent_works_and_leaves_no_trace():
    from ovat.tui.btw_screen import BtwScreen

    async def go():
        async with running(hold_turn=True) as (app, pilot, fake, handle):
            await say(pilot, "a long job")
            await until(pilot, lambda: fake.busy)
            await say(pilot, "/btw how long is it")
            await until(pilot, lambda: isinstance(app.screen, BtwScreen)
                        and "On the side." in screen_text(app))
            assert fake.busy and "a long job" in fake.asides[0][1]["content"]
            await type_text(pilot, "and why")            # a follow-up
            await pilot.press("enter")
            await until(pilot, lambda: len(fake.asides) == 2)
            assert [m["content"] for m in fake.asides[1][-2:]] == [
                "On the side.", "and why"]
            await until(pilot, lambda: len(app._btw_thread[1]) == 2)
            await pilot.press("escape")
            await until(pilot, lambda: not isinstance(app.screen, BtwScreen))
            assert fake.busy                    # Esc closed the panel only
            fake.turn_gate.set()
            await until(pilot, lambda: not app._is_busy())
            assert fake.asked == ["a long job"]
            assert not any("side" in getattr(e, "text", "")
                           for e in handle.history)
            # /btw again shows the thread; /new starts another
            await say(pilot, "/btw")
            await until(pilot, lambda: "and why" in screen_text(app))
            await pilot.press("escape")
            await say(pilot, "/new")
            await until(pilot, lambda: "New conversation" in screen_text(app))
            await say(pilot, "/btw")
            await until(pilot, lambda: isinstance(app.screen, BtwScreen))
            assert "and why" not in screen_text(app)
    run(go())


def test_esc_in_the_panel_ends_an_answer_still_being_written():
    async def go():
        async with running() as (app, pilot, fake, handle):
            fake.aside_pause = 20.0
            await say(pilot, "/btw slow one")
            await until(pilot, lambda: fake.asides)
            stop = app.screen._stop
            await pilot.press("escape")
            await until(pilot, lambda: stop.is_set()
                        and len(app.screen_stack) == 1)
            assert app._btw_thread[1] == [] and app.is_running
    run(go())
