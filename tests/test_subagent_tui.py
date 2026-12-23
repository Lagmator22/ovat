# tests/test_subagent_tui.py
"""The subagent flow as a person sees it: the real OVAT app and server,
driven headless, with a session that plays the events a delegate call makes
(started, child events, done) and a held turn so the screen can be read
while the child is still running.

The audit of 1.4.0 found that every earlier test of this flow used fakes that
never sent the events, which hid what the screen did.
"""
import asyncio
import threading
import time

import pytest

pytest.importorskip("textual")

from ovat.agent.events import (SUBAGENT_DONE, SUBAGENT_EVENT,  # noqa: E402
                               SUBAGENT_STARTED, TOOL_ENDED, TOOL_STARTED,
                               Event)
from ovat.agentic import session as s  # noqa: E402
from tests.test_ovat_app_server import FakeSession  # noqa: E402
from tests.test_vibe_agent_tui import (SIZE, AppFake, run,  # noqa: E402
                                       running, screen_text, say)
from tests.test_vibe_agent_tui import until as _until  # noqa: E402


async def until(pilot, check, timeout=8.0, app=None):
    """Like the shared helper, but a timeout shows the screen."""
    try:
        await _until(pilot, check, timeout)
    except AssertionError:
        shown = screen_text(app) if app is not None else ""
        raise AssertionError("condition not met in time; the screen "
                             f"showed:\n{shown}") from None


class Delegating(AppFake):
    """A turn that delegates to `researcher` and then waits at `gate` before
    the child finishes, so a test can look at the screen mid-run."""

    child_status = "ok"
    child_answer = "[Answer from subagent researcher]\nThe policy is 20 days."

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.gate = threading.Event()
        self.mid_run = threading.Event()

    def _turn(self, text):
        self.stop.clear()
        self.turn_count += 1
        self.sink(s.TurnStarted(text))
        call = "d1"
        self.sink(s.AgentActivity(Event(TOOL_STARTED, {
            "call_id": call, "name": "delegate", "kind": "subagent",
            "arguments": {"agent": "researcher", "task": "look"}})))
        self.sink(s.AgentActivity(Event(SUBAGENT_STARTED, {
            "call_id": call, "agent": "researcher", "kind": "workflow",
            "task": "look", "model": "m", "endpoint_host": "local"})))
        self.sink(s.AgentActivity(Event(SUBAGENT_EVENT, {
            "call_id": call, "agent": "researcher",
            "event": {"type": "tool_started", "name": "search_docs",
                      "call_id": "k1", "arguments": {"query": "leave"}}})))
        self.mid_run.set()
        self.gate.wait(8)
        failed = self.child_status != "ok"
        self.sink(s.AgentActivity(Event(SUBAGENT_DONE, {
            "call_id": call, "agent": "researcher",
            "answer": self.child_answer, "status": self.child_status,
            "duration_s": 1.0, "totals": {}})))
        ended = {"call_id": call, "name": "delegate",
                 "status": "error" if failed else "ok",
                 "duration_s": 1.0, "result_chars": 9}
        if failed:
            ended["display"] = {"kind": "subagent", "failed": True,
                                "error": self.child_answer}
        self.sink(s.AgentActivity(Event(TOOL_ENDED, ended)))
        self.busy = False
        self.sink(s.TurnDone("done", 1.0, {}, [], False, False))


def test_a_failed_subagent_call_is_visible_without_opening_the_group():
    async def go():
        async with running(session_factory=Delegating) as (
                app, pilot, fake, handle):
            fake.child_status = "failed"
            fake.child_answer = "Error: subagent researcher failed: no model"
            await say(pilot, "ask the researcher")
            await until(pilot, lambda: fake.mid_run.is_set(), app=app)
            fake.gate.set()
            await until(pilot, lambda: "failed)" in screen_text(app), app=app)
            text = screen_text(app)
            assert "Ran subagents (1 failed)" in text, text
    run(go())


def test_the_failed_card_inside_the_group_says_failed_not_delegated():
    async def go():
        async with running(session_factory=Delegating) as (
                app, pilot, fake, handle):
            fake.child_status = "failed"
            fake.child_answer = "Error: subagent researcher failed: no model"
            await say(pilot, "ask the researcher")
            await until(pilot, lambda: fake.mid_run.is_set(), app=app)
            fake.gate.set()
            await until(pilot, lambda: "failed)" in screen_text(app), app=app)
            from ovat.tui.vibe.cli.textual_ui.widgets.tools import ToolGroup
            app.query(ToolGroup).first().set_collapsed(False)
            await pilot.pause(0.3)
            await until(pilot, lambda: "no model" in screen_text(app), app=app)
            text = screen_text(app)
            assert "Delegated to" not in text, text
    run(go())




def test_a_failed_calls_reason_cannot_smuggle_terminal_escapes_into_the_header():
    """The reason can be a remote agent's error text. Textual writes escape
    bytes through, so the card header must not carry them."""
    from ovat.agent.events import Event, TOOL_ENDED, TOOL_STARTED
    from ovat.tui.server.bridge import Bridge
    b = Bridge("s")
    b.convert(Event(TOOL_STARTED, {
        "call_id": "d1", "name": "delegate", "kind": "subagent",
        "arguments": {"agent": "researcher", "task": "look"}}), {})
    update = b.convert(Event(TOOL_ENDED, {
        "call_id": "d1", "name": "delegate", "status": "error",
        "duration_s": 1.0, "result_chars": 9,
        "display": {"kind": "subagent", "failed": True,
                    "error": "Error: bad \x1b[31mred\x1b[0m \x1b]0;pwn\x07"
                             "title\x07 \x9b1m end"}}), {})
    shown = update.entry.detail.display.settled_message
    assert "\x1b" not in shown and "\x07" not in shown
    assert not any(0x80 <= ord(c) <= 0x9f for c in shown)
    assert "bad red" in shown and "title" in shown
