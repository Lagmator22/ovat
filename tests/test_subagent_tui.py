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
from tests.test_vibe_agent_tui import (AppFake, run,  # noqa: E402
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
    streamed: tuple = ()          # (event type, text) the child writes mid-run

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
        for kind, text in self.streamed:
            self.sink(s.AgentActivity(Event(SUBAGENT_EVENT, {
                "call_id": call, "agent": "researcher",
                "event": {"type": kind, "text": text}})))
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
        else:
            ended["display"] = {"kind": "subagent",
                                "preview": "The policy is 20 days."}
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


def _list_text(app):
    from ovat.tui.vibe.cli.textual_ui.widgets.chat_input.subagent_list import (
        SubagentList)
    lst = app.query_one(SubagentList)
    return lst, "\n".join(
        str(lst.get_option_at_index(i).prompt) for i in range(lst.option_count))


def test_a_failed_child_stays_in_the_list_and_finished_ones_say_done():
    async def go():
        async with running(session_factory=Delegating) as (
                app, pilot, fake, handle):
            fake.child_status = "failed"
            fake.child_answer = "Error: subagent researcher failed: no model"
            await say(pilot, "ask the researcher")
            await until(pilot, lambda: fake.mid_run.is_set(), app=app)
            lst, rows = _list_text(app)
            assert "[running]" in rows, rows
            fake.gate.set()
            await until(pilot, lambda: "failed)" in screen_text(app), app=app)
            await pilot.pause(0.3)
            lst, rows = _list_text(app)
            assert "[failed]" in rows, rows
            assert "[ready]" not in rows
    run(go())


def test_a_finished_child_says_done_and_does_not_promise_a_new_task():
    async def go():
        async with running(session_factory=Delegating) as (
                app, pilot, fake, handle):
            await say(pilot, "ask the researcher")
            await until(pilot, lambda: fake.mid_run.is_set(), app=app)
            fake.gate.set()
            await until(pilot, lambda: "done" in screen_text(app), app=app)
            await pilot.pause(0.3)
            lst, rows = _list_text(app)
            assert "[done]" in rows and "[ready]" not in rows, rows
    run(go())


def test_ctrl_c_in_a_running_childs_view_stops_it_and_does_not_quit():
    async def go():
        stopped = []
        async with running(session_factory=Delegating) as (
                app, pilot, fake, handle):
            fake.cancel_subagent = lambda call_id: stopped.append(call_id) or True
            await say(pilot, "ask the researcher")
            await until(pilot, lambda: fake.mid_run.is_set(), app=app)
            await pilot.pause(0.3)
            app._viewed_subagent_id = "child-d1"
            await pilot.press("ctrl+c")
            await pilot.pause(0.2)
            assert stopped == ["d1"]
            assert app.is_running
            fake.gate.set()
    run(go())


def test_ctrl_c_in_a_finished_childs_view_goes_back_to_main_not_quit():
    async def go():
        async with running(session_factory=Delegating) as (
                app, pilot, fake, handle):
            fake.cancel_subagent = lambda call_id: False   # nothing running
            await say(pilot, "ask the researcher")
            await until(pilot, lambda: fake.mid_run.is_set(), app=app)
            fake.gate.set()
            await until(pilot, lambda: "done" in screen_text(app), app=app)
            app._viewed_subagent_id = "child-d1"
            await pilot.press("ctrl+c")
            await pilot.pause(0.3)
            assert app._viewed_subagent_id is None
            assert app.is_running
    run(go())


def test_escapes_in_a_calls_arguments_never_reach_the_card_text():
    """The agent name and task of a delegate call come from the model."""
    from ovat.agent.events import Event, TOOL_STARTED
    from ovat.tui.server.bridge import Bridge
    b = Bridge("s")
    added = b.convert(Event(TOOL_STARTED, {
        "call_id": "d1", "name": "delegate", "kind": "subagent",
        "arguments": {"agent": "res\x1b[31mearcher", "task": "look\x1b]0;x\x07 now"}}), {})
    display = added.entry.detail.display
    for text in (display.summary, display.message, display.settled_message,
                 display.status_text):
        assert "\x1b" not in text and "\x07" not in text
    other = b.convert(Event(TOOL_STARTED, {
        "call_id": "s1", "name": "search_docs",
        "arguments": {"query": "q\x1b[2Jz"}}), {})
    assert "\x1b" not in other.entry.detail.display.summary


def test_answering_an_approval_the_broker_already_closed_does_not_crash(
        monkeypatch):
    """The panel closes itself after the broker's timeout, but a key press can
    land in the gap before the client hears about it. That late answer must
    not take the app down."""
    from ovat.tui.vibe.app_server.models import (
        ApprovalCallbackOutput, ApprovalDecision)
    from ovat.tui.vibe.cli.textual_ui.widgets import approval_app
    monkeypatch.setattr(approval_app, "_INPUT_GRACE_PERIOD_S", 0.0)

    async def go():
        async with running(approval={"task": "t"}) as (
                app, pilot, fake, handle):
            # Kept as it arrives: a slow runner can miss the panel, which
            # is only there until the broker gives up.
            shown, show = [], app._show_callback

            async def keep(callback):
                shown.append(callback)
                await show(callback)
            app._show_callback = keep
            fake.broker.timeout = 0.4
            await say(pilot, "q")
            await until(pilot, lambda: fake.approved is not None,
                        timeout=5, app=app)            # the timeout refused it
            assert fake.approved is False
            late = ApprovalCallbackOutput(
                decision=ApprovalDecision(type="approve"))
            await until(pilot, lambda: shown, app=app)
            app._active_callback = shown[0]            # the stale panel
            await app._respond_to_active_callback(late)
            assert app.is_running
    run(go())


@pytest.mark.parametrize("timeout", [0.4, 0.01])
def test_an_approval_that_timed_out_closes_its_panel_by_itself(
        monkeypatch, timeout):
    from ovat.tui.vibe.cli.textual_ui.widgets import approval_app
    from ovat.tui.vibe.cli.textual_ui.widgets.approval_app import ApprovalApp
    monkeypatch.setattr(approval_app, "_INPUT_GRACE_PERIOD_S", 0.0)

    async def go():
        async with running(approval={"task": "t"}) as (
                app, pilot, fake, handle):
            fake.broker.timeout = timeout
            await say(pilot, "q")
            await until(pilot, lambda: fake.approved is not None,
                        timeout=5, app=app)
            # nobody pressed anything: the panel must not wait for a person
            # to answer a question the agent has already given up on
            await until(pilot, lambda: not app.query(ApprovalApp),
                        timeout=5, app=app)
            # and it does not open late, after the client was already told
            await pilot.pause(1.5)
            assert not app.query(ApprovalApp)
            assert app._active_callback is None
    run(go())


def test_an_open_child_tab_shows_the_words_while_the_child_writes_them():
    async def go():
        async with running(session_factory=Delegating) as (
                app, pilot, fake, handle):
            fake.streamed = (("reasoning_delta", "Checking the handbook. "),
                             ("answer_delta", "Twenty days "),
                             ("answer_delta", "of leave."))
            await say(pilot, "ask the researcher")
            await until(pilot, lambda: fake.mid_run.is_set(), app=app)
            await pilot.pause(0.3)
            await app._show_subagent_chat("child-d1")
            # the child has not finished (the gate is shut), yet its words show
            await until(pilot, lambda: "Twenty days of leave." in screen_text(
                app), app=app)
            fake.gate.set()
    run(go())


def test_the_settled_delegate_card_unfolds_to_the_childs_answer():
    async def go():
        async with running(session_factory=Delegating) as (
                app, pilot, fake, handle):
            await say(pilot, "ask the researcher")
            await until(pilot, lambda: fake.mid_run.is_set(), app=app)
            fake.gate.set()
            await until(pilot, lambda: "Ran subagents" in screen_text(app),
                        app=app)
            from ovat.tui.vibe.cli.textual_ui.widgets.tools import ToolGroup
            app.query(ToolGroup).first().set_collapsed(False)
            await pilot.pause(0.3)
            # unfold the card itself, as a click on it does
            from ovat.tui.vibe.cli.textual_ui.widgets.tools import (
                CollapsibleSection, ToolResultMessage)
            result = app.query(ToolResultMessage).first()
            sections = list(result.query(CollapsibleSection))
            assert sections, "the settled card has nothing to unfold"
            sections[0].toggle()
            await until(pilot, lambda: "The policy is 20 days." in
                        screen_text(app), app=app)
    run(go())


def test_a_tool_group_ended_while_it_is_being_mounted_is_still_used():
    """Esc finishes the open tool group; if that lands while the group's mount
    is awaited, the next card used to find no group (an AttributeError in a
    worker, seen on the Windows runner)."""
    from ovat.tui.vibe.cli.textual_ui.handlers.event_handler import (
        EventHandler)

    async def go():
        handler = None

        async def mount(widget, **kw):
            await asyncio.sleep(0)
            handler.current_tool_group = None      # the interrupt got in

        handler = EventHandler(mount, lambda: True)
        group = await handler._ensure_tool_group()
        assert group is not None
    run(go())


def test_many_finished_children_stay_out_of_the_way_and_newest_is_on_top():
    async def go():
        class Many(Delegating):
            def _turn(self, text):
                self.stop.clear()
                self.sink(s.TurnStarted(text))
                for n in range(20):
                    self.sink(s.AgentActivity(Event(SUBAGENT_STARTED, {
                        "call_id": f"c{n}", "agent": f"helper{n}",
                        "kind": "workflow", "task": "t", "model": "m",
                        "endpoint_host": "local"})))
                    self.sink(s.AgentActivity(Event(SUBAGENT_DONE, {
                        "call_id": f"c{n}", "agent": f"helper{n}",
                        "answer": "ok", "status": "ok", "duration_s": 1.0,
                        "totals": {}})))
                    time.sleep(0.005)          # each its own start time
                self.busy = False
                self.sink(s.TurnDone("done", 1.0, {}, [], False, False))

        async with running(session_factory=Many, size=(80, 24)) as (
                app, pilot, fake, handle):
            await say(pilot, "go")
            await until(pilot, lambda: len(app.app_server.child_sessions)
                        == 20 and not app._is_busy(), app=app)
            await until(pilot, lambda: _list_text(app)[0].option_count == 21,
                        app=app)
            lst, text = _list_text(app)
            assert lst.option_count == 21          # all of them can be opened
            assert "Helper19" in text.splitlines()[1]
            assert lst.region.height <= 4
            await pilot.press("down")              # from the empty prompt
            await until(pilot, lambda: lst.has_focus
                        and 4 < lst.region.height <= 12, app=app)
    run(go())
