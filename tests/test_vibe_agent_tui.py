# tests/test_vibe_agent_tui.py
"""End-to-end tests for ``ovat agent`` (`ovat/tui/agent_app.py`) driven headless
via Textual's Pilot.

The TUI communicates over JSON-RPC with the real OVAT app server
(`ovat/tui/server/`) through ``AppServerSession``; only ``AgentSession`` is
faked to replay deterministic turns on a worker thread.

All waits use bounded polling (for slower Windows CI runners) and each test runs
via ``asyncio.run`` without ``pytest-asyncio``.
"""
import asyncio
import dataclasses
import re
import threading
import time
from contextlib import asynccontextmanager
from html import unescape
from pathlib import Path

import pytest

pytest.importorskip("textual")

from ovat.agent.permissions import ALWAYS, ONCE, REFUSE, SESSION  # noqa: E402
from ovat.agent.session import Session  # noqa: E402
from ovat.agentic import commands as ovat_commands  # noqa: E402
from ovat.agentic import session as s  # noqa: E402
from ovat.tui.agent_app import OvatAgentApp  # noqa: E402
from ovat.tui.server import start_ovat_app_server  # noqa: E402
from ovat.tui.vibe.cli import clipboard  # noqa: E402
from ovat.tui.vibe.cli.textual_ui.widgets import approval_app  # noqa: E402
from ovat.tui.vibe.cli.textual_ui.widgets.approval_app import \
    ApprovalApp  # noqa: E402
from ovat.tui.vibe.cli.textual_ui.widgets.chat_input.container import \
    ChatInputContainer  # noqa: E402
from ovat.tui.vibe.cli.textual_ui.widgets.chat_input.completion_popup import \
    CompletionPopup  # noqa: E402
from ovat.tui.vibe.cli.textual_ui.widgets.messages import (  # noqa: E402
    AssistantMessage, ErrorMessage, InterruptMessage, ReasoningMessage,
    SlashCommandMessage, UserCommandMessage, UserMessage, WarningMessage)
from ovat.tui.vibe.cli.textual_ui.widgets.theme_picker import \
    ThemePickerApp  # noqa: E402
from ovat.tui.vibe.cli.textual_ui.widgets.tools import ToolGroup  # noqa: E402
from ovat.tui.widgets.banner import Banner  # noqa: E402
from tests.test_ovat_app_server import FakeAgent, FakeSession, _wf  # noqa: E402

SIZE = (120, 40)
# A path with no brand word in it, so a scan of the screen is about the app.
CWD = "/work/ovat-project"


class SavingAgent(FakeAgent):
    """An engine with conversation memory, for /save and /load."""

    def __init__(self, native=True):
        super().__init__(native)
        self.session = Session(system_prompt="be brief")


class AppFake(FakeSession):
    agent_class = SavingAgent


def run(coro):
    asyncio.run(asyncio.wait_for(coro, 90))


async def until(pilot, check, timeout=8.0):
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "condition not met in time"
        await pilot.pause(0.05)


async def type_text(pilot, text):
    for ch in text:
        await pilot.press("space" if ch == " " else ch)


async def say(pilot, text):
    """Type a line and send it."""
    await type_text(pilot, text)
    await pilot.press("enter")


def screen_text(app) -> str:
    """Everything the screen shows, as plain text (from the screenshot the
    app would export, so it is what a person would see)."""
    svg = app.export_screenshot()
    rows: dict[float, list[tuple[int, str]]] = {}
    for m in re.finditer(
            r'<text class="[^"]*" x="([\d.]+)" y="([\d.]+)" '
            r'textLength="([\d.]+)"[^>]*>(.*?)</text>', svg):
        x, y, width, raw = (float(m.group(1)), float(m.group(2)),
                            float(m.group(3)), unescape(m.group(4)))
        text = raw.replace("\xa0", " ")
        cell = width / max(1, len(text))
        rows.setdefault(y, []).append((round(x / cell), text))
    lines = []
    for y in sorted(rows):
        line = ""
        for col, text in sorted(rows[y]):
            line += " " * max(0, col - len(line)) + text
        lines.append(line.rstrip())
    return "\n".join(lines)


def assert_no_foreign_brand(app):
    text = screen_text(app).lower()
    for word in ("mistral", "vibe"):
        assert word not in text, f"{word!r} on screen:\n{screen_text(app)}"


def facts(app) -> str:
    return str(app.query_one("#agent-facts").render())


def banner_text(app) -> str:
    banner = app.query_one(Banner)
    return (str(banner._model.render()) + " | " + str(banner._counts.render()))


@pytest.fixture(autouse=True)
def copied(monkeypatch):
    """The clipboard is recorded, never touched: the real one writes to the
    terminal device."""
    seen = []
    monkeypatch.setattr(clipboard, "copy_to_clipboard",
                        lambda text: seen.append(text) or True)
    return seen


@pytest.fixture(autouse=True)
def refused(monkeypatch):
    """Every method the app asked and the server does not answer. A flow the
    person can reach must never be one of them, so each test ends by checking
    this list is empty (a test that WANTS one clears it first)."""
    from ovat.tui.server import rpc
    seen = []
    real = rpc.not_supported

    def spy(method):
        seen.append(method)
        return real(method)
    monkeypatch.setattr(rpc, "not_supported", spy)
    yield seen
    assert seen == [], f"the app asked for methods OVAT does not serve: {seen}"


@asynccontextmanager
async def running(size=SIZE, hardware=False, cwd=CWD, animate=False,
                  session_factory=None, ready="GPU", workflow="w.yml",
                  **script):
    """The app on the real server with a fake session. Always shut down;
    yields (app, pilot, session, handle). `session_factory` swaps the fake
    session for another (the real AgentSession over a fake agent)."""
    made = []

    def factory(workflow, sink, cwd=None):
        fake = (session_factory or AppFake)(workflow, sink, cwd, **script)
        made.append(fake)
        return fake

    session, handle = await start_ovat_app_server(
        workflow, session_factory=factory, cwd=cwd)
    app = OvatAgentApp(session, handle, history_file=None, animate=animate,
                       hardware=hardware)
    try:
        async with app.run_test(size=size, tooltips=True) as pilot:
            await until(pilot, lambda: app.query("#agent-facts")
                        and ready in facts(app))
            yield app, pilot, made[0], handle
    finally:
        await asyncio.wait_for(session.close(), 10)
        await asyncio.wait_for(handle.close(), 10)


# ---- the start -----------------------------------------------------------------

def test_the_app_starts_with_ovats_banner_and_bar():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await pilot.pause(0.3)
            banner = banner_text(app)
            assert "Qwen3.5-4B-int4-ov" in banner and "GPU" in banner
            assert "native" in banner and "1 tool" in banner
            assert "1 subagent" in banner and "loading" not in banner
            assert "GPU" in facts(app) and "native" in facts(app)
            text = screen_text(app)
            assert "OVAT" in text and str(Path(CWD)) in text
            assert app.theme == "ovat"          # "auto" is OVAT's own theme
            assert_no_foreign_brand(app)
    run(go())


def test_the_banner_shows_the_model_and_stops_saying_loading():
    # Seen with a real model: the banner's base on_mount ran twice (once
    # through super(), once through Textual's own dispatch), and the first
    # wave timer, no longer referenced, kept writing "loading" over the
    # model line after the agent was ready.
    async def go():
        async with running(animate=True, ready="",
                           hold_build=True) as (app, pilot, fake, handle):
            await pilot.pause(0.3)
            assert "loading" in banner_text(app)
            fake.build_gate.set()
            await until(pilot, lambda: handle.ready)
            await pilot.pause(0.5)
            assert "loading" not in banner_text(app)
            assert "Qwen3.5-4B-int4-ov" in banner_text(app)
    run(go())


def test_the_banner_shows_only_the_workflow_file_name():
    async def go():
        path = str(Path("/some/very/long/folder/subagents.yml"))
        async with running(workflow=path) as (app, pilot, fake, handle):
            banner = banner_text(app)
            assert "subagents.yml" in banner
            assert "long" not in banner
    run(go())


def test_nothing_that_phones_home_or_nags_is_on():
    """No update check, no telemetry, no feedback prompt, no editor promo,
    no what's-new from the app this was copied from, no notifications. The
    update check, feedback bar, promo and what's-new are removed from the client."""
    from ovat.tui.vibe.cli.textual_ui.widgets.messages import (
        GreetingMessage, WhatsNewMessage)

    async def go():
        async with running() as (app, pilot, fake, handle):
            await pilot.pause(0.5)
            config = app.config
            assert not config.enable_update_checks
            assert not config.enable_telemetry
            assert not config.enable_notifications
            assert not config.show_greeting
            for gone in ("_check_update", "_check_and_show_whats_new",
                         "_maybe_show_vscode_extension_promo",
                         "_maybe_show_feedback_bar"):
                assert not hasattr(app, gone), gone
            assert not app.query(WhatsNewMessage)
            assert not app.query(GreetingMessage)
            assert (await app.app_server.resources.feedback.should_show(
                pending_user_messages=1)) is False
    run(go())


def test_without_a_workflow_the_app_says_how_to_start_one():
    async def go():
        async with running(workflow=None, session_factory=_real_session,
                           ready="") as (app, pilot, session, handle):
            await until(pilot, lambda: app.query(ErrorMessage))
            assert "No workflow here" in app.query_one(ErrorMessage)._error
            assert "/workflow" in app.query_one(ErrorMessage)._error
            assert app.is_running and not app._fatal_init_error
            await until(pilot, lambda: "no agent loaded" in banner_text(app))
    run(go())


def test_a_workflow_that_does_not_build_is_not_fatal():
    # The banner never gets an agent, so `running` cannot wait for its facts.
    async def failing():
        made = []

        def factory(workflow, sink, cwd=None):
            fake = AppFake(workflow, sink, cwd,
                           fail_build="Could not build w.yml: boom")
            made.append(fake)
            return fake
        session, handle = await start_ovat_app_server(
            "w.yml", session_factory=factory, cwd=CWD)
        app = OvatAgentApp(session, handle, history_file=None, animate=False,
                           hardware=False)
        try:
            async with app.run_test(size=SIZE, tooltips=True) as pilot:
                await until(pilot, lambda: app.query(ErrorMessage))
                assert "boom" in app.query_one(ErrorMessage)._error
                await until(pilot, lambda: "no agent loaded" in banner_text(
                    app))
                assert app.is_running and not app._fatal_init_error
                # ... and it is fixed the way the message says: /workflow.
                made[0].fail_build = None
                await say(pilot, "/workflow fixed.yml")
                await until(pilot, lambda: "GPU" in facts(app))
                assert "fixed.yml" in banner_text(app)
                await say(pilot, "hello")
                await until(pilot, lambda: app.query(AssistantMessage))
                assert made[0].asked == ["hello"]
        finally:
            await asyncio.wait_for(session.close(), 10)
            await asyncio.wait_for(handle.close(), 10)
    run(failing())


# ---- a turn --------------------------------------------------------------------

def test_a_question_streams_a_tool_group_then_the_answer():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "How many leave days?")
            await until(pilot, lambda: app.query(AssistantMessage))
            assert "How many leave days?" in app.query_one(
                UserMessage)._content
            assert app.query(ToolGroup)
            assert "New hires get 20 days." in app.query_one(
                AssistantMessage).get_content()
            await until(pilot, lambda: not app.query("LoadingWidget"))
            assert fake.asked == ["How many leave days?"]
            # the size of the conversation: 100 tokens read, 20 written
            await until(pilot, lambda: "context 120 tokens" in facts(app))
            assert_no_foreign_brand(app)
    run(go())


def test_markup_like_text_cannot_break_answers_or_shell_output():
    async def go():
        async with running(answer="See C:\\hr\\[/leave].md [/bold]",
                           shell_lines=("hello [/bold] world",)) as (
                app, pilot, fake, handle):
            await say(pilot, "q")
            await until(pilot, lambda: app.query(AssistantMessage))
            assert "C:\\hr\\[/leave].md [/bold]" in app.query_one(
                AssistantMessage).get_content()
            await say(pilot, "!echo x")
            await until(pilot, lambda: "hello [/bold] world" in screen_text(
                app))
    run(go())


def test_esc_stops_a_running_answer():
    async def go():
        async with running(hold_turn=True) as (app, pilot, fake, handle):
            await say(pilot, "long")
            await until(pilot, lambda: fake.busy)
            await pilot.press("escape")
            await until(pilot, lambda: app.query(InterruptMessage))
            assert fake.cancels >= 1
            await until(pilot, lambda: not app._agent_job_active())
            # the prompt takes the next question
            fake.turn_gate.set()
            await say(pilot, "again")
            await until(pilot, lambda: fake.asked == ["long", "again"])
    run(go())


def test_a_question_typed_while_busy_waits_in_the_queue_and_runs_next():
    async def go():
        async with running(hold_turn=True) as (app, pilot, fake, handle):
            await say(pilot, "first")
            await until(pilot, lambda: fake.busy)
            await say(pilot, "second")
            await pilot.pause(0.3)
            assert fake.asked == ["first"]
            fake.turn_gate.set()
            await until(pilot, lambda: fake.asked == ["first", "second"])
    run(go())


# ---- approvals -----------------------------------------------------------------

@pytest.mark.parametrize("key, decision, said_yes", [
    ("1", ONCE, True), ("y", ONCE, True), ("2", SESSION, True),
    # 3 is "always allow" (saved for the project), 4 and n are Deny
    ("3", ALWAYS, True), ("4", REFUSE, False), ("n", REFUSE, False)])
def test_the_approval_panel_answers_reach_the_broker(
        monkeypatch, key, decision, said_yes):
    monkeypatch.setattr(approval_app, "_INPUT_GRACE_PERIOD_S", 0.0)

    async def go():
        async with running(approval={"task": "t"}) as (
                app, pilot, fake, handle):
            await say(pilot, "q")
            await until(pilot, lambda: app.query(ApprovalApp))
            panel = app.query_one(ApprovalApp)
            assert app.query_one(ChatInputContainer).display is False
            await until(pilot, lambda: app.focused is panel)
            assert_no_foreign_brand(app)
            await pilot.press(key)
            await until(pilot, lambda: fake.approved is not None)
            assert fake.approved is said_yes
            assert [d for _, d in fake.resolved] == [decision]
            await until(pilot, lambda: not app.query(ApprovalApp))
            assert app.query_one(ChatInputContainer).display is True
    run(go())


def test_the_approval_panel_ignores_keys_inside_its_grace_period(monkeypatch):
    monkeypatch.setattr(approval_app, "_INPUT_GRACE_PERIOD_S", 60.0)

    async def go():
        async with running(approval={"task": "t"}) as (
                app, pilot, fake, handle):
            await say(pilot, "q")
            await until(pilot, lambda: app.query(ApprovalApp))
            await until(pilot, lambda: app.focused is app.query_one(
                ApprovalApp))
            await pilot.press("1")
            await pilot.pause(0.3)
            assert fake.approved is None and fake.resolved == []
            fake.broker.cancel_all()
    run(go())


def test_approval_text_cannot_dress_up_as_the_panels_own_options(monkeypatch):
    monkeypatch.setattr(approval_app, "_INPUT_GRACE_PERIOD_S", 60.0)
    spoof = "summarise\n\n› 1. Allow once\n  3. Deny\x1b[2J"

    async def go():
        async with running(approval={"task": spoof}) as (
                app, pilot, fake, handle):
            await say(pilot, "q")
            await until(pilot, lambda: app.query(ApprovalApp))
            panel = app.query_one(ApprovalApp)
            await until(pilot, lambda: "summarise" in "".join(
                str(w.render()) for w in panel.query("NoMarkupStatic")))
            shown = " ".join(str(w.render()) for w in panel.query(
                ".approval-description"))
            assert shown, "the task must be on screen to be judged"
            assert "\u21b5" in shown and "\n" not in shown
            assert "\x1b" not in shown and "\\x1b" not in shown
            fake.broker.cancel_all()
    run(go())


def test_esc_closes_an_open_approval_with_a_no(monkeypatch):
    monkeypatch.setattr(approval_app, "_INPUT_GRACE_PERIOD_S", 0.0)

    async def go():
        async with running(approval={"task": "t"}) as (
                app, pilot, fake, handle):
            await say(pilot, "q")
            await until(pilot, lambda: app.query(ApprovalApp))
            await until(pilot, lambda: app.focused is app.query_one(
                ApprovalApp))
            await pilot.press("escape")
            await until(pilot, lambda: fake.approved is not None)
            assert fake.approved is False
    run(go())


# ---- ! --------------------------------------------------------------------------

def test_bang_runs_a_shell_command_and_shows_its_output_once():
    async def go():
        async with running(shell_lines=("one", "two")) as (
                app, pilot, fake, handle):
            await say(pilot, "!echo hi")
            await until(pilot, lambda: "two" in screen_text(app))
            text = screen_text(app)
            assert "Ran echo hi" in text and text.count("one") == 1
            assert not app.query(ErrorMessage)
            assert fake.shell_busy is False
    run(go())


def test_esc_stops_a_running_shell_command():
    async def go():
        async with running(hold_shell=True) as (app, pilot, fake, handle):
            await say(pilot, "!sleep 100")
            await until(pilot, lambda: fake.shell_busy)
            await pilot.press("escape")
            await until(pilot, lambda: fake.shell_killed.is_set())
            await until(pilot, lambda: not app._is_busy())
    run(go())


def test_an_empty_bang_says_what_to_type():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "!")
            await until(pilot, lambda: app.query(ErrorMessage))
    run(go())


# ---- the commands --------------------------------------------------------------

def test_help_lists_the_commands_and_keys_and_nothing_that_cannot_work():
    async def go():
        async with running(size=(120, 60)) as (app, pilot, fake, handle):
            await say(pilot, "/help")
            await until(pilot, lambda: len(app.query(UserCommandMessage)))
            await pilot.pause(0.3)
            text = screen_text(app)
            for name in [c.name for c in ovat_commands.COMMANDS
                         if c.name not in ("quit", "new")] + [
                             "clear", "exit", "status", "theme", "resume",
                             "rewind", "rename", "branch", "log", "compact",
                             "model", "thinking", "reload", "config", "mcp", "voice"]:
                assert f"/{name}" in text, name
            for gone in ("/teleport", "/retry"):
                assert gone not in text, gone
            # copied commands say what they do HERE: /voice is a local
            # dictation switch, /reload has no skills, /mcp no hosted login
            assert "local voice dictation" in text
            for vibe_words in ("Configure voice settings", "skills",
                               "/connectors", "login <alias>"):
                assert vibe_words not in text, vibe_words
            assert "Ctrl+O" in text and "Shift+Tab" in text
            # /branch's own text has `ovat agent --resume <id>` in a code
            # span, where an escape would be shown as is
            assert "&lt;" not in text and "--resume <id>" in text
            # a usage in angle brackets is not eaten as an HTML tag
            assert "<engine>" in text and "<subagent> <task>" in text
            assert_no_foreign_brand(app)
    run(go())


def test_slash_lists_every_command_in_the_popup():
    async def go():
        async with running(size=(120, 50)) as (app, pilot, fake, handle):
            await pilot.press("/")
            popup = app.query_one("#completion-popup")
            await until(pilot, lambda: popup.styles.display == "block"
                        and bool(popup.query(".completion-command")))
            text = popup.content_text
            for name in ("help", "doctor", "telemetry", "agents", "ask"):
                assert f"/{name}" in text
            await pilot.press("escape")
    run(go())


def _highlighted(popup) -> int:
    rows = list(popup.query("_CompletionRow"))
    return next(i for i, r in enumerate(rows)
                if r.has_class("completion-selected"))


def test_the_wheel_moves_the_highlight_in_the_completion_popup():
    from textual import events

    async def go():
        async with running(size=(120, 50)) as (app, pilot, fake, handle):
            await pilot.press("/")
            popup = app.query_one("#completion-popup")
            await until(pilot, lambda: popup.styles.display == "block"
                        and bool(popup.query(".completion-command")))
            assert _highlighted(popup) == 0
            popup.post_message(events.MouseScrollDown(
                popup, 1, 1, 0, 1, 0, False, False, False))
            await until(pilot, lambda: _highlighted(popup) == 1)
            popup.post_message(events.MouseScrollUp(
                popup, 1, 1, 0, -1, 0, False, False, False))
            await until(pilot, lambda: _highlighted(popup) == 0)
            # Mouse scroll up at index 0 must not wrap to the bottom
            popup.post_message(events.MouseScrollUp(
                popup, 1, 1, 0, -1, 0, False, False, False))
            await pilot.pause(0.05)
            assert _highlighted(popup) == 0
            # But keyboard Up arrow must wrap to the bottom
            rows = list(popup.query("_CompletionRow"))
            await pilot.press("up")
            await until(pilot, lambda: _highlighted(popup) == len(rows) - 1)
            # Mouse scroll down at the bottom must not wrap to index 0
            popup.post_message(events.MouseScrollDown(
                popup, 1, 1, 0, 1, 0, False, False, False))
            await pilot.pause(0.05)
            assert _highlighted(popup) == len(rows) - 1
            # But keyboard Down arrow must wrap to index 0
            await pilot.press("down")
            await until(pilot, lambda: _highlighted(popup) == 0)
            await pilot.press("escape")
    run(go())


def test_a_click_on_a_row_of_the_completion_popup_chooses_it():
    async def go():
        async with running(size=(120, 50)) as (app, pilot, fake, handle):
            await pilot.press("/")
            popup = app.query_one("#completion-popup")
            await until(pilot, lambda: popup.styles.display == "block"
                        and bool(popup.query(".completion-command")))
            rows = list(popup.query("_CompletionRow"))
            cell = rows[2].query_one(".completion-command")
            label = str(cell.render())

            def on_screen() -> bool:
                # Mounted is not drawn: before the first layout the row has no
                # place, and the click lands on nothing (seen on Windows CI).
                if not cell.region.area:
                    return False
                under, _ = app.screen.get_widget_at(*cell.region.offset)
                return under is cell
            await until(pilot, on_screen)
            await pilot.click(cell)
            box = app.query_one("#input-body")
            await until(pilot, lambda: box.value.strip() == label.strip())
            assert popup.styles.display == "none"
    run(go())


def test_at_offers_the_subagents_before_any_file():
    async def go():
        async with running(size=(120, 50)) as (app, pilot, fake, handle):
            await type_text(pilot, "@resear")
            popup = app.query_one("#completion-popup")
            await until(pilot, lambda: popup.styles.display == "block")
            # The copied controller ignores Tab while a lookup is still
            # running. Each typed letter starts one, and on a busy runner the
            # popup can show an earlier letter's list before the last one
            # finishes, so the Tab below did nothing (seen on macOS CI).
            manager = app.query_one(ChatInputContainer)._completion_manager
            await until(pilot, lambda: manager._active_controller is not None
                        and manager._active_controller._pending_future is None
                        and bool(popup.query(".completion-command"))
                        and "researcher" in popup.content_text)
            first = popup.query("_CompletionRow").first()
            assert "researcher" in str(
                first.query_one(".completion-command").render())
            assert "reads docs" in popup.content_text
            await pilot.press("tab")
            box = app.query_one("#input-body")
            await until(pilot, lambda: box.value.startswith("@researcher"))
    run(go())


def test_todo_opens_the_plan_the_todo_tool_wrote():
    """Verify /todo renders the task plan from todo tool cards client-side."""
    from ovat.tui.vibe.cli.textual_ui.screens.todo_overlay import \
        TodoOverlayScreen
    todos = [{"id": "1", "content": "read the docs", "status": "in_progress",
              "priority": "high"}]
    tool = {"name": "todo", "arguments": {"action": "write", "todos": todos},
            "display": {"kind": "todo", "action": "write", "todos": todos}}

    async def go():
        async with running(extra_tools=[tool]) as (app, pilot, fake, handle):
            await say(pilot, "plan it")
            await until(pilot, lambda: app.query(AssistantMessage)
                        and not app._is_busy())
            await say(pilot, "/todo")
            await until(pilot, lambda: isinstance(app.screen,
                                                  TodoOverlayScreen))
            await until(pilot, lambda: "read the docs" in screen_text(app))
    run(go())


def test_an_unknown_command_suggests_a_near_one_and_is_not_sent_to_the_model():
    async def go():
        async with running() as (app, pilot, fake, handle):
            # (typed, the completion list would take the first Enter)
            await app._dispatch_submitted_value("/tols x")
            await until(pilot, lambda: app.query(WarningMessage))
            text = app.query_one(WarningMessage)._message
            assert "/tols" in text and "/tools" in text
            await say(pilot, "/zzqq")
            await until(pilot, lambda: len(app.query(WarningMessage)) == 2)
            assert "No command `/zzqq`" in list(
                app.query(WarningMessage))[1]._message
            assert fake.asked == []
            # a path is not a mistyped command: it is a question
            await say(pilot, "/etc/hosts what is this")
            await until(pilot, lambda: fake.asked)
            assert fake.asked == ["/etc/hosts what is this"]
    run(go())


def test_new_clears_the_conversation_and_clear_does_too():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "one")
            await until(pilot, lambda: app.query(AssistantMessage))
            await say(pilot, "/new")
            await until(pilot, lambda: fake.cleared == 1)
            await until(pilot, lambda: not app.query(AssistantMessage))
            # The notice is drawn a moment after the old messages go; a single
            # read of the screen failed on the slower Windows runner.
            await until(pilot, lambda: "New conversation started"
                        in screen_text(app))
            await say(pilot, "/clear")
            await until(pilot, lambda: fake.cleared == 2)
    run(go())


def test_tools_lists_the_tools_with_their_permissions():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "/tools")
            await until(pilot, lambda: "search_docs" in screen_text(app))
            text = screen_text(app)
            assert "delegate" in text and "allow" in text
    run(go())


def test_agents_lists_subagents_and_whether_a2a_is_serving():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "/agents")
            await until(pilot, lambda: "researcher" in screen_text(app))
            text = screen_text(app)
            assert "reads docs" in text and "not serving" in text
    run(go())


def test_ask_sends_the_task_straight_to_the_subagent():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "/ask researcher find the leave rules")
            await until(pilot, lambda: fake.subagent_calls)
            assert fake.subagent_calls == [
                ("researcher", "find the leave rules")]
            assert fake.asked == []                  # not the main model
            await until(pilot, lambda: app.query(AssistantMessage))
            # one line for what was asked, not the command AND an @ line
            assert not app.query(SlashCommandMessage)
            assert [m._content for m in app.query(UserMessage)] == [
                "@researcher find the leave rules"]
    run(go())


def test_ask_needs_a_known_subagent_and_a_task():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "/ask researcher")
            await until(pilot, lambda: len(app.query(WarningMessage)) == 1)
            assert "Usage" in app.query_one(WarningMessage)._message
            await say(pilot, "/ask nobody do it")
            await until(pilot, lambda: len(app.query(WarningMessage)) == 2)
            assert "researcher" in list(app.query(WarningMessage))[1]._message
            assert fake.subagent_calls == [] and fake.asked == []
    run(go())


def test_serve_starts_and_stops_the_a2a_server_and_its_lines_are_notes():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "/serve")
            await until(pilot, lambda: fake.server_calls == ["start"])
            # the server's line is a note in the transcript, not a toast
            await until(pilot, lambda: any(
                "serving on 127.0.0.1:9999" in screen_text(app)
                for _ in [0]))
            assert not any("serving on" in n.message
                           for n in app._notifications)
            await until(pilot, lambda: "a2a serving" in facts(app))
            await say(pilot, "/serve stop")
            await until(pilot, lambda: fake.server_calls == ["start", "stop"])
            await until(pilot, lambda: "a2a serving" not in facts(app))
    run(go())


def test_serve_with_something_else_after_it_does_not_start_a_server():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "/serve now")
            await until(pilot, lambda: "not a command" in screen_text(app))
            assert fake.server_calls == []
            await say(pilot, "/serve stop")
            await until(pilot, lambda: "not running" in screen_text(app))
            assert fake.server_calls == []
    run(go())


def test_notices_from_the_session_land_in_the_transcript_by_level():
    async def go():
        async with running() as (app, pilot, fake, handle):
            fake.sink(s.Notice("warn", "a2a server stopped (exit 1)"))
            fake.sink(s.Notice("error", "it broke"))
            await until(pilot, lambda: app.query(WarningMessage)
                        and app.query(ErrorMessage))
            assert "a2a server stopped" in app.query_one(
                WarningMessage)._message
            assert not app._notifications
    run(go())


def test_engine_switches_rebuild_the_agent_and_the_screen_follows():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "/engine fast")
            await until(pilot, lambda: app.query(WarningMessage))
            assert "native, react" in app.query_one(WarningMessage)._message
            assert fake.engines == [None]
            await say(pilot, "/engine react")
            await until(pilot, lambda: fake.engines == [None, "react"])
            await until(pilot, lambda: "react" in facts(app))
            await until(pilot, lambda: "react" in banner_text(app))
            assert "loading" not in banner_text(app)
            # and the next question runs on the new agent
            await say(pilot, "hi")
            await until(pilot, lambda: fake.asked == ["hi"])
    run(go())


def test_workflow_loads_another_file_and_a_bad_one_keeps_the_old_agent():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "/workflow other.yml")
            await until(pilot, lambda: fake.workflow == "other.yml"
                        and "other.yml" in banner_text(app))
            await say(pilot, "/workflow bad.yml")
            await until(pilot, lambda: app.query(ErrorMessage))
            assert "bad.yml" in app.query_one(ErrorMessage)._error
            await until(pilot, lambda: fake.workflow == "other.yml")
            await until(pilot, lambda: "GPU" in banner_text(app)
                        and "other.yml" in banner_text(app))
            await say(pilot, "still there")
            await until(pilot, lambda: fake.asked == ["still there"])
            await say(pilot, "/workflow")
            await until(pilot, lambda: len(app.query(WarningMessage)) >= 1)
    run(go())


def test_switching_is_refused_politely_while_the_agent_works():
    async def go():
        async with running(hold_turn=True) as (app, pilot, fake, handle):
            await say(pilot, "long")
            await until(pilot, lambda: fake.busy)
            await say(pilot, "/engine react")
            await pilot.pause(0.3)
            assert fake.engines == [None]        # not rebuilt under a turn
            fake.turn_gate.set()
    run(go())


def test_trace_says_what_the_last_answer_did():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "/trace")
            await until(pilot, lambda: "Nothing yet" in screen_text(app))
            fake.last_trace = {
                "engine": "native",
                "totals": {"turns": 2, "tool_calls": 1, "latency_s": 1.5},
                "turns": [{"latency_s": 1.0, "prompt_tokens": 90,
                           "completion_tokens": 10, "finish_reason": "stop",
                           "tool_calls": [{"name": "search_docs",
                                           "duration_s": 0.4}]}]}
            await say(pilot, "/trace")
            await until(pilot, lambda: "search_docs" in screen_text(app))
            await until(pilot, lambda: "2 turns" in screen_text(app))
    run(go())


def test_yolo_switches_to_auto_approve_and_back(monkeypatch):
    monkeypatch.setattr(approval_app, "_INPUT_GRACE_PERIOD_S", 0.0)

    async def go():
        async with running(approval={"task": "t"}) as (
                app, pilot, fake, handle):
            await say(pilot, "/yolo")
            await until(pilot, lambda: fake.broker.auto_approve)
            await until(pilot, lambda: "auto-approve" in screen_text(app))
            # a tool that would ask is now approved without the panel
            await say(pilot, "q")
            await until(pilot, lambda: fake.approved is not None)
            assert fake.approved is True and not app.query(ApprovalApp)
            await until(pilot, lambda: not app._is_busy())
            await say(pilot, "/yolo")
            await until(pilot, lambda: not fake.broker.auto_approve)
            await until(pilot, lambda: "Tools ask again" in screen_text(app))
    run(go())


def test_shift_tab_does_the_same_switch_as_yolo():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await pilot.press("shift+tab")
            await until(pilot, lambda: fake.broker.auto_approve)
            await pilot.press("shift+tab")
            await until(pilot, lambda: not fake.broker.auto_approve)
    run(go())


def test_save_and_load_keep_a_conversation(tmp_path):
    async def go():
        async with running(cwd=str(tmp_path)) as (app, pilot, fake, handle):
            await say(pilot, "/save mine")
            saved = tmp_path / ".ovat" / "sessions" / "mine.json"
            await until(pilot, lambda: saved.is_file())
            fake.agent.session = Session(system_prompt="other")
            handle._ctx.anchors["stale"] = 1
            await say(pilot, "/load mine")
            await until(pilot, lambda: fake.agent.session.messages
                        == Session.load(str(saved)).messages
                        and "Loaded" in screen_text(app))
            assert handle._ctx.anchors == {}
            await say(pilot, "/load nothere")
            await until(pilot, lambda: "Saved: mine" in " ".join(
                w._message for w in app.query(WarningMessage)))
    run(go())


def test_copy_copies_the_last_answer(copied):
    async def go():
        async with running(answer="Twenty days.") as (
                app, pilot, fake, handle):
            await say(pilot, "/copy")
            await pilot.pause(0.3)
            assert copied == []                  # nothing to copy yet
            await say(pilot, "q")
            await until(pilot, lambda: app.query(AssistantMessage))
            await say(pilot, "/copy")
            await until(pilot, lambda: copied)
            assert "Twenty days." in copied[-1]
    run(go())


def test_the_bar_shows_the_size_of_the_conversation_and_not_all_it_cost():
    """It added up every turn since the start, so /compact changed nothing
    and /resume kept the number of the conversation before."""
    async def go():
        async with running(totals={"prompt_tokens": 9000,
                                   "completion_tokens": 100}) as (
                app, pilot, fake, handle):
            for n, word in enumerate(("one", "two"), 1):
                await say(pilot, word)
                await until(pilot, lambda: len(app.query(AssistantMessage))
                            == n and not app._is_busy())
            assert fake.totals["prompt_tokens"] == 18_000
            await until(pilot, lambda: "context 9,100 tokens" in facts(app))
            await say(pilot, "/compact")
            await until(pilot, lambda: "context ~" in facts(app))
            size, counted = fake.context
            assert 0 < size < 1000 and not counted
            assert f"context ~{size:,} tokens" in facts(app)
            await say(pilot, "three")               # counted by the model again
            await until(pilot, lambda: "context 9,100 tokens" in facts(app))
    run(go())


def test_status_shows_the_agents_own_numbers():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "q")
            await until(pilot, lambda: app.query(AssistantMessage))
            await say(pilot, "/status")
            await until(pilot, lambda: "Agent Statistics" in screen_text(app))
            text = screen_text(app)
            assert "Qwen3.5-4B-int4-ov on GPU, native engine" in text
            assert "Prompt Tokens Used (since OVAT started): 100" in text
            assert "Context (this conversation): 120" in text
            assert "$" not in text                # a local model has no bill
            assert_no_foreign_brand(app)
    run(go())


def test_quit_leaves_the_app():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "/quit")
            await until(pilot, lambda: not app.is_running)
    run(go())


def test_theme_saves_the_choice_and_esc_restores_the_previous_theme(tmp_path):
    from ovat.agentic import prefs

    async def go():
        async with running(cwd=str(tmp_path)) as (app, pilot, fake, handle):
            assert app.theme == "ovat"
            await say(pilot, "/theme")
            await until(pilot, lambda: app.query(ThemePickerApp))
            picker = app.query_one(ThemePickerApp)
            names = [str(o.prompt) for o in picker.query_one(
                "OptionList").options] if picker.query("OptionList") else []
            assert any("ovat" in n for n in names)
            await pilot.press("down")
            await until(pilot, lambda: app.theme != "ovat")
            await pilot.press("escape")
            await until(pilot, lambda: not app.query(ThemePickerApp))
            assert app.theme == "ovat"
            await say(pilot, "/theme")
            await until(pilot, lambda: app.query(ThemePickerApp))
            await pilot.press("down")
            await pilot.press("enter")
            await until(pilot, lambda: not app.query(ThemePickerApp))
            chosen = app.theme
            assert chosen != "ovat"
            await until(pilot, lambda: prefs.load(str(tmp_path)).get("theme") == chosen)
            # A later runtime update keeps the saved choice.
            await say(pilot, "/engine react")
            await until(pilot, lambda: "react" in facts(app))
            await pilot.pause(0.3)
            assert app.theme == chosen
    run(go())


# ---- /doctor and /telemetry -----------------------------------------------------

def _plain(widgets) -> str:
    import io

    from rich.console import Console
    out = io.StringIO()
    console = Console(file=out, width=100, color_system=None)
    for widget in widgets:
        if all(node.display for node in widget.ancestors_with_self
               if hasattr(node, "display")):
            console.print(widget.content)
    return "".join(out.getvalue().split())


def _fake_checks(config_path=None):
    from ovat.cli.diagnostics import Check
    return [Check("Python", "ok", "fine here"),
            Check("OVMS serving", "warn", "Run 'ovat setup' to install it"),
            Check("Core dependencies", "ok", "all 9 importable"),
            Check("Workflow config", "fail", "no such file: w.yml")]


def test_doctor_is_a_block_in_the_chat_and_ctrl_o_opens_what_passed(
        monkeypatch):
    from ovat.cli import diagnostics
    from ovat.tui.widgets.doctor import DoctorReport
    monkeypatch.setattr(diagnostics, "run_checks", _fake_checks)

    async def go():
        async with running(size=(100, 40)) as (app, pilot, fake, handle):
            await say(pilot, "/doctor")
            await until(pilot, lambda: app.query(DoctorReport)
                        and app.query_one(DoctorReport).checks is not None)
            await pilot.pause(0.2)
            report = app.query_one(DoctorReport)
            assert report.screen is app.screen              # in the chat
            shown = _plain(report.query("Static"))
            assert shown.index("Workflowconfig") < shown.index("OVMSserving")
            assert "2checksok" in shown and "finehere" not in shown
            await pilot.press("ctrl+o")
            await pilot.pause(0.2)
            assert "all9importable" in _plain(report.query("Static"))
            assert_no_foreign_brand(app)
    run(go())


def test_doctor_copy_puts_the_plain_report_on_the_clipboard(
        monkeypatch, copied):
    from ovat.cli import diagnostics
    from ovat.tui.widgets.doctor import DoctorReport
    monkeypatch.setattr(diagnostics, "run_checks", _fake_checks)

    async def go():
        async with running(size=(100, 30)) as (app, pilot, fake, handle):
            await say(pilot, "/doctor copy")
            await until(pilot, lambda: "run `/doctor` first" in screen_text(
                app).replace("\n", " ") or "Nothing to copy" in screen_text(
                app))
            await say(pilot, "/doctor")
            await until(pilot, lambda: app.query(DoctorReport)
                        and app.query_one(DoctorReport).checks is not None)
            await say(pilot, "/doctor copy")
            await until(pilot, lambda: copied)
            lines = copied[-1].splitlines()
            assert "1 fail · 1 warn · 2 ok" in lines[0]
    run(go())


def test_a_doctor_that_cannot_run_says_why_and_the_app_lives(monkeypatch):
    from ovat.cli import diagnostics
    from ovat.tui.widgets.doctor import DoctorReport

    def broken(config_path=None):
        raise ImportError("openvino is broken")
    monkeypatch.setattr(diagnostics, "run_checks", broken)

    async def go():
        async with running(size=(100, 30)) as (app, pilot, fake, handle):
            await say(pilot, "/doctor")
            await until(pilot, lambda: app.query(DoctorReport)
                        and app.query_one(DoctorReport).error)
            assert "openvino is broken" in app.query_one(DoctorReport).error
            assert app.is_running
    run(go())


class _FakeSource:
    def __init__(self, name, values=None, unavailable=None):
        self.name, self._values, self._unavailable = name, values, unavailable
        self.stopped = False

    @property
    def unavailable(self):
        return self._unavailable

    def sample(self):
        return dict(self._values or {})

    def start(self):
        pass

    def stop(self):
        self.stopped = True


def _telemetry_sources():
    return [_FakeSource("system", {"cpu_pct": 97.0, "ram_used_pct": 40.0,
                                   "threads": 4.0, "cpu0_pct": 12.0}),
            _FakeSource("npu", unavailable="no NPU found. Install the "
                                           "driver; then retry")]


def test_telemetry_opens_over_the_chat_with_the_agents_numbers_and_esc_returns(
        monkeypatch):
    from textual.widgets import DataTable

    from ovat.tui import telemetry
    sources = _telemetry_sources()
    monkeypatch.setattr(telemetry, "_default_sources", lambda: sources)

    async def go():
        async with running(size=(80, 24), hold_turn=True) as (
                app, pilot, fake, handle):
            fake.agent.last_trace = {"totals": {
                "prompt_tokens": 120, "completion_tokens": 30, "turns": 2}}
            await say(pilot, "long")             # a turn is running: Esc on
            await until(pilot, lambda: fake.busy)  # the page must not stop it
            await say(pilot, "/telemetry")
            await until(pilot, lambda: isinstance(app.screen,
                                                   telemetry.TelemetryView)
                        and app.screen._tiles)
            view = app.screen
            assert view.styles.background.a == 1            # opaque
            assert view.query_one("#tel-tiles").region.height == 4
            table = view.query_one("#tel-table", DataTable)
            assert table.region.y < 20 and table.row_count >= 3
            await until(pilot, lambda: view.live.latest(
                "agent.prompt_tokens") == 120)
            assert "npu n/a (no NPU found)" in str(
                view.query_one("#tel-sources").render())
            await pilot.press("escape")
            await until(pilot, lambda: not isinstance(
                app.screen, telemetry.TelemetryView))
            assert all(src.stopped for src in sources)
            assert fake.cancels == 0              # Esc closed the page only
            assert fake.busy
            fake.turn_gate.set()
    run(go())


# ---- keys ----------------------------------------------------------------------

def test_ctrl_o_folds_and_opens_the_tool_calls():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "q")
            await until(pilot, lambda: app.query(AssistantMessage))
            group = app.query_one(ToolGroup)
            assert group._is_collapsed
            await pilot.press("ctrl+o")
            await until(pilot, lambda: not group._is_collapsed)
            await pilot.press("ctrl+o")
            await until(pilot, lambda: group._is_collapsed)
    run(go())


def test_ctrl_t_also_folds_the_tool_calls_for_terminals_that_eat_ctrl_o():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "q")
            await until(pilot, lambda: app.query(AssistantMessage))
            group = app.query_one(ToolGroup)
            await pilot.press("ctrl+t")
            await until(pilot, lambda: not group._is_collapsed)
            await pilot.press("ctrl+t")
            await until(pilot, lambda: group._is_collapsed)
    run(go())


def test_ctrl_c_twice_quits_when_idle():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await pilot.press("ctrl+c")
            assert app.is_running
            await until(pilot, lambda: "again to quit" in screen_text(app))
            await pilot.press("ctrl+c")
            await until(pilot, lambda: not app.is_running)
    run(go())


def test_ctrl_c_stops_a_running_answer_and_does_not_quit():
    async def go():
        async with running(hold_turn=True) as (app, pilot, fake, handle):
            await say(pilot, "long")
            await until(pilot, lambda: fake.busy)
            await pilot.press("ctrl+c")
            await until(pilot, lambda: fake.cancels >= 1)
            await until(pilot, lambda: app.query(InterruptMessage))
            assert app.is_running
    run(go())


def test_ctrl_c_copies_a_selection_and_then_counts_towards_quit(copied):
    async def go():
        async with running(answer="Twenty days of leave.") as (
                app, pilot, fake, handle):
            await say(pilot, "q")
            await until(pilot, lambda: app.query(AssistantMessage))
            await pilot.pause(0.3)
            app.screen.text_select_all()          # as a drag with the mouse
            assert "Twenty days of leave." in app.screen.get_selected_text()
            await pilot.press("ctrl+c")
            await until(pilot, lambda: copied)
            assert "Twenty days of leave." in copied[-1]
            assert not app.screen.get_selected_text()    # cleared by the copy
            assert app.is_running and fake.cancels == 0
            await pilot.press("ctrl+c")           # nothing selected now: the
            await pilot.pause(0.2)                # first press of two
            assert app.is_running
            await pilot.press("ctrl+c")
            await until(pilot, lambda: not app.is_running)
    run(go())


def test_ctrl_v_and_super_v_paste_text_from_os_clipboard(monkeypatch):
    """Ctrl+V and Cmd/Super+V paste OS clipboard text into the input on every
    platform instead of failing with a missing-image warning on macOS."""
    import pyperclip
    from ovat.tui.vibe.cli.textual_ui.widgets.chat_input import paste_image

    monkeypatch.setattr(clipboard, "_is_ssh_session", lambda: False)
    monkeypatch.setattr(pyperclip, "paste", lambda: "pasted from os")
    monkeypatch.setattr(paste_image, "read_clipboard_image", lambda: None)

    async def go():
        async with running() as (app, pilot, fake, handle):
            inp = app.query_one("#input-body")
            inp.focus()
            await until(pilot, lambda: inp.input_widget is not None
                        and app.focused is inp.input_widget)
            await pilot.press("ctrl+v")
            await until(pilot, lambda: inp.value == "pasted from os")
            inp.value = ""
            await pilot.press("super+v")
            await until(pilot, lambda: inp.value == "pasted from os")
    run(go())


def test_ctrl_c_inside_input_syncs_app_and_os_clipboard(copied):
    """Selecting text inside the prompt input and pressing Ctrl+C updates both
    Textual's internal clipboard and clipboard.copy_to_clipboard."""
    async def go():
        async with running() as (app, pilot, fake, handle):
            inp = app.query_one("#input-body")
            inp.focus()
            await until(pilot, lambda: inp.input_widget is not None
                        and app.focused is inp.input_widget)
            inp.value = "input selection"
            inp.input_widget.select_all()
            await pilot.press("ctrl+c")
            await until(pilot, lambda: "input selection" in copied)
            assert app.clipboard == "input selection"
    run(go())


def test_unverified_copy_notice_is_concise_and_ctrl_v_pastes_it(monkeypatch):
    """When native OS clipboard verification is unavailable (e.g. SSH), the
    notice stays concise without Shift hints and Ctrl+V still pastes it."""
    from ovat.tui.vibe.cli.textual_ui.widgets.chat_input import paste_image

    monkeypatch.setattr(clipboard, "_is_ssh_session", lambda: True)
    monkeypatch.setattr(clipboard, "copy_to_clipboard", lambda text: False)
    monkeypatch.setattr(paste_image, "read_clipboard_image", lambda: None)

    async def go():
        async with running(answer="SSH copy answer.") as (
                app, pilot, fake, handle):
            await say(pilot, "q")
            await until(pilot, lambda: app.query(AssistantMessage)
                        and not app._is_busy())
            app.screen.text_select_all()
            await pilot.press("ctrl+c")
            await until(pilot, lambda: "SSH copy answer." in app.clipboard)
            notice = str(app._inline_notice.render())
            assert "hold shift" not in notice.lower()
            inp = app.query_one("#input-body")
            inp.focus()
            await until(pilot, lambda: inp.input_widget is not None
                        and app.focused is inp.input_widget)
            await pilot.press("ctrl+v")
            await until(pilot, lambda: "SSH copy answer." in inp.value)
    run(go())


def test_ctrl_enter_steers_a_waiting_prompt_into_the_running_turn():
    """A prompt typed while the agent works waits in the queue. Ctrl+Enter
    (or Enter on an empty prompt) hands it to the running turn instead of
    waiting for the next one."""
    async def go():
        async with running(hold_turn=True) as (app, pilot, fake, handle):
            await say(pilot, "first")
            await until(pilot, lambda: fake.busy)
            await say(pilot, "second")                  # waits in the queue
            await until(pilot, lambda: "second" in screen_text(app))
            await pilot.press("ctrl+enter")
            await until(pilot, lambda: fake.steered == ["second"])
            assert not app.query(ErrorMessage)
            fake.turn_gate.set()
            await until(pilot, lambda: not fake.busy)
            # it joined the first turn; it was not asked as a turn of its own
            assert fake.asked == ["first"]
            await until(pilot, lambda: "second" in screen_text(app))
    run(go())


def test_prompts_typed_while_busy_each_get_their_own_turn():
    """They were folded into one turn: two questions, one answer. And a
    waiting `@name task` behind another prompt no longer began the text, so
    it went to the main model instead of that subagent."""
    async def go():
        async with running(hold_turn=True) as (app, pilot, fake, handle):
            await say(pilot, "first")
            await until(pilot, lambda: fake.busy)
            await say(pilot, "second")
            await say(pilot, "@researcher find it")
            await say(pilot, "third")
            await until(pilot, lambda: "third" in screen_text(app))
            assert fake.asked == ["first"]
            fake.turn_gate.set()
            await until(pilot, lambda: "third" in fake.asked
                        and not app._is_busy())
            assert [a for a in fake.asked if a in ("first", "second", "third")
                    ] == ["first", "second", "third"]
            assert fake.subagent_calls == [("researcher", "find it")]
            assert not app._queue and app._queue.header is None
            # every prompt is a message of its own, so rewind can reach it
            ids = [w.history_entry_id for w in app.query(UserMessage)]
            assert len(set(ids)) == 4 and None not in ids
    run(go())


def waiting_line(app) -> str:
    from ovat.tui.waiting import WaitingLine
    line = app.query_one(WaitingLine)
    return str(line.render()) if line.display else ""


def test_a_command_typed_while_busy_runs_when_the_answer_is_done():
    """It was refused: "Slash commands cannot be queued"."""
    async def go():
        async with running(hold_turn=True) as (app, pilot, fake, handle):
            await say(pilot, "first")
            await until(pilot, lambda: fake.busy)
            await say(pilot, "/engine react")
            await until(pilot, lambda: "/engine react" in waiting_line(app))
            assert not app._notifications and not any(fake.engines)
            fake.turn_gate.set()
            await until(pilot, lambda: fake.engines[-1] == "react")
            assert waiting_line(app) == ""
    run(go())


def test_what_is_typed_after_a_waiting_command_keeps_its_place():
    """/new and then a question: asked first, the question's answer would be
    thrown away by the /new that came before it."""
    async def go():
        async with running(hold_turn=True) as (app, pilot, fake, handle):
            await say(pilot, "first")
            await until(pilot, lambda: fake.busy)
            await say(pilot, "second")            # the server's queue
            await say(pilot, "/new")
            await say(pilot, "third")
            await until(pilot, lambda: "+1 more" in waiting_line(app))
            assert "/new" in waiting_line(app)
            fake.turn_gate.set()
            await until(pilot, lambda: fake.asked == [
                "first", "second", "third"] and not app._is_busy())
            # what /new cleared is gone, and the question after it stayed
            await until(pilot, lambda: [
                w._content for w in app.query(UserMessage)] == [
                    "clear", "third"])
    run(go())


@pytest.mark.parametrize("then", ["second", "/compact", "waiting /compact"])
def test_what_is_sent_before_the_answer_is_drawn_goes_under_it(then):
    """The turn is over, its answer is not on screen yet (a slow machine). A
    question sent right then was shown above the answer to the last one."""
    from ovat.tui.vibe.cli.textual_ui.widgets.compact import CompactMessage

    async def go():
        async with running(hold_turn=True) as (app, pilot, fake, handle):
            handle_event = app._handle_turn_event

            async def slowly(event):
                await asyncio.sleep(0.15)
                return await handle_event(event)
            app._handle_turn_event = slowly
            enqueue = app._queue._ports.enqueue_turn

            async def slow_reply(*args, **kwargs):
                item = await enqueue(*args, **kwargs)
                await asyncio.sleep(0.05)     # its turn has started by now
                return item
            app._queue._ports = dataclasses.replace(
                app._queue._ports, enqueue_turn=slow_reply)
            await say(pilot, "first")
            await until(pilot, lambda: fake.busy)
            if then.startswith("waiting"):
                await say(pilot, then.split()[1])
                await until(pilot, lambda: "/compact" in waiting_line(app))
            else:
                await type_text(pilot, then)
            fake.turn_gate.set()
            await until(pilot, lambda: len(app.app_server.history) > 1
                        and not app.app_server.turn_active)
            assert not app.query(AssistantMessage)       # not drawn yet
            if not then.startswith("waiting"):
                await pilot.press("enter")
            new = CompactMessage if "compact" in then else UserMessage
            count = 1 if "compact" in then else 2
            await until(pilot, lambda: len(app.query(new)) == count
                        and app.query(AssistantMessage)
                        and not app._is_busy(), 20)
            shown = list(app._messages_area.children)
            answer = shown.index(app.query(AssistantMessage).first())
            assert shown.index(app.query(new).last()) > answer
    run(go())


def test_a_shell_command_waits_too():
    async def go():
        async with running(hold_turn=True) as (app, pilot, fake, handle):
            await say(pilot, "first")
            await until(pilot, lambda: fake.busy)
            await say(pilot, "!echo later")
            await until(pilot, lambda: "!echo later" in waiting_line(app))
            fake.turn_gate.set()
            await until(pilot, lambda: waiting_line(app) == ""
                        and "echo later" in screen_text(app))
    run(go())


def test_a_prompt_typed_while_compact_runs_is_asked_after_it():
    """It went to the agent at once, which refused it, and it was lost."""
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "first")
            await until(pilot, lambda: fake.asked == ["first"]
                        and not app._is_busy())
            fake.compact_gate.clear()
            await say(pilot, "/compact")
            await until(pilot, fake.compacting.is_set)
            await say(pilot, "second")
            await until(pilot, lambda: "second" in waiting_line(app))
            assert fake.asked == ["first"]
            fake.compact_gate.set()
            await until(pilot, lambda: fake.asked == ["first", "second"]
                        and not app._is_busy())
            assert fake.compacts == [""] and waiting_line(app) == ""
            assert not app.query(ErrorMessage), [
                e._error for e in app.query(ErrorMessage)]
    run(go())


def test_esc_really_stops_a_compaction():
    """The app said "interrupted" while the memory was rewritten anyway."""
    from ovat.tui.vibe.cli.textual_ui.widgets.compact import CompactMessage

    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "first")
            await until(pilot, lambda: fake.asked == ["first"]
                        and not app._is_busy())
            before = fake.memory()
            fake.compact_gate.clear()
            await say(pilot, "/compact")
            await until(pilot, fake.compacting.is_set)
            await say(pilot, "second")
            await pilot.press("escape")
            await until(pilot, lambda: "interrupted" in app.query_one(
                CompactMessage).get_content() and not app._is_busy())
            fake.compact_gate.set()
            await until(pilot, lambda: "Enter runs it" in waiting_line(app))
            assert fake.compacts == [] and fake.memory() == before
            await pilot.press("enter")          # what waited is still there
            await until(pilot, lambda: fake.asked == ["first", "second"])
    run(go())


def test_after_esc_a_waiting_command_is_held_and_ctrl_c_drops_it():
    async def go():
        async with running(hold_turn=True) as (app, pilot, fake, handle):
            await say(pilot, "first")
            await until(pilot, lambda: fake.busy)
            await say(pilot, "/engine react")
            await say(pilot, "/engine llamaindex")
            await until(pilot, lambda: "+1 more" in waiting_line(app))
            await pilot.press("escape")
            await until(pilot, lambda: "Enter runs it" in waiting_line(app)
                        and not app._is_busy())
            await pilot.pause(0.5)
            assert not any(fake.engines)
            await pilot.press("ctrl+c")                  # drops the last one
            await until(pilot, lambda: "more" not in waiting_line(app))
            await pilot.press("enter")
            await until(pilot, lambda: fake.engines[-1] == "react")
            await pilot.pause(0.5)
            assert fake.engines[-1] == "react" and app.is_running
    run(go())


def test_ctrl_enter_takes_the_oldest_waiting_prompt_and_leaves_the_rest():
    async def go():
        async with running(hold_turn=True) as (app, pilot, fake, handle):
            await say(pilot, "first")
            await until(pilot, lambda: fake.busy)
            await say(pilot, "second")
            await say(pilot, "third")
            await until(pilot, lambda: len(app._queue) == 2)
            await pilot.press("ctrl+enter")
            await until(pilot, lambda: fake.steered == ["second"])
            await until(pilot, lambda: len(app._queue) == 1)
            fake.turn_gate.set()
            await until(pilot, lambda: fake.asked == ["first", "third"])
    run(go())


def test_ctrl_c_takes_back_only_the_last_waiting_prompt():
    async def go():
        async with running(hold_turn=True) as (app, pilot, fake, handle):
            await say(pilot, "first")
            await until(pilot, lambda: fake.busy)
            await say(pilot, "second")
            await say(pilot, "third")
            await until(pilot, lambda: len(app._queue) == 2
                        and app._queue.has_removable)
            assert await app._queue.pop_last()
            fake.turn_gate.set()
            await until(pilot, lambda: fake.asked == ["first", "second"])
            await pilot.pause(0.3)
            assert fake.asked == ["first", "second"]
    run(go())


def test_after_esc_the_waiting_prompts_are_held_until_enter():
    async def go():
        async with running(hold_turn=True) as (app, pilot, fake, handle):
            await say(pilot, "first")
            await until(pilot, lambda: fake.busy)
            await say(pilot, "second")
            await say(pilot, "third")
            await until(pilot, lambda: len(app._queue) == 2)
            await pilot.press("escape")
            await until(pilot, lambda: app._queue.paused)
            assert fake.asked == ["first"]
            fake.turn_gate.set()
            await pilot.press("enter")
            await until(pilot, lambda: fake.asked == ["first", "second",
                                                      "third"])
    run(go())


def test_ctrl_enter_on_a_framework_engine_says_why_and_the_prompt_still_runs():
    async def go():
        async with running(hold_turn=True, native=False) as (
                app, pilot, fake, handle):
            await say(pilot, "first")
            await until(pilot, lambda: fake.busy)
            await say(pilot, "second")
            await until(pilot, lambda: "second" in screen_text(app))
            await pilot.press("ctrl+enter")
            await until(pilot, lambda: "native engine" in screen_text(app))
            fake.turn_gate.set()
            await until(pilot, lambda: fake.asked == ["first", "second"])
    run(go())


def test_ctrl_backslash_toggles_the_debug_console():
    """Ctrl+Backslash toggles the DebugConsole overlay and loads server logs."""
    from ovat.tui.vibe.cli.textual_ui.widgets.debug_console import DebugConsole

    async def go():
        async with running() as (app, pilot, fake, handle):
            await pilot.press("ctrl+backslash")
            await until(pilot, lambda: bool(app.query(DebugConsole)))
            assert app.query(DebugConsole) and not app.query(ErrorMessage)
            await pilot.press("ctrl+backslash")
            await until(pilot, lambda: not app.query(DebugConsole))
            assert not app.query(DebugConsole) and not app.query(ErrorMessage)
    run(go())


def test_esc_esc_rewinds_to_a_message_and_puts_it_back_in_the_prompt(
        monkeypatch):
    from ovat.tui.vibe.cli.textual_ui import app as vibe_app
    from ovat.tui.vibe.cli.textual_ui.widgets.rewind_app import RewindApp
    # "Esc Esc" is two presses within a fraction of a second; a slow runner
    # cannot be trusted to be that quick, so the window is made wide.
    monkeypatch.setattr(vibe_app, "DOUBLE_ESC_DELAY", 30.0)

    async def go():
        async with running() as (app, pilot, fake, handle):
            for i, text in enumerate(("first", "second")):
                await say(pilot, text)
                await until(pilot, lambda: len(app.query(AssistantMessage))
                            == i + 1)
                await until(pilot, lambda: not app._is_busy())
            await pilot.press("escape")
            await pilot.press("escape")
            await until(pilot, lambda: app.query(RewindApp))
            # the last message is picked; "edit only" (OVAT restores no
            # files), then "keep in current session"
            await pilot.press("1")
            await pilot.press("1")
            await until(pilot, lambda: not app._rewind_mode
                        and len(app.query(UserMessage)) == 1)
            assert app.query_one(ChatInputContainer).value == "second"
            assert [m["content"] for m in fake.remembered.messages
                    if m["role"] == "user"] == ["first"]
            assert not app.query(ErrorMessage)
    run(go())


def test_esc_closes_the_rewind_panel_and_the_prompt_works_again(monkeypatch):
    """Esc walked back to older messages instead, for ever: whoever opened
    the panel by accident could not get out of it, and what they typed next
    went into the panel."""
    from ovat.tui.vibe.cli.textual_ui import app as vibe_app
    from ovat.tui.vibe.cli.textual_ui.widgets.rewind_app import RewindApp
    monkeypatch.setattr(vibe_app, "DOUBLE_ESC_DELAY", 30.0)

    async def go():
        async with running() as (app, pilot, fake, handle):
            for i, text in enumerate(("first", "second")):
                await say(pilot, text)
                await until(pilot, lambda: len(app.query(AssistantMessage))
                            == i + 1 and not app._is_busy())
            await pilot.press("escape")
            await pilot.press("escape")
            await until(pilot, lambda: app.query(RewindApp))
            await pilot.press("escape")
            await until(pilot, lambda: not app.query(RewindApp)
                        and app.query(ChatInputContainer))
            assert not app._rewind_mode
            assert len(app.query(UserMessage)) == 2       # nothing was cut
            await say(pilot, "third")
            await until(pilot, lambda: fake.asked[-1] == "third")
    run(go())


def test_compact_summarizes_the_memory_and_marks_the_transcript():
    from ovat.tui.vibe.cli.textual_ui.widgets.compact import CompactMessage

    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "first")
            await until(pilot, lambda: len(app.query(AssistantMessage)) == 1
                        and not app._is_busy())
            await say(pilot, "/compact keep the numbers")
            await until(pilot, lambda: app.query(CompactMessage)
                        and "Compaction completed."
                        in app.query_one(CompactMessage).get_content())
            assert fake.compacts == ["keep the numbers"]
            assert [e.kind for e in app.app_server.history
                    if e.type == "checkpoint"] == ["compaction"]
            # system, summary, ack, and the last question with its answer
            assert len(fake.memory()) == 5
            assert not app.query(ErrorMessage), [
                e._error for e in app.query(ErrorMessage)]
            # and the next question goes on from the summary
            await say(pilot, "second")
            await until(pilot, lambda: fake.asked == ["first", "second"]
                        and not app._is_busy())
            assert not app.query(ErrorMessage), [
                e._error for e in app.query(ErrorMessage)]
    run(go())


def test_model_picker_switches_the_model_and_the_conversation_is_kept(tmp_path):
    from ovat.tui.vibe.cli.textual_ui.widgets.model_picker import \
        ModelPickerApp

    async def go():
        async with running(workflow=_wf(tmp_path)) as (app, pilot, fake, handle):
            await say(pilot, "first")
            await until(pilot, lambda: fake.asked == ["first"]
                        and not app._is_busy())
            await say(pilot, "/model")
            await until(pilot, lambda: app.query(ModelPickerApp))
            # rows: Default, then the models in the order the server lists
            await pilot.press("down", "down", "enter")
            await until(pilot, lambda: fake.picks == [(None, None)])
            await until(pilot, lambda: "Qwen3-8B-int4-ov" in facts(app))
            await until(pilot, lambda: "Qwen3-8B-int4-ov" in banner_text(app))
            assert not app.query(ErrorMessage), [
                e._error for e in app.query(ErrorMessage)]
            # the model remembers the first question, and a second one runs
            await say(pilot, "second")
            await until(pilot, lambda: fake.asked == ["first", "second"]
                        and not app._is_busy())
            assert [m["content"] for m in fake.memory()
                    if m["role"] == "user"] == ["first", "second"]
    run(go())


def test_model_picker_default_row_goes_back_to_the_workflows_model(tmp_path):
    from ovat.tui.vibe.cli.textual_ui.widgets.model_picker import \
        ModelPickerApp

    async def go():
        async with running(workflow=_wf(tmp_path)) as (app, pilot, fake, handle):
            await fake_pick(app, pilot, ["down", "down", "enter"])
            await until(pilot, lambda: "Qwen3-8B-int4-ov" in facts(app))
            await say(pilot, "/model")
            await until(pilot, lambda: app.query(ModelPickerApp))
            await pilot.press("home", "enter")           # the Default row
            await until(pilot, lambda: fake.picks[-1] == (None, None))
            await until(pilot, lambda: "Qwen3-8B-int4-ov" in facts(app))
    run(go())


async def fake_pick(app, pilot, keys):
    await say(pilot, "/model")
    await until(pilot, lambda: app.query("#modelpicker-app"))
    await pilot.press(*keys)


def test_thinking_picker_switches_thinking_and_the_bar_says_so(tmp_path):
    from ovat.tui.vibe.cli.textual_ui.widgets.thinking_picker import \
        ThinkingPickerApp

    async def go():
        async with running(workflow=_wf(tmp_path)) as (app, pilot, fake, handle):
            await say(pilot, "first")
            await until(pilot, lambda: fake.asked == ["first"]
                        and not app._is_busy())
            await say(pilot, "/thinking")
            await until(pilot, lambda: app.query(ThinkingPickerApp))
            await pilot.press("down", "enter")          # off -> high
            await until(pilot, lambda: fake.picks == [(None, None)])
            await until(pilot, lambda: "thinking" in facts(app))
            assert [m["content"] for m in fake.memory()
                    if m["role"] == "user"] == ["first"]
            assert not app.query(ErrorMessage)
    run(go())


def test_reload_says_it_is_done_and_builds_nothing_when_the_file_is_the_same():
    from ovat.tui.vibe.cli.textual_ui.widgets.reload_message import \
        ReloadConfigMessage

    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "/reload")
            await until(pilot, lambda: app.query(ReloadConfigMessage))
            await pilot.pause(0.3)
            assert not app.query(ErrorMessage)
            assert fake.picks == []
    run(go())


def test_saved_conversations_rename_branch_log_and_resume_from_the_app(
        saved_sessions):
    from ovat.tui.vibe.cli.textual_ui.widgets.branch_created_message import \
        BranchCreatedMessage
    from ovat.tui.vibe.cli.textual_ui.widgets.session_picker import \
        SessionPickerApp

    def user_texts(app):
        return [w._content for w in app.query(UserMessage)]

    # (slow on a busy Windows runner: one 8 s wait timed out under -n 4)
    async def go():
        async with running(size=(120, 40)) as (app, pilot, fake, handle):
            await say(pilot, "first chat")
            await until(pilot, timeout=30, check=lambda: app.query(AssistantMessage))
            await until(pilot, timeout=30, check=lambda: not app._is_busy())
            first = app.app_server.session_id
            await say(pilot, "/rename Leave policy")
            await until(pilot, timeout=30, check=lambda: (saved_sessions.load(first) or {})
                        .get("title") == "Leave policy")
            await until(pilot, timeout=30, check=lambda: not app._is_busy())
            await say(pilot, "/log")
            # The folder is checked in the message, not on screen: on Windows
            # CI it never showed up in the screen text, however long the test
            # waited (cause not verified; a long temp path wrapping mid-name
            # is the likely one, it did not reproduce on macOS).
            await until(pilot, timeout=30, check=lambda: any(
                str(saved_sessions.folder) in m._content
                for m in app.query(UserCommandMessage)))
            assert "Current Log Directory" in screen_text(app)
            await say(pilot, "/branch")
            await until(pilot, timeout=30, check=lambda: app.query(BranchCreatedMessage))
            assert len(saved_sessions.list()) == 2
            await say(pilot, "/new")
            await until(pilot, timeout=30, check=lambda: app.app_server.session_id != first)
            await say(pilot, "second chat")
            # (/new leaves its own "clear" line above it)
            await until(pilot, timeout=30, check=lambda: user_texts(app)[-1:] == ["second chat"]
                        and not app._is_busy())
            await say(pilot, "/resume")
            await until(pilot, timeout=30, check=lambda: app.query(SessionPickerApp))
            picker = app.query_one(SessionPickerApp)
            options = picker.query_one("OptionList")
            # this chat, the branch and "Leave policy". The branch and its
            # source are saved in the same instant, so pick by id, not place
            await until(pilot, timeout=30, check=lambda: options.option_count == 3)
            options.highlighted = options.get_option_index(first)
            await pilot.press("enter")
            await until(pilot, timeout=30, check=lambda: app.app_server.session_id == first)
            await until(pilot, timeout=30, check=lambda: user_texts(app) == ["first chat"])
            assert [m["content"] for m in fake.remembered.messages
                    if m["role"] == "user"] == ["first chat"]
            assert not app.query(ErrorMessage)
    run(go())


# ---- the screen ------------------------------------------------------------------

def test_the_prompt_stays_on_screen_at_80x24_even_with_a_long_conversation():
    async def go():
        async with running(size=(80, 24)) as (app, pilot, fake, handle):
            area = app.query_one(ChatInputContainer).input_widget
            assert 0 <= area.region.y < 24 and area.region.height >= 1
            for i in range(4):
                await say(pilot, f"question {i}")
                await until(pilot, lambda: len(app.query(AssistantMessage))
                            == i + 1)
            area = app.query_one(ChatInputContainer).input_widget
            assert 0 <= area.region.y < 24 and area.region.height >= 1
            assert app.screen.size.height == 24
            assert_no_foreign_brand(app)
    run(go())


def test_page_keys_move_the_conversation_and_the_end_follows_again():
    """A long conversation could only be read back with the mouse wheel or
    five lines at a time."""
    async def go():
        async with running(size=(80, 24)) as (app, pilot, fake, handle):
            for i in range(8):
                await say(pilot, f"question {i}")
                await until(pilot, lambda: len(app.query(AssistantMessage))
                            == i + 1)
            chat = app._chat_widget
            await until(pilot, lambda: chat.max_scroll_y > 30
                        and chat.is_at_bottom and not app._is_busy())
            await pilot.pause(0.3)        # the last answer's own scroll
            await pilot.press("pageup")
            await until(pilot, lambda: 0 < chat.max_scroll_y - chat.scroll_y
                        <= 24)
            one_up = chat.scroll_y
            await pilot.press("pageup")
            await until(pilot, lambda: chat.scroll_y < one_up)
            await pilot.press("pagedown")
            await until(pilot, lambda: chat.scroll_y == one_up)
            await pilot.press("ctrl+home")
            await until(pilot, lambda: chat.scroll_y == 0)
            await pilot.press("ctrl+end")
            await until(pilot, lambda: chat.is_at_bottom)
            # and new text is followed again
            await say(pilot, "one more")
            await until(pilot, lambda: len(app.query(AssistantMessage)) == 9)
            await until(pilot, lambda: chat.scroll_y >= chat.max_scroll_y - 1)
    run(go())


def test_page_keys_stay_with_an_open_command_list():
    async def go():
        async with running(size=(80, 24)) as (app, pilot, fake, handle):
            await type_text(pilot, "/")
            await until(pilot, lambda: any(
                p.display for p in app.query(CompletionPopup)))
            assert app.check_action("page_chat", (-1,)) is False
    run(go())


def test_the_bottom_bar_fits_at_80_columns():
    async def go():
        async with running(size=(80, 24)) as (app, pilot, fake, handle):
            bar = app.query_one("#bottom-bar")
            assert bar.region.right <= 80
            assert app.query_one("#agent-facts").region.right <= 80
    run(go())


def test_there_are_no_tooltips():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "/help")
            await pilot.pause(0.3)
            assert all(w.tooltip is None for w in app.screen.walk_children())
    run(go())


def test_the_bar_shows_a_live_hardware_reading_without_inventing_one():
    class Monitor:
        closed = False

        def sample(self):
            return {"cpu": 23.4, "ram": 61.0}

        def close(self):
            self.closed = True
    monitor = Monitor()

    async def go():
        async with running(size=(160, 30), hardware=monitor) as (
                app, pilot, fake, handle):
            await until(pilot, lambda: "CPU 23%" in facts(app), timeout=8)
            assert "RAM 61%" in facts(app) and "NPU" not in facts(app)
    run(go())
    assert monitor.closed


def test_the_banner_mark_animates_then_rests():
    from ovat.tui.widgets.braille import ChipMark, frames

    async def go():
        async with running(animate=True) as (app, pilot, fake, handle):
            mark = app.query_one(ChipMark)
            await until(pilot, lambda: mark._index >= len(frames()) - 1)
            await say(pilot, "q")                  # the first message freezes it
            await until(pilot, lambda: app.query(AssistantMessage))
    run(go())


# ---- shutting down ---------------------------------------------------------------

def _leftover_threads():
    return [t.name for t in threading.enumerate()
            if t.name.startswith(("ovat-", "fake-session")) and t.is_alive()]


def test_closing_leaves_no_task_or_thread_running():
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "q")
            await until(pilot, lambda: app.query(AssistantMessage))
            await say(pilot, "/quit")
            await until(pilot, lambda: not app.is_running)
            await asyncio.wait_for(app.shutdown_cleanup(), 10)
            await asyncio.wait_for(handle.close(), 10)
            assert fake.closed and not handle.running
        for _ in range(100):
            if not _leftover_threads():
                break
            await asyncio.sleep(0.05)
        assert _leftover_threads() == []
    run(go())


# ---- the command table ------------------------------------------------------------

def test_every_ovat_command_is_in_the_new_apps_registry():
    from ovat.tui.agent_commands import OvatCommandRegistry
    registry = OvatCommandRegistry()
    for c in ovat_commands.COMMANDS:
        for word in (c.name, *(a for a in c.aliases if a.isalnum())):
            assert registry.parse_command(f"/{word}") is not None, word
    app_methods = dir(OvatAgentApp)
    for command in registry.commands.values():
        assert command.handler in app_methods, command.handler


def test_the_registry_keeps_a_vibe_command_only_when_the_server_serves_it():
    """The kept commands are DERIVED from the server's route table: for every
    one of the copied client's commands, the methods its handler calls must all
    be routes, or the command is not in the registry. Nothing here is a
    hand-kept list of removed commands, so it cannot drift from the server."""
    import platform
    from ovat.tui.agent_commands import (CAPABILITY, CLIENT_COMMAND_NEEDS,
                                         OvatCommandRegistry)
    from ovat.tui.server.methods import all_routes
    from ovat.tui.vibe.app_server.protocol import SERVER_METHODS
    from ovat.tui.vibe.cli.commands import CommandRegistry
    from ovat.tui.vibe.cli.constants import CLIPBOARD_IMAGE_PASTE_SUPPORTED_SYSTEM
    routes = set(all_routes().names())
    registry = OvatCommandRegistry()
    client_cmds = set(CommandRegistry().commands) | set(
        CommandRegistry(excluded_commands=[])._build_commands())
    # a command added by the client must be classified before it can be offered
    assert set(CLIENT_COMMAND_NEEDS) == client_cmds
    for name, needs in CLIENT_COMMAND_NEEDS.items():
        for method in needs:
            assert method.startswith(CAPABILITY) or method in SERVER_METHODS, (
                f"{name}: {method} is not a method of the protocol")
    paste_supported = platform.system() == CLIPBOARD_IMAGE_PASTE_SUPPORTED_SYSTEM
    for name in client_cmds:
        works = all(m in routes for m in CLIENT_COMMAND_NEEDS[name])
        skip_platform = name == "paste-image" and not paste_supported
        assert (name in registry.commands) == (works and not skip_platform), name
    # and the other way: nothing offered needs a method the server lacks
    for name in set(registry.commands) & client_cmds:
        assert all(m in routes for m in CLIENT_COMMAND_NEEDS[name]), name
    # what that comes to today (it grows when the server learns a method)
    expected = {
        "help", "clear", "copy", "exit", "status", "theme", "resume",
        "rewind", "rename", "branch", "log", "compact", "model", "thinking",
        "reload", "config", "mcp", "voice", "todo", "debug", "loop"}
    if paste_supported:
        expected.add("paste-image")
    assert set(registry.commands) & client_cmds == expected


def test_a_removed_command_would_only_have_ended_in_not_supported():
    """The server answers every unrouted method with a readable error, so a
    removed command is one whose handler would hit it."""
    import platform
    from ovat.tui.agent_commands import (CLIENT_COMMAND_NEEDS,
                                         OvatCommandRegistry)
    from ovat.tui.server.methods import all_routes
    from ovat.tui.vibe.cli.constants import CLIPBOARD_IMAGE_PASTE_SUPPORTED_SYSTEM
    routes = set(all_routes().names())
    for name in CLIENT_COMMAND_NEEDS:
        if (name == "paste-image"
                and platform.system() != CLIPBOARD_IMAGE_PASTE_SUPPORTED_SYSTEM):
            continue
        if name not in OvatCommandRegistry().commands:
            assert any(m not in routes for m in CLIENT_COMMAND_NEEDS[name]), name


def test_ovat_agent_ui_picks_the_app():
    from ovat import tui
    from ovat.tui import agent_app
    assert tui.runner() is agent_app.run


def test_run_agent_closes_the_session_then_the_server(monkeypatch):
    """Shutting down closes the client session first, then stops the server
    task and closes the underlying agent."""
    from ovat.tui import agent_app
    made = []

    def factory(workflow, sink, cwd=None):
        fake = AppFake(workflow, sink, cwd)
        made.append(fake)
        return fake

    async def headless(app):
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: "GPU" in facts(app))
        await app.shutdown_cleanup()

    monkeypatch.setattr(agent_app, "_run_app_with_cleanup", headless)

    async def go():
        await agent_app.run_agent("w.yml", cwd=CWD, session_factory=factory)
        assert made[0].closed
        for _ in range(100):
            if not _leftover_threads():
                break
            await asyncio.sleep(0.05)
        assert _leftover_threads() == []
    run(go())


class _Engine:
    """A built agent, as ovat.agent.factory makes one."""

    def __init__(self):
        from ovat.agent.events import EventBus, observed
        self.events = EventBus()
        self.tools = {"search_docs": {"kind": "builtin",
                                      "permission": "allow"}}
        self._tool = observed("search_docs", lambda query: "x", self.events)
        self.session = Session(system_prompt="be brief")

    def run(self, text):
        self._tool(query=text)
        self.last_trace = {"engine": "native", "turns": [],
                           "context_tokens": 15, "totals": {
            "prompt_tokens": 10, "completion_tokens": 5, "tool_calls": 1}}
        return "Twenty days."


def _real_session(workflow, sink, cwd=None):
    from ovat.config.workflow import WorkflowConfig
    return s.AgentSession(
        workflow, sink, cwd=cwd,
        load=lambda path: WorkflowConfig(model={"name": "m/Qwen3.5-4B-ov"}),
        build=lambda config: _Engine(), close=lambda agent: None)


def test_the_app_runs_on_the_real_agent_session_too():
    """The same app, server and client over ovat.agentic.session.AgentSession
    itself (only the model and the tools behind it are stand-ins), so the
    attributes the app reads off the session are the real ones."""
    async def go():
        async with running(session_factory=_real_session,
                           ready="Qwen3.5-4B-ov") as (
                app, pilot, session, handle):
            assert "native" in facts(app) and "w.yml" in banner_text(app)
            await say(pilot, "How many days?")
            await until(pilot, lambda: app.query(AssistantMessage))
            assert app.query(ToolGroup)
            assert "Twenty days." in app.query_one(
                AssistantMessage).get_content()
            await until(pilot, lambda: "context 15 tokens" in facts(app))
            await say(pilot, "/tools")
            await until(pilot, lambda: "search_docs" in screen_text(app))
            await say(pilot, "/engine react")
            await until(pilot, lambda: "react" in facts(app))
            assert session.config.agent.type == "react"
            await say(pilot, "/yolo")
            await until(pilot, lambda: session.broker.auto_approve)
            await say(pilot, "/new")
            await until(pilot, lambda: "New conversation started"
                        in screen_text(app))
            await until(pilot, lambda: handle.ready)
            await say(pilot, "again")
            await until(pilot, lambda: len(app.query(AssistantMessage)) == 1
                        and "again" in [w._content
                                        for w in app.query(UserMessage)])
    run(go())


def test_the_copied_app_builds_its_banner_through_a_hook_and_ovat_swaps_it():
    from ovat.tui.agent_app import AgentBanner
    from ovat.tui.vibe.cli.textual_ui.app import VibeApp
    from ovat.tui.vibe.cli.textual_ui.widgets.banner.banner import \
        Banner as VibeBanner
    assert VibeApp._banner_factory is VibeBanner

    async def go():
        async with running() as (app, pilot, fake, handle):
            assert isinstance(app._banner, AgentBanner)
            # (a CSS type query cannot tell the two classes called Banner apart)
            assert not any(isinstance(w, VibeBanner) for w in app.query("*"))
    run(go())


def test_the_copied_app_reports_errors_to_no_service():
    """Guard against external telemetry/crash SDK imports (e.g. Sentry)
    re-entering the vendored frontend."""
    from pathlib import Path
    vibe = Path(__file__).parents[1] / "ovat" / "tui" / "vibe"
    offenders = [str(f.relative_to(vibe)) for f in vibe.rglob("*.py")
                 if "sentry" in f.read_text(encoding="utf-8").lower()]
    assert offenders == []


def test_streamed_reasoning_and_answer_deltas_grow_in_the_transcript():
    async def go():
        async with running(
                tool=False,
                reasoning_deltas=("check ", "handbook"),
                answer_deltas=("New hires ", "get 20 ", "days."),
                reasoning="<think>check handbook</think>",
                answer="New hires get 20 days.") as (app, pilot, fake, handle):
            await say(pilot, "How many days?")
            await until(pilot, lambda: app.query(AssistantMessage)
                        and "New hires get 20 days."
                        in app.query_one(AssistantMessage).get_content())
            assert len(app.query(AssistantMessage)) == 1
            assert len(app.query(ReasoningMessage)) == 1
            assert "check handbook" in app.query_one(
                ReasoningMessage)._content
    run(go())


def test_context_window_shows_percentage_in_the_bottom_bar():
    async def go():
        async with running(context_window=1000) as (app, pilot, fake, handle):
            await say(pilot, "How many days?")
            # 120 of 1000: what the last call read and wrote
            await until(pilot, lambda: "12%" in screen_text(app))
    run(go())




# ---- `ovat agent --continue / --resume` ------------------------------------------

def test_ovat_agent_continue_and_resume_on_the_command_line(tmp_path):
    from typer.testing import CliRunner

    from ovat.cli.main import app as cli
    invoke = CliRunner().invoke
    workflow = tmp_path / "w.yml"
    workflow.write_text("model: {}\n")

    result = invoke(cli, ["agent", str(workflow), "--continue",
                          "--resume", "abc"])
    assert result.exit_code == 1 and "not both" in result.output

    # nothing saved: one readable line, no traceback
    result = invoke(cli, ["agent", str(workflow), "--resume", "nope"])
    assert result.exit_code == 1, result.output
    assert "No saved session nope" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("cancelled", [False, True])
def test_ask_user_shows_the_question_and_answers_or_cancels(cancelled):
    from ovat.tui.vibe.cli.textual_ui.widgets.question_app import QuestionApp

    async def go():
        async with running(question={"question": "Which database?",
                                      "choices": ["sqlite", "postgres"]}) as (
                app, pilot, fake, handle):
            await say(pilot, "pick one")
            await until(pilot, lambda: app.query(QuestionApp))
            await until(pilot, lambda: "Which database?" in screen_text(app))
            question = app.query_one(QuestionApp)
            await until(pilot, lambda: not question.is_within_grace_period())
            await pilot.press("escape" if cancelled else "enter")
            await until(pilot, lambda: app.query(AssistantMessage))
            assert fake.answered == (None if cancelled else "sqlite")
            await until(pilot, lambda: not app.query(QuestionApp))
    run(go())


def test_config_edits_the_workflow_and_reloads_with_memory_kept(tmp_path):
    from ovat.tui.vibe.cli.textual_ui.screens.config.config_screen import ConfigScreen
    from ovat.config.workflow import load_workflow
    path = _wf(tmp_path)

    async def go():
        async with running(workflow=path) as (app, pilot, fake, handle):
            await say(pilot, "first")
            await until(pilot, lambda: not app._is_busy())
            await say(pilot, "/config")
            await until(pilot, lambda: isinstance(app.screen, ConfigScreen))
            await until(pilot, lambda: app.screen.query("#config-screen-options"))
            await type_text(pilot, "device")
            await pilot.press("enter")
            await until(pilot, lambda: app.screen.query("#config-edit-options"))
            await pilot.press("down", "enter")
            await until(pilot, lambda: load_workflow(path).model.device == "NPU")
            await until(pilot, lambda: isinstance(app.screen, ConfigScreen))
            await pilot.press("escape")
            await until(pilot, lambda: not isinstance(app.screen, ConfigScreen))
            await until(pilot, lambda: fake.picks == [(None, None)])
            assert [m["content"] for m in fake.memory() if m["role"] == "user"] == ["first"]
            assert "# the model" in Path(path).read_text()
    run(go())


def test_the_app_starts_with_the_saved_theme(tmp_path):
    from ovat.agentic import prefs
    prefs.update(str(tmp_path), theme="nord")

    async def go():
        async with running(cwd=str(tmp_path)) as (app, pilot, fake, handle):
            await until(pilot, lambda: app.theme == "nord")
    run(go())


def test_the_voice_notice_describes_how_recording_really_ends():
    """It said 'pause or press Ctrl+R' after recording became 'Ctrl+R again or
    10 seconds of quiet'."""
    async def go():
        async with running() as (app, pilot, fake, handle):
            await say(pilot, "/voice")                    # on by default: off
            await until(pilot, lambda: "Local voice off" in screen_text(app))
            await say(pilot, "/voice")                    # and on again
            await until(pilot, lambda: "Local voice on" in screen_text(app))
            text = screen_text(app)
            assert "10" in text and "seconds" in text
            assert "pause or press" not in text
    run(go())


def test_telemetry_view_without_a_session_has_no_agent_source():
    from ovat.tui import telemetry
    names = [s.name for s in telemetry.TelemetryView().collector.sources]
    assert "agent" not in names
    agent = object()
    names = [s.name for s in telemetry.TelemetryView(
        agent=lambda: agent).collector.sources]
    assert "agent" in names


def test_telemetry_prints_whole_numbers_whole_and_flags_a_pinned_cpu():
    from ovat.tui import telemetry
    threads = telemetry.tile_text("THREADS", "", "system.threads", 4.0)
    assert threads.plain.splitlines()[1] == "4"
    cpu = telemetry.tile_text("SYS CPU", "%", "system.cpu_pct", 97.0)
    assert "red" in str(cpu.spans) or telemetry.ui.RED in str(cpu.spans)
    assert telemetry.level_style("system.cpu_pct", 50.0) == ""
    assert telemetry.ui.YELLOW in telemetry.level_style("npu.utilization", 90)
    # A dynamic KV cache sits near 100% normally, and process CPU is summed over cores.
    assert telemetry.level_style("ovms.kv_cache_pct", 99.0) == ""
    assert telemetry.level_style("system.proc_cpu_pct", 103.0) == ""


def test_trust_marks_the_folder_and_loads_its_workflow(tmp_path):
    from ovat.agentic import trust
    (tmp_path / "workflow.yml").write_text("model: {name: x}\n")

    async def go():
        async with running(cwd=str(tmp_path)) as (app, pilot, fake, handle):
            await say(pilot, "/trust")
            await until(pilot, lambda: trust.status(tmp_path) == "trusted"
                        and "workflow.yml" in banner_text(app))
    run(go())
