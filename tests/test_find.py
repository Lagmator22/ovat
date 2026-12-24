"""/find and Ctrl+F in the agent TUI."""
import asyncio

import pytest

pytest.importorskip("textual")

from textual.widgets import Input, OptionList, Static  # noqa: E402

from ovat.tui.find_screen import FindScreen, search  # noqa: E402
from ovat.tui.vibe.app_server.models import (  # noqa: E402
    PublicEntryGenerationStatus, PublicMessageEntry, TextContentBlock)
from ovat.tui.vibe.cli.textual_ui.widgets.messages import (  # noqa: E402
    AssistantMessage, UserMessage)
from tests.test_vibe_agent_tui import (AppFake, run, running,  # noqa: E402
                                       say, type_text, until)


def _entry(n, role, text):
    return PublicMessageEntry(
        id=f"e{n}", session_id="s", created_at=n, updated_at=n,
        generation_status=PublicEntryGenerationStatus.COMPLETED, role=role,
        content=[TextContentBlock(text=text)])


def test_search_is_newest_first_by_line_in_any_case():
    history = [_entry(1, "user", "Where is the HOTEL list?"),
               _entry(2, "assistant", "no\n" + "x " * 80 + "hotel" + " y" * 80),
               _entry(3, "assistant", "\x1b]0;pwn\x07Hotel\x1b[2J ok")]
    found = search(history, " hotel ")
    assert [m.entry.id for m in found] == ["e3", "e2", "e1"]
    for m in found:
        assert m.line[m.at:m.at + 5].lower() == "hotel"
        assert len(m.line) < 100 and "\x1b" not in m.line
    assert [m.who for m in found] == ["agent", "agent", "you"]
    assert search(history, "  ") == [] and search(history, "zebra") == []


class Talk(AppFake):
    """Each question gets an answer that names it, and a repeated one."""

    def _turn(self, text):
        self.answer = ("same words" if "again" in text else
                       f"answer about {text}\n\n" + "filler\n\n" * 12)
        super()._turn(text)


async def _ask(app, pilot, fake, text):
    n = fake.turn_count
    app.query_one("#input-body").input_widget.text = text
    await pilot.press("enter")
    await until(pilot, lambda: fake.turn_count > n and not app._is_busy(), 20)


def _on_screen(app, widget):
    chat = app._chat_widget.region
    return widget.region.bottom > chat.y and widget.region.y < chat.bottom


LONG = 30


@pytest.fixture
def small_window(monkeypatch):
    """The screen keeps 1000 lines, which takes 75 questions to fill and over
    a minute on a busy runner. With 300, LONG questions do the same."""
    from ovat.tui.vibe.cli.textual_ui import app as copied
    monkeypatch.setattr(copied, "PRUNE_LOW_MARK", 300)
    monkeypatch.setattr(copied, "PRUNE_HIGH_MARK", 400)


def test_ctrl_f_finds_a_line_and_enter_jumps_to_it():
    async def go():
        async with running(size=(90, 24), session_factory=Talk) as (
                app, pilot, fake, handle):
            for word in ("apples", "pears", "plums", "figs"):
                await _ask(app, pilot, fake, word)
            await pilot.press("ctrl+f")
            await until(pilot, lambda: isinstance(app.screen, FindScreen))
            await type_text(pilot, "about apples")
            await until(pilot, lambda: app.screen.query_one(
                OptionList).option_count == 1)
            assert "1 match" in str(app.screen.query_one(
                "#find-count", Static).render())
            await pilot.press("enter")
            await until(pilot, lambda: not isinstance(app.screen, FindScreen))
            first = app.query(AssistantMessage).first()
            await until(pilot, lambda: _on_screen(app, first))
            assert not _on_screen(app, app.query(AssistantMessage).last())
            # typing goes to the prompt again
            await type_text(pilot, "x")
            assert app.query_one("#input-body").value == "x"
    run(go())


def test_find_reaches_what_the_screen_has_let_go_of(small_window):
    """A long conversation keeps its newest part mounted. The match is in the
    first question, long gone from the screen."""
    async def go():
        async with running(size=(90, 24), session_factory=Talk) as (
                app, pilot, fake, handle):
            await _ask(app, pilot, fake, "the needle")
            for n in range(LONG):
                await _ask(app, pilot, fake, f"q{n}")
            assert "the needle" not in [
                w._content for w in app.query(UserMessage)]
            await say(pilot, "/find the needle")
            await until(pilot, lambda: isinstance(app.screen, FindScreen)
                        and app.screen.query_one(OptionList).option_count == 3)
            # the answer, the tool call, then the question itself
            await pilot.press("down", "down")
            await pilot.press("enter")
            await until(pilot, lambda: any(
                w._content == "the needle" and _on_screen(app, w)
                for w in app.query(UserMessage)), 20)
    run(go())


def test_the_start_of_a_long_conversation_can_be_scrolled_back_to(
        small_window):
    """Past some sixty messages the beginning was dropped from the screen and
    nothing offered it back. Loaded again it is whole and in order."""
    from ovat.tui.vibe.cli.textual_ui.widgets.load_more import (
        HistoryLoadMoreMessage)

    async def go():
        async with running(size=(90, 24), session_factory=Talk) as (
                app, pilot, fake, handle):
            for n in range(LONG):
                await _ask(app, pilot, fake, f"q{n}")
            await until(pilot, lambda: app.query(HistoryLoadMoreMessage))
            assert len(app.query(UserMessage)) < LONG
            await _load_all(app, pilot)
            asked = [w._content for w in app.query(UserMessage)]
            assert asked == [f"q{n}" for n in range(LONG)]
            answers = [w.get_content().split("\n")[0]
                       for w in app.query(AssistantMessage)]
            assert answers == [f"answer about q{n}" for n in range(LONG)]
            assert not app.query(HistoryLoadMoreMessage)
            # and it goes on working after that
            await _ask(app, pilot, fake, "one more")
            await until(pilot, lambda: _on_screen(
                app, app.query(AssistantMessage).last()))
    run(go())


async def _load_all(app, pilot):
    """Scroll back to the start. A prune that is still due may drop a page
    again, so it is over only when nothing is missing after a quiet moment."""
    for _ in range(120):
        if app._has_older_history:
            await app.on_history_load_more_requested(None)
            continue
        await pilot.pause()
        if not app._has_older_history:
            return
    raise AssertionError("the start was never reached")


@pytest.mark.parametrize("meanwhile", ["_refresh_windowing_from_history",
                                       "_try_prune"])
def test_loading_a_page_and_tidying_up_take_turns(
        small_window, monkeypatch, meanwhile):
    """Seen on Windows runners: turns that came twice, and a crash because
    the prune took the "load more" row away while a page was mounted by it."""
    from ovat.tui.vibe.cli.textual_ui import app as copied

    async def go():
        async with running(size=(90, 24), session_factory=Talk) as (
                app, pilot, fake, handle):
            for n in range(LONG):
                await _ask(app, pilot, fake, f"q{n}")
            await until(pilot, lambda: app._has_older_history)
            await pilot.pause()
            mount, offer = app._mount_history_batch, app._offer_what_was_dropped
            inside, overlapped, tasks = [], [], []

            def alone(name, call):
                async def step(*args, **kwargs):
                    if inside:
                        overlapped.append((inside[-1], name))
                    inside.append(name)
                    try:
                        await asyncio.sleep(0.02)      # a slow machine
                        return await call(*args, **kwargs)
                    finally:
                        inside.remove(name)
                return step
            monkeypatch.setattr(app, "_mount_history_batch",
                                alone("load", mount))
            monkeypatch.setattr(app, "_offer_what_was_dropped",
                                alone("offer", offer))
            if meanwhile == "_try_prune":
                # Prune for real, every time.
                monkeypatch.setattr(copied, "PRUNE_LOW_MARK", 200)
                monkeypatch.setattr(copied, "PRUNE_HIGH_MARK", 300)
            for _ in range(4):
                tasks.append(asyncio.create_task(getattr(app, meanwhile)()))
                await app.on_history_load_more_requested(None)
                tasks.append(asyncio.create_task(getattr(app, meanwhile)()))
                await asyncio.sleep(0)
            await asyncio.gather(*tasks)
            assert overlapped == []
            monkeypatch.setattr(copied, "PRUNE_HIGH_MARK", 10**6)
            await _load_all(app, pilot)
            asked = [w._content for w in app.query(UserMessage)]
            assert asked == [f"q{n}" for n in range(LONG)]
            answers = [w.get_content().split("\n")[0]
                       for w in app.query(AssistantMessage)]
            assert answers == [f"answer about q{n}" for n in range(LONG)]
    run(go())


def test_the_same_answer_twice_jumps_to_the_one_that_was_picked():
    async def go():
        async with running(size=(90, 24), session_factory=Talk) as (
                app, pilot, fake, handle):
            for word in ("again", "pears", "again", "figs"):
                await _ask(app, pilot, fake, word)
            entries = [e for e in handle.history
                       if getattr(e, "text", "") == "same words"]
            widgets = [w for w in app.query(AssistantMessage)
                       if w.get_content() == "same words"]
            assert [app._widget_of(e) for e in entries] == widgets
    run(go())


def test_esc_closes_find_and_no_match_is_said():
    async def go():
        async with running(session_factory=Talk) as (
                app, pilot, fake, handle):
            await _ask(app, pilot, fake, "pears")
            await say(pilot, "/find zebra")
            await until(pilot, lambda: isinstance(app.screen, FindScreen))
            assert app.screen.query_one(Input).value == "zebra"
            await until(pilot, lambda: "No match" in str(
                app.screen.query_one("#find-count", Static).render()))
            await pilot.press("enter")                # nothing to jump to
            await pilot.press("escape")
            await until(pilot, lambda: not isinstance(app.screen, FindScreen))
            assert app.is_running
    run(go())


def test_a_button_leads_back_down_after_scrolling_up():
    from ovat.tui.to_bottom import ToBottom

    async def go():
        async with running(size=(90, 24), session_factory=Talk) as (
                app, pilot, fake, handle):
            for word in ("apples", "pears", "plums"):
                await _ask(app, pilot, fake, word)
            button, chat = app.query_one(ToBottom), app._chat_widget
            await until(pilot, lambda: chat.is_at_bottom)
            await pilot.pause(0.4)
            assert not button.display
            height = chat.size.height
            await pilot.press("pageup")
            await until(pilot, lambda: button.display and button.region.area)
            assert chat.size.height == height       # it floats, nothing moves
            assert button.region.bottom == chat.region.bottom
            assert abs(button.region.x * 2 + button.region.width - 90) <= 3
            await pilot.click(ToBottom)
            await until(pilot, lambda: chat.is_at_bottom and not button.display)
            # and new text is followed again
            await _ask(app, pilot, fake, "figs")
            await until(pilot, lambda: chat.is_at_bottom and _on_screen(
                app, app.query(AssistantMessage).last()))
            await pilot.pause(0.4)
            assert not button.display
            await pilot.press("ctrl+home")
            await until(pilot, lambda: button.display)
            await pilot.press("ctrl+end")
            await until(pilot, lambda: not button.display)
    run(go())
