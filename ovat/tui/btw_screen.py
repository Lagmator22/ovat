# ovat/tui/btw_screen.py
"""`/btw`: the panel for side questions. The agent works on behind it."""
from __future__ import annotations

import threading
from collections.abc import Callable

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Input, Static

from ovat.agentic import aside
from ovat.text import split_thinking
from ovat.tui.server.bridge import _TERMINAL_CONTROL
from ovat.tui.widgets.growing_markdown import GrowingMarkdown

REDRAW_EVERY_S = 0.1


class BtwScreen(ModalScreen[None]):
    """Ask, read, ask on; Esc closes and ends an answer still being written."""

    SCOPED_CSS = False
    CSS = """
    BtwScreen { align: center middle; background: $background 60%; }
    #btw-box { width: 90%; max-width: 110; height: 70%; max-height: 34;
               border: round $foreground 40%; background: $surface;
               padding: 0 1; }
    #btw-log { height: 1fr; background: $surface; }
    #btw-log .btw-question { text-style: bold; margin: 1 0 0 0; }
    #btw-log Markdown { background: transparent; margin: 0; padding: 0; }
    #btw-log .btw-error { color: $error; }
    #btw-input { border: none; height: 1; padding: 0; margin: 1 0 0 0;
                 background: $surface; }
    #btw-hint { height: 1; color: $text-muted; }
    """
    BINDINGS = [
        Binding("escape", "close", show=False),
        Binding("pageup", "page(-1)", show=False, priority=True),
        Binding("pagedown", "page(1)", show=False, priority=True),
    ]

    def __init__(self, said: Callable[[], list[tuple[str, str]]],
                 thread: list[tuple[str, str]], ask, question: str = "") -> None:
        super().__init__(id="btw-screen")
        self._said, self._thread, self._ask = said, thread, ask
        self._first = question
        self._stop: threading.Event | None = None      # an answer is coming

    def compose(self) -> ComposeResult:
        with Vertical(id="btw-box") as box:
            box.border_title = "By the way"
            yield VerticalScroll(id="btw-log")
            yield Input(placeholder="a side question", id="btw-input")
            yield Static("The agent keeps working and does not see this.  "
                         "Esc closes", id="btw-hint")

    async def on_mount(self) -> None:
        log = self.query_one("#btw-log")
        log.can_focus = False
        for question, answer in self._thread:
            await log.mount(self._question(question), GrowingMarkdown(answer))
        log.scroll_end(animate=False)
        self.query_one(Input).focus()
        if self._first:
            self._start(self._first)

    @staticmethod
    def _question(text: str) -> Static:
        return Static(f"> {_TERMINAL_CONTROL.sub('', text)}", markup=False,
                      classes="btw-question")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        question = event.value.strip()
        if question and self._stop is None:
            event.input.value = ""
            self._start(question)

    def _start(self, question: str) -> None:
        self._stop = threading.Event()
        self.run_worker(self._answer(question, self._stop), group="btw")

    async def _answer(self, question: str, stop: threading.Event) -> None:
        import asyncio
        log = self.query_one("#btw-log")
        shown = GrowingMarkdown("...")
        await log.mount(self._question(question), shown)
        log.scroll_end(animate=False)
        pieces: list[str] = []
        call = asyncio.create_task(asyncio.to_thread(
            self._ask, aside.messages(self._said(), self._thread, question),
            pieces.append, stop))
        drawn = ""
        try:
            while not call.done():
                await asyncio.wait([call], timeout=REDRAW_EVERY_S)
                text = _TERMINAL_CONTROL.sub(
                    "", split_thinking("".join(pieces))[1])
                if text and text != drawn and not call.done():
                    drawn = text
                    await shown.update(text)
                    log.scroll_end(animate=False)
            answer = _TERMINAL_CONTROL.sub("", call.result()).strip()
        except RuntimeError as exc:
            await shown.remove()
            await log.mount(Static(str(exc), markup=False,
                                   classes="btw-error"))
            log.scroll_end(animate=False)
            return
        finally:
            self._stop = None
        if stop.is_set():
            return
        answer = answer or "(the model gave no answer)"
        self._thread.append((question, answer))
        await shown.update(answer)
        log.scroll_end(animate=False)

    def action_page(self, direction: int) -> None:
        log = self.query_one("#btw-log")
        log.scroll_relative(y=direction * max(1, log.size.height - 2),
                            animate=False)

    def action_close(self) -> None:
        self._end()
        self.dismiss(None)

    def on_unmount(self) -> None:
        self._end()

    def _end(self) -> None:
        if self._stop is not None:
            self._stop.set()
