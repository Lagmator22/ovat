# ovat/tui/waiting.py
"""What the person typed while the agent works, and cannot run yet.

A plain prompt waits in the server's queue. A slash command or a `!` command
runs in the client, so it waits here. Everything typed AFTER one waits here
too, prompts included: `/new` and then a question must not run the question
first and then throw its answer away. So does a prompt typed while /compact
runs, which empties the app's view of the server's queue when it is done.
"""
from __future__ import annotations

from textual.css.query import NoMatches
from textual.widgets import Static

from ovat.tui.to_bottom import ToBottom
from ovat.tui.vibe.cli.textual_ui.app import BottomApp

CHECK_EVERY_S = 0.1


class WaitingLine(Static):
    """One line over the prompt; gone when nothing waits."""

    def show(self, items: list[str], held: bool) -> None:
        self.display = bool(items)
        if not items:
            return
        first = " ".join(items[0].split())
        text = f"» Next: {first[:60]}{'...' if len(first) > 60 else ''}"
        if len(items) > 1:
            text += f"  (+{len(items) - 1} more)"
        text += ("  Enter runs it, Ctrl+C drops it" if held
                 else "  Ctrl+C drops the last one")
        # Plain text: what was typed is not markup.
        self.update(self._as_text(text))

    @staticmethod
    def _as_text(text: str):
        from rich.text import Text
        return Text(text, no_wrap=True, overflow="ellipsis")


class WaitingInputs:
    """Mixed into the app."""

    _waiting: list[str]
    _waiting_held = False         # after Esc: the person decides
    _waiting_busy = False         # one is being started right now

    def _start_waiting(self) -> None:
        self._waiting = []
        line = WaitingLine("", id="waiting-line")
        line.display = False
        self.mount(line, before="#bottom-app-container")
        self.mount(ToBottom(), after="#chat")
        self.set_interval(CHECK_EVERY_S, self._run_waiting)

    def _show_waiting(self) -> None:
        try:
            self.query_one(WaitingLine).show(self._waiting, self._waiting_held)
        except NoMatches:
            pass                  # the app is closing

    def _hold_waiting(self) -> None:
        if self._waiting:
            self._waiting_held = True
            self._show_waiting()

    def _drop_last_waiting(self) -> bool:
        if not self._waiting:
            return False
        self._waiting.pop()
        self._waiting_held = self._waiting_held and bool(self._waiting)
        self._show_waiting()
        return True

    def _wait_in_line(self, value: str) -> bool:
        """True when `value` was taken here instead of being sent on."""
        if not value:
            if not self._waiting_held:
                return False
            self._waiting_held = False
            self._show_waiting()
            return not self._queue.paused       # that one resumes itself too
        if not self._waiting and not self._is_busy() \
                and not self._queue.paused:
            return False
        resolved = self.commands.parse_command(value)
        if resolved is not None and resolved[1].side_channel:
            return False                        # made to run alongside
        runs_here = resolved is not None or (value.startswith("!")
                                             and value != "!")
        if not runs_here and not self._waiting and not self._compacting():
            return False                        # the server's queue has it
        self._waiting.append(value)
        self._waiting_held = False              # typing on means go on
        self._show_waiting()
        return True

    async def _run_waiting(self) -> None:
        if (not self._waiting or self._waiting_held or self._waiting_busy
                or self._is_busy() or self._queue.paused
                or self._interrupt_pending or len(self.screen_stack) > 1
                or self._current_bottom_app is not BottomApp.Input):
            return
        self._waiting_busy = True
        value = self._waiting.pop(0)
        self._show_waiting()
        try:
            await self._dispatch_idle_input(value)
        except Exception as exc:
            await self._note(f"`{value}` did not run: "
                             f"{type(exc).__name__}: {exc}", "error")
        finally:
            self._waiting_busy = False
