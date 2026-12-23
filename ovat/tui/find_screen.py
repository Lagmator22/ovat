# ovat/tui/find_screen.py
"""`/find` and Ctrl+F: search the whole conversation, jump to a match.

It reads the server's history, not the screen: a long conversation keeps only
its newest part mounted, and a search that misses the rest is worse than none.
"""
from __future__ import annotations

from dataclasses import dataclass

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from ovat.cli import ui
from ovat.tui.server.bridge import _TERMINAL_CONTROL
from ovat.tui.vibe.app_server.models import (PublicEffectEntry,
                                             PublicHistoryEntry,
                                             PublicMessageEntry)

MAX_SHOWN = 200
AROUND = 40                       # characters kept each side of a match


@dataclass(frozen=True)
class Match:
    entry: PublicHistoryEntry
    who: str
    line: str                     # the line it is on, cut around the match
    at: int                       # where in `line` the match starts


def text_of(entry: PublicHistoryEntry) -> tuple[str, str]:
    """(who, text) of an entry a person can read; ("", "") for the rest."""
    if isinstance(entry, PublicMessageEntry):
        return ("you" if entry.role == "user" else "agent"), entry.text
    if isinstance(entry, PublicEffectEntry):
        display = entry.detail.display
        return "tool", "\n".join(filter(None, (
            display.summary, getattr(entry.state, "output_text", "") or "")))
    return "", ""


def search(history: list[PublicHistoryEntry], needle: str) -> list[Match]:
    """Newest first: what someone looks for is usually recent. One match per
    line, any case."""
    needle = needle.strip().casefold()
    found: list[Match] = []
    if not needle:
        return found
    for entry in reversed(history):
        who, text = text_of(entry)
        for line in text.splitlines():
            # An answer can hold escape codes a remote agent put there.
            line = " ".join(_TERMINAL_CONTROL.sub("", line).split())
            at = line.casefold().find(needle)
            if at < 0:
                continue
            start = max(0, at - AROUND)
            cut = line[start:at + len(needle) + AROUND]
            lead = "..." if start else ""
            tail = "..." if start + len(cut) < len(line) else ""
            found.append(Match(entry, who, lead + cut + tail,
                               at - start + len(lead)))
            if len(found) >= MAX_SHOWN:
                return found
    return found


class FindScreen(ModalScreen[tuple[PublicHistoryEntry, str] | None]):
    """Type to search; Enter jumps, Esc closes."""

    SCOPED_CSS = False
    CSS = """
    FindScreen { align: center middle; background: $background 60%; }
    #find-box { width: 90%; max-width: 110; height: 70%; max-height: 30;
                border: round $foreground 40%; background: $surface;
                padding: 0 1; }
    #find-input { border: none; height: 1; padding: 0; margin: 0 0 1 0;
                  background: $surface; }
    #find-list { height: 1fr; border: none; background: $surface; }
    #find-count { height: 1; color: $text-muted; }
    """
    BINDINGS = [
        Binding("escape", "close", show=False),
        # The arrows move the list while the typing stays in the box.
        Binding("down", "move(1)", show=False, priority=True),
        Binding("up", "move(-1)", show=False, priority=True),
        Binding("pagedown", "move(10)", show=False, priority=True),
        Binding("pageup", "move(-10)", show=False, priority=True),
    ]

    def __init__(self, history: list[PublicHistoryEntry],
                 needle: str = "") -> None:
        super().__init__(id="find-screen")
        self._history = history
        self._needle = needle
        self._matches: list[Match] = []

    def compose(self) -> ComposeResult:
        with Vertical(id="find-box") as box:
            box.border_title = "Find in this conversation"
            yield Input(self._needle, placeholder="type to search",
                        id="find-input")
            yield OptionList(id="find-list")
            yield Static("", id="find-count")

    def on_mount(self) -> None:
        self.query_one(OptionList).can_focus = False
        self.query_one(Input).focus()
        self._search(self._needle)

    def on_input_changed(self, event: Input.Changed) -> None:
        event.stop()
        self._search(event.value)

    def _search(self, needle: str) -> None:
        self._needle = needle.strip()
        self._matches = search(self._history, needle)
        listed = self.query_one(OptionList)
        listed.clear_options()
        for match in self._matches:
            row = Text(f"{match.who:<6}", style=ui.DIM, no_wrap=True,
                       overflow="ellipsis")
            row.append(match.line[:match.at], style="not dim default")
            row.append(match.line[match.at:match.at + len(self._needle)],
                       style=f"bold {ui.YELLOW}")
            row.append(match.line[match.at + len(self._needle):],
                       style="not dim default")
            listed.add_option(Option(row))
        n = len(self._matches)
        if n:
            listed.highlighted = 0
        count = ("" if not self._needle else "No match" if not n
                 else f"{MAX_SHOWN} newest matches" if n >= MAX_SHOWN
                 else f"{n} match{'' if n == 1 else 'es'}")
        self.query_one("#find-count", Static).update(
            f"{count}{'  ·  ' if count else ''}Enter jumps  Esc closes")

    def action_move(self, by: int) -> None:
        listed = self.query_one(OptionList)
        if self._matches:
            now = listed.highlighted or 0
            listed.highlighted = max(0, min(len(self._matches) - 1, now + by))

    def _choose(self, index: int | None) -> None:
        if index is not None and index < len(self._matches):
            self.dismiss((self._matches[index].entry, self._needle))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self._choose(self.query_one(OptionList).highlighted)

    def on_option_list_option_selected(
            self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self._choose(event.option_index)          # a click

    def action_close(self) -> None:
        self.dismiss(None)
