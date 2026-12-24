# ovat/tui/agent_app.py
"""`ovat agent`, subclassing the Textual terminal frontend (`VibeApp`).

    VibeApp (ovat/tui/vibe/cli/textual_ui/app.py)   the terminal frontend
      -> speaks JSON-RPC to an app server, never directly to an agent
    OVAT's app server (ovat/tui/server/)            the server side of that wire
      -> drives ovat.agentic.session.AgentSession
    OvatAgentApp (this file)                        OVAT-specific UI behaviour

The subclass stays minimal. It adds OVAT slash commands (the table in
ovat/tui/agent_commands.py, handlers here), the OVAT banner with the chip
mark, agent identity and live hardware stats in the bottom bar, and OVAT's
theme. It disables upstream cloud features not used by OVAT: update checks,
telemetry, feedback prompts, editor promos, upstream release notes, and
spoken summaries.

`/engine` and `/workflow` have no upstream protocol method (workflows are
OVAT-specific), so they call the server handler, which rebuilds the agent and
notifies the app when ready.
"""
from __future__ import annotations

import asyncio
import difflib
import os
import re
import sys
import threading
from functools import partial
from pathlib import Path
from typing import Any

from textual.binding import Binding
from textual.actions import SkipAction
from textual.css.query import NoMatches
from textual.message import Message
from textual.screen import Screen
from textual.widgets import Static
from textual.widgets.markdown import MarkdownBlock

from ovat import userdata
from ovat.agentic import session as s
from ovat.cli.theme import OVAT_THEME
from ovat.tui import agent_completion, agent_text
from ovat.tui.agent_commands import OvatCommandRegistry
from ovat.tui.server import OvatServerHandle, start_ovat_app_server
from ovat.tui.vibe.app_server import AppServerSession
from ovat.tui.vibe.app_server.models import PublicMessageEntry
from ovat.tui.vibe.app_server.protocol import AppServerResponseError
from ovat.tui.vibe.app_server.events import (AppServerEvent, ServerError,
                                             ServerWarning)
from ovat.tui.vibe.cli.clipboard import copy_text_to_clipboard
from ovat.tui.vibe.cli.commands import CommandRegistry
from ovat.tui.vibe.cli.textual_ui import app as vibe_app
from ovat.tui.vibe.cli.textual_ui.app import (BottomApp, StartupOptions,
                                              VibeApp, _noop_narrator_manager,
                                              _run_app_with_cleanup)
from ovat.tui.vibe.cli.textual_ui.widgets.chat_input import ChatInputContainer
from ovat.tui.vibe.cli.textual_ui.widgets.chat_input.completion_popup import CompletionPopup
from ovat.tui.vibe.cli.textual_ui.widgets.chat_input.text_area import ChatTextArea
from ovat.tui.vibe.cli.textual_ui.count_format import format_count_markdown
from ovat.tui.vibe.cli.textual_ui.widgets.messages import (
    AssistantMessage, ErrorMessage, SlashCommandMessage, UserCommandMessage,
    UserMessage, WarningMessage)
from ovat.tui.vibe.cli.textual_ui.widgets.tools import (ToolCallMessage,
                                                        ToolGroup)
from ovat.tui.vibe.cli.textual_ui.word_selection import WordSelectScreen
from ovat.tui.vibe.cli.textual_ui.widgets.theme_picker import (
    ThemePickerApp, sorted_theme_names)
from ovat.tui.vibe.config_values import AUTO_THEME
from ovat.tui.waiting import WaitingInputs
from ovat.tui.widgets.banner import Banner as OvatBanner

VIBE_APP_FILE = vibe_app.__file__
HISTORY_FILE = Path.home() / ".ovat" / "agent_history"
HARDWARE_EVERY_S = 2.0


class AgentBanner(OvatBanner):
    """OVAT status banner wired into the terminal client's banner slot.

    The terminal UI invokes ``set_state`` whenever configuration or runtime
    metadata updates. This subclass ignores unused upstream arguments and renders
    live OVAT state (model, device, engine, tools, subagents) via ``source()``
    so the display stays accurate across commands such as ``/engine``.
    """

    def __init__(self, config: Any = None, skills_count: int = 0,
                 mcp: Any = None, *, animate: bool = True, source=None,
                 **ignored: Any) -> None:
        super().__init__(animate=animate, **{k: v for k, v in ignored.items()
                                             if k in ("id", "classes")})
        self._source = source

    def on_mount(self) -> None:
        super().on_mount()
        self.set_state(None, 0)

    def set_state(self, config: Any = None, skills_count: int = 0,
                  mcp: Any = None, **ignored: Any) -> None:
        if self._source is None or not self.is_attached:
            return
        info, problem = self._source()
        if info:
            self.show_session(info)
        elif problem:
            self.show_problem("see below")
        else:
            self.show_loading()

    def freeze_animation(self) -> None:
        self.freeze_mark()


class OvatScreen(WordSelectScreen):
    """The copied app's chat screen, with Ctrl+C as OVAT has always had it:
    with text selected it copies the selection and clears it, so the next
    Ctrl+C counts towards quitting instead of copying again. With nothing
    selected the key falls through to the app (stop the answer, or quit)."""

    def action_copy_text(self) -> None:
        if self.get_selected_text() is None:
            raise SkipAction()
        self.app.action_copy_selection()
        self.clear_selection()


class HardwareReading(Message):
    def __init__(self, reading: dict) -> None:
        super().__init__()
        self.reading = reading


class OvatAgentApp(WaitingInputs, VibeApp):
    TITLE = "OVAT agent"

    def copy_to_clipboard(self, text: str) -> None:
        """Keep Textual's internal clipboard and the OS/OSC 52 clipboard in sync."""
        self._clipboard = text
        from ovat.tui.vibe.cli.clipboard import copy_to_clipboard as _copy

        _copy(text)
    # Textual reads CSS_PATH relative to the file of the class being run, so
    # the copied sheet is named in full.
    CSS_PATH = str(Path(VIBE_APP_FILE).parent / "app.tcss")

    # The copied sheet lays the bottom bar out as path, process, spacer and
    # the context gauge; the agent's facts take the spacer's room.
    CSS = """
    #bottom-bar #spacer { display: none; }
    #bottom-bar #agent-facts {
        width: 1fr; height: auto; margin: 0 1 0 1; text-align: right;
        background: transparent; color: $text-muted;
    }
    #messages .found { background: $primary 30%; }
    #waiting-line { height: 1; padding: 0 1; color: $text-muted; }
    #to-bottom {
        overlay: screen; width: auto; height: 1; padding: 0 1;
        background: $surface-lighten-2; color: $foreground;
    }
    #to-bottom:hover { background: $primary; color: $background; }
    """

    # Shift+Up/Down scroll the transcript, but not as priority bindings
    # (AGENTS.md: they stole keys from the slash menu and modals).
    BINDINGS = [
        Binding("shift+up", "scroll_chat_up", "Scroll Up", show=False),
        Binding("shift+down", "scroll_chat_down", "Scroll Down", show=False),
        # Ctrl+O works in the app (test_ctrl_o_folds_and_opens_the_tool_calls)
        # but some terminal apps swallow it over SSH, so the same action also
        # lives on Ctrl+T, a key nothing here uses.
        Binding("ctrl+t", "toggle_tool", "Toggle Tool", show=False),
        # Paging the conversation from the prompt. Priority, because the
        # prompt has cursor keys of the same names; check_action hands them
        # back to every picker, page, search box and open completion list.
        Binding("pageup", "page_chat(-1)", show=False, priority=True),
        Binding("pagedown", "page_chat(1)", show=False, priority=True),
        Binding("ctrl+home", "chat_edge(-1)", show=False, priority=True),
        Binding("ctrl+end", "chat_edge(1)", show=False, priority=True),
        Binding("ctrl+f", "find_text", show=False, priority=True),
    ]

    def __init__(self, session: AppServerSession, handle: OvatServerHandle, *,
                 history_file: Path | None = HISTORY_FILE,
                 animate: bool = True, hardware: Any = True,
                 startup: StartupOptions | None = None,
                 **kwargs: Any) -> None:
        from ovat.agentic.voice import whisper_settings
        from ovat.tui.voice import PromptVoiceManager
        voice = PromptVoiceManager(lambda: whisper_settings(
            getattr(handle.agent_session, "config", None), handle.agent_session.cwd))
        # These optional clients are constructor arguments of the copied app.
        super().__init__(
            history_file=history_file, app_server=session,
            startup=startup or StartupOptions(autocopy_to_clipboard=False),
            voice_manager=voice,
            narrator_manager=_noop_narrator_manager(), **kwargs)
        self._handle = handle
        self._banner_factory = partial(AgentBanner, animate=animate,
                                       source=self._banner_source)
        self.register_theme(OVAT_THEME)
        self._hardware_choice = hardware
        self._hardware = None
        self._hw_sampling = False
        self._reading: dict = {}
        self._unsubscribe = None
        self._history_turn = asyncio.Lock()
        self._drawn = asyncio.Event()      # clear: a turn is being drawn
        self._drawn.set()

    # ---- the pieces the copied app asks its subclass for ----------------------

    def get_default_screen(self) -> Screen:
        return OvatScreen(id="_default")

    def _build_command_registry(self) -> CommandRegistry:
        return OvatCommandRegistry(context=self._command_context())

    def _banner_source(self) -> tuple[dict, str | None]:
        """(what the banner shows, why there is no agent). Not ready, as
        while /engine builds again, shows neither."""
        handle = self._handle
        if handle.ready:
            return handle.agent_session.info or {}, None
        return {}, handle.build_error

    @property
    def _agent(self) -> s.AgentSession:
        return self._handle.agent_session

    # ---- start, hardware, the bottom bar --------------------------------------

    # /btw: (the conversation it belongs to, its questions and answers)
    _btw_thread: tuple[str | None, list[tuple[str, str]]] = (None, [])

    def on_mount(self) -> None:
        bar = self.query_one("#bottom-bar")
        bar.mount(Static("", id="agent-facts"),
                  before=self._context_progress)
        self._unsubscribe = self._handle.subscribe(self._on_agent_report)
        if self._hardware_choice is True:
            from ovat.agentic.hardware import HardwareMonitor
            self._hardware = HardwareMonitor()
        elif self._hardware_choice:
            self._hardware = self._hardware_choice
        if self._hardware is not None:
            self.set_interval(HARDWARE_EVERY_S, self._sample_hardware)
        self._start_waiting()
        self._update_bar()
        agent_completion.offer_subagents(
            self.query_one(ChatInputContainer), self._subagent_names)

    # ---- stopping a subagent ---------------------------------------------------
    # The copied client could not stop one: Ctrl+C in a subagent's view showed a
    # read-only notice, and a second press quit the whole TUI. A delegated child
    # runs under the parent's call, so it is stopped through the session.

    def _stop_child(self, session_id: str) -> bool:
        stopper = getattr(self._agent, "cancel_subagent", None)
        call_id = session_id.removeprefix("child-")
        if callable(stopper) and stopper(call_id):
            self.notify("Stopping the subagent.", severity="information")
            return True
        return False

    def on_subagent_list_stop_requested(self, event: Message) -> None:
        event.stop()
        if not self._stop_child(event.session_id):
            self.notify("That subagent is not running.", severity="warning")

    def action_interrupt_or_quit(self) -> None:
        viewed = self._viewed_subagent_id
        if viewed is not None:
            # Stop the child being viewed, or, when it has ended, go back.
            if not self._stop_child(viewed):
                self._show_main_chat()
            return
        typed = self._get_chat_input()
        if typed is not None and not typed.value and self._drop_last_waiting():
            return
        super().action_interrupt_or_quit()

    async def _prepare_prompt_or_abort(self, message: str):
        """Whatever is wrong with an attached file, the app stays open and
        what was typed goes back into the prompt."""
        try:
            return await super()._prepare_prompt_or_abort(message)
        except Exception as exc:
            await self._remove_loading_widget()
            await self._note(f"This could not be sent: {type(exc).__name__}: "
                             f"{str(exc)[:300]}", "error")
            return None

    def _compacting(self) -> bool:
        return (self.event_handler is not None
                and self.event_handler.current_compact is not None)

    async def _interrupt_turn(self) -> None:
        """Esc during /compact. The copied app only stops listening: it says
        "interrupted" while the server goes on and rewrites the memory. Here
        the summary is really stopped, and its own line says how it ended."""
        task = self._agent_task
        if self._compacting() and task is not None:
            self._hold_waiting()
            self._agent.cancel()
            await asyncio.wait({task}, timeout=5)
        await super()._interrupt_turn()

    def _subagent_names(self) -> list[tuple[str, str]]:
        return [(x["name"], x.get("description") or "subagent")
                for x in (self._agent.info or {}).get("subagents", [])]

    def on_unmount(self) -> None:
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None
        if self._hardware is not None:
            self._hardware.close()
            self._hardware = None

    def _sample_hardware(self) -> None:
        monitor = self._hardware
        if monitor is None or getattr(self, "_hw_sampling", False):
            return
        self._hw_sampling = True

        def take():
            try:
                self.post_message(HardwareReading(monitor.sample()))
            except Exception:
                pass
            finally:
                self._hw_sampling = False
        threading.Thread(target=take, daemon=True, name="ovat-hw").start()

    def on_hardware_reading(self, message: HardwareReading) -> None:
        if self.is_running:
            self._reading = message.reading
            self._update_bar()

    def _update_bar(self) -> None:
        try:
            bar = self.query_one("#agent-facts", Static)
        except NoMatches:
            return
        agent = self._agent
        bar.update(agent_text.facts_text(
            agent.info or {}, agent.context, bool(agent.serving),
            self._reading, listening=bool(agent.listening)))

    def _refresh_context_progress(self) -> None:
        super()._refresh_context_progress()      # after /compact, /resume ...
        self._update_bar()

    def _on_agent_report(self, event: object) -> None:
        """A report from the agent session, heard through the server's
        handle (on the event loop). The banner and the bar follow it."""
        if not self.is_running:
            return
        name = type(event).__name__
        if name == "TurnDone" and event.cancelled:
            self._hold_waiting()
        if name in ("Ready", "BuildFailed"):
            self._refresh_banner()
        if name in ("Ready", "BuildFailed", "TurnDone", "Notice"):
            self._update_bar()

    # ---- the mouse in the completion popup -----------------------------------

    def on_completion_popup_scrolled(
            self, message: CompletionPopup.Scrolled) -> None:
        agent_completion.scroll(self.query_one(ChatInputContainer),
                                message.delta)

    def on_completion_popup_picked(
            self, message: CompletionPopup.Picked) -> None:
        agent_completion.pick(self.query_one(ChatInputContainer),
                              message.delta)

    # ---- a typo in a command is not a question for the model ------------------

    async def _dispatch_submitted_value(self, raw_value: str) -> None:
        """The copied app sends an unknown `/word` to the model as a prompt,
        which spends a whole turn on a typo. Here it is said, with the
        nearest command; text with more slashes in it (a path) is a prompt."""
        value = raw_value.strip()
        word = value.split(None, 1)[0] if value else ""
        known = {a.lstrip("/") for c in self.commands.commands.values()
                 for a in c.aliases if a.startswith("/")}
        if (word.startswith("/") and re.fullmatch(r"/[\w-]+", word)
                and word[1:].lower() not in known
                and self._resolve_skill(value) is None):
            near = difflib.get_close_matches(word[1:].lower(), sorted(known),
                                             n=1)
            hint = f" Did you mean `/{near[0]}`?" if near else ""
            await self._mount_and_scroll(SlashCommandMessage(value.lstrip("/")))
            await self._note(f"No command `{word}`.{hint} `/help` lists them.",
                             "warn")
            return
        await self._wait_until_drawn()
        if self._wait_in_line(value):
            return
        await super()._dispatch_submitted_value(raw_value)

    # ---- the next question goes under the last answer --------------------------
    # The client knows a turn is over as soon as the server says so; the answer
    # is drawn a moment later, by the task that handles the events. A question
    # sent in between went on screen first, and the answer landed under it.

    async def _begin_unsolicited_turn(self) -> None:
        self._drawn.clear()
        await super()._begin_unsolicited_turn()

    async def _complete_unsolicited_turn(self, event) -> None:
        try:
            await super()._complete_unsolicited_turn(event)
        finally:
            self._drawn.set()

    def _reset_ui_state(self) -> None:
        self._drawn.set()                  # another conversation
        super()._reset_ui_state()

    def _is_busy(self) -> bool:
        return super()._is_busy() or not self._drawn.is_set()

    async def _wait_until_drawn(self) -> None:
        if super()._is_busy() or self._drawn.is_set():
            return                         # it queues, or there is no answer
        try:
            await asyncio.wait_for(self._drawn.wait(), timeout=5)
        except (TimeoutError, asyncio.TimeoutError):
            self._drawn.set()              # never lose what was typed

    # ---- what the server says: in the transcript, not in toasts ---------------

    async def _handle_immediate_turn_event(self, event: AppServerEvent) -> bool:
        if isinstance(event, ServerWarning):
            warning = event.params.warning
            if warning.code == "info":
                await self._mount_and_scroll(UserCommandMessage(warning.message))
            else:
                await self._mount_and_scroll(WarningMessage(warning.message))
            return True
        if isinstance(event, ServerError):
            await self._mount_and_scroll(ErrorMessage(
                event.params.error.message, collapsed=self._tools_collapsed))
            return True
        return await super()._handle_immediate_turn_event(event)

    async def _note(self, text: str, level: str = "info") -> None:
        if level == "error":
            await self._mount_and_scroll(ErrorMessage(text))
        elif level == "warn":
            await self._mount_and_scroll(WarningMessage(text))
        else:
            await self._mount_and_scroll(UserCommandMessage(text))

    # ---- theme: OVAT's, for "auto" and as the default -------------------------

    @property
    def _theme_name(self) -> str:
        """The theme the person chose with /theme (the server keeps it in the
        UI preferences file and reports it as the config's theme), and OVAT's
        own until they do."""
        theme = self.config.theme
        return OVAT_THEME.name if theme == AUTO_THEME else theme

    async def _apply_theme(self, theme: str) -> None:
        """The server says "auto" when nothing is saved; that means OVAT's own
        theme. (OVAT's theme is not one of Textual's built-in names, which the
        copied code refuses.) A name from the picker is only a preview until
        it is chosen; choosing it writes it (the copied `_persist_theme`)."""
        if theme == AUTO_THEME:
            theme = self._theme_name
        if theme != OVAT_THEME.name:
            await super()._apply_theme(theme)
            return
        if self.theme == OVAT_THEME.name:
            return
        before = (self.native_ansi_color, self.current_theme.dark)
        self.theme = OVAT_THEME.name
        after = (self.native_ansi_color, self.current_theme.dark)
        if after != before:
            self._restyle_diff_widgets(ansi=after[0], dark=after[1])

    async def _switch_to_theme_picker_app(self) -> None:
        if self._current_bottom_app == BottomApp.ThemePicker:
            return
        names = [OVAT_THEME.name] + [n for n in sorted_theme_names()
                                     if n != AUTO_THEME]
        await self._switch_from_input(ThemePickerApp(
            theme_names=names, current_theme=self._theme_name))

    # ---- keys -----------------------------------------------------------------

    def check_action(self, action: str, parameters: tuple[object, ...]
                     ) -> bool | None:
        """Esc belongs to a full-screen page (/telemetry) while it is open:
        the copied app's priority Esc would otherwise stop the agent behind
        it and leave the page on screen."""
        if action == "interrupt" and len(self.screen_stack) > 1:
            return False
        if action == "find_text":
            return len(self.screen_stack) == 1
        if action in ("page_chat", "chat_edge"):
            return self._prompt_has_the_keys()
        return super().check_action(action, parameters)

    def _prompt_has_the_keys(self) -> bool:
        return (len(self.screen_stack) == 1
                and isinstance(self.focused, ChatTextArea)
                and not any(p.display for p in self.query(CompletionPopup)))

    def action_page_chat(self, direction: int) -> None:
        chat = self._chat_widget
        # Two lines of overlap, so the eye finds its place again.
        step = max(1, chat.scrollable_content_region.height - 2)
        target = chat.scroll_target_y + direction * step
        if target >= chat.max_scroll_y:
            chat.anchor()             # back at the bottom: follow new text
        else:
            chat.scroll_to(y=max(0, target), animate=False)

    def action_chat_edge(self, direction: int) -> None:
        if direction > 0:
            self._chat_widget.anchor()
        else:
            self._chat_widget.scroll_to(y=0, animate=False)

    # ---- the start of a long conversation --------------------------------------
    # The screen keeps the newest messages mounted and drops the rest. The
    # copied client offered "load more" only for a conversation it had
    # resumed: in a live one the beginning was simply gone. It also counted
    # widgets to guess where the mounted part starts; a user message knows
    # its entry, so here that is looked up.
    #
    # The three methods below change the mounted part and the list of what is
    # missing, with awaits in between, and run from different tasks. Mixed
    # together they mounted a page twice, or mounted it next to a "load more"
    # row the prune had just taken away. So they take turns. None of them
    # calls another.

    async def _try_prune(self) -> None:
        async with self._history_turn:
            before = len(self._messages_area.children)
            await super()._try_prune()
            if len(self._messages_area.children) < before:
                await self._offer_what_was_dropped()

    async def _refresh_windowing_from_history(self) -> None:
        async with self._history_turn:
            if self._load_more.widget is None:
                return
            if (self._picker.previewing
                    or not await self._offer_what_was_dropped()):
                await super()._refresh_windowing_from_history()

    async def on_history_load_more_requested(self, event) -> None:
        async with self._history_turn:
            await super().on_history_load_more_requested(event)

    async def _offer_what_was_dropped(self) -> bool:
        """Only with `_history_turn` held."""
        area = self._messages_area
        history = self.app_server.history
        place = {entry.id: i for i, entry in enumerate(history)}
        children = list(area.children)
        first = next((i for i, w in enumerate(children)
                      if isinstance(w, UserMessage)
                      and w.history_entry_id in place), None)
        if first is None:
            return False
        # The rest of a turn whose question is gone goes with it, so the
        # mounted part starts at a question.
        rest = [w for w in children[:first] if w is not self._load_more.widget
                and w.id != "load-more"]
        if rest:
            await area.remove_children(rest)
        start = place[children[first].history_entry_id]
        self._windowing.set_backfill(history[:start])
        await self._load_more.set_visible(
            area, visible=self._has_older_history,
            remaining=self._history_backfill_remaining)
        return True

    # ---- /find -----------------------------------------------------------------

    def action_find_text(self) -> None:
        self._open_find("")

    async def _cmd_find(self, cmd_args: str = "", **kwargs: Any) -> None:
        self._open_find(cmd_args.strip())

    def _open_find(self, needle: str) -> None:
        from ovat.tui.find_screen import FindScreen

        def chosen(result) -> None:
            if result is not None:
                self.run_worker(self._jump_to(*result), exclusive=True,
                                group="find")
        self.push_screen(FindScreen(self._handle.history, needle), chosen)

    async def _jump_to(self, entry, needle: str) -> None:
        """Bring the entry on screen, loading older pages until it is there."""
        if self._viewed_subagent_id is not None:
            self._show_main_chat()
        widget = self._widget_of(entry)
        for _ in range(500):
            if widget is not None or not self._has_older_history:
                break
            await self.on_history_load_more_requested(None)
            widget = self._widget_of(entry)
        if widget is None:
            await self._note("That part of the conversation is not on screen "
                             "any more.", "warn")
            return
        group = next((a for a in widget.ancestors
                      if isinstance(a, ToolGroup)), None)
        if group is not None:
            group.set_collapsed(False)
        # The block with the words, not the top of a long answer.
        wanted = needle.casefold()
        target = next((b for b in widget.query(MarkdownBlock)
                       if wanted in str(b.render()).casefold()), widget)
        self._chat_widget.release_anchor()
        self.call_after_refresh(self._chat_widget.scroll_to_widget, target,
                                animate=False, top=True)
        target.add_class("found")
        self.set_timer(2.0, lambda: target.remove_class("found"))

    def _widget_of(self, entry):
        """The mounted widget of a history entry, or None."""
        if isinstance(entry, PublicMessageEntry) and entry.role != "user":
            # A streamed answer's widget does not know its entry. The same
            # words can be there twice ("ok"), so it is counted from the end.
            text = entry.text.strip()
            history = self._handle.history
            ids = [e.id for e in history]
            later = history[ids.index(entry.id) + 1:] if entry.id in ids else []
            after = sum(1 for e in later if isinstance(e, PublicMessageEntry)
                        and e.role == entry.role and e.text.strip() == text)
            same = [w for w in self._messages_area.query(AssistantMessage)
                    if w.get_content().strip() == text]
            return same[-1 - after] if len(same) > after else None
        for widget in self._messages_area.query(UserMessage):
            if widget.history_entry_id == entry.id:
                return widget
        for widget in self._messages_area.query(ToolCallMessage):
            if widget._entry.id == entry.id:
                return widget
        return None

    # ---- /btw ------------------------------------------------------------------

    async def _cmd_btw(self, cmd_args: str = "", **kwargs: Any) -> None:
        from ovat.tui.btw_screen import BtwScreen
        from ovat.tui.find_screen import text_of

        def said() -> list[tuple[str, str]]:
            return [text_of(entry) for entry in self._handle.history]
        # The thread is kept for this conversation: /btw again goes on.
        session_id = self.app_server.session_id
        if self._btw_thread[0] != session_id:
            self._btw_thread = (session_id, [])
        self.push_screen(BtwScreen(
            said, self._btw_thread[1],
            lambda *args: self._agent.ask_aside(*args), cmd_args.strip()),
            lambda _: self._update_bar())

    # ---- keys of the copied app whose server side OVAT does not have ---------
    #
    # Their commands are left out of the registry, but a key reaches the same
    # code without it. Each does nothing here rather than end in "not
    # supported".

    async def _show_voice_settings(self, **kwargs: Any) -> None:
        manager = self._voice_manager
        manager.apply_enabled(not manager.is_enabled)
        await self._note(
            "Local voice on. Ctrl+R records until you press it again or 10 "
            "seconds pass in quiet. Esc cancels. Audio stays on this machine."
            if manager.is_enabled else "Local voice off. `/voice` turns it on.")

    async def _maybe_handle_mcp_subcommand(self, cmd_args: str) -> bool:
        word = cmd_args.strip().split(" ", 1)[0]
        if word in {"add", "login", "logout"}:
            await self._note(
                "Configure MCP stdio servers in workflow.yml under tools; "
                "this panel changes which tools this session uses.", "info")
            return True
        return await super()._maybe_handle_mcp_subcommand(cmd_args)

    # ---- /status: the copied one prints a cost in dollars ---------------------

    async def _show_status(self, **kwargs: Any) -> None:
        stats = self.app_server.resources.runtime.stats
        info = self._agent.info or {}
        lines = ["## Agent Statistics", ""]
        if info.get("model"):
            lines.append(f"- **Model**: {info['model']} on "
                         f"{info.get('device')}, {info.get('engine')} engine")
        size, counted = self._agent.context
        lines += [
            "- **Context (this conversation)**: "
            f"{'' if counted else 'about '}{format_count_markdown(size)}",
            f"- **Turns**: {format_count_markdown(stats.steps)}",
            "- **Prompt Tokens Used** (since OVAT started): "
            f"{format_count_markdown(stats.session_prompt_tokens)}",
            "- **Completion Tokens Used**: "
            f"{format_count_markdown(stats.session_completion_tokens)}",
            "- **Total Tokens Used**: "
            f"{format_count_markdown(stats.session_total_llm_tokens)}",
            "- **Last Turn Tokens**: "
            f"{format_count_markdown(stats.last_turn_total_tokens)}"]
        message = UserCommandMessage("\n".join(lines))
        message.add_class("agent-statistics")
        await self._mount_and_scroll(message)

    # ---- OVAT's slash commands (names match ovat.agentic.commands) -----------

    async def _cmd_tools(self, **kwargs: Any) -> None:
        await self._note(agent_text.tools_markdown(self._agent.info or {}))

    async def _cmd_agents(self, **kwargs: Any) -> None:
        from ovat.tui.agents_screen import AgentsScreen
        self.push_screen(AgentsScreen(self._agent))

    async def _cmd_ask(self, cmd_args: str = "", **kwargs: Any) -> None:
        name, _, task = cmd_args.partition(" ")
        task = task.strip()
        if not name or not task:
            await self._note("Usage: `/ask <subagent> <task>`", "warn")
            return
        known = [x["name"] for x in (self._agent.info or {}).get(
            "subagents", [])]
        if name not in known:
            await self._note(
                f"No subagent named `{name}`. "
                + (f"This workflow has: {', '.join(known)}." if known
                   else "This workflow has no subagents."), "warn")
            return
        # The server sends "@name task" straight to that subagent, and shows
        # that line as the person's message; the echo of /ask would be a
        # second line for the same thing.
        echo = kwargs.get("command_message")
        if echo is not None:
            await echo.remove()
        await self._handle_user_message(f"@{name} {task}")

    async def _cmd_serve(self, cmd_args: str = "", **kwargs: Any) -> None:
        word = cmd_args.strip().lower()
        if word == "stop":
            if self._agent.serving:
                self._agent.stop_server()
                await self._note("Stopping the A2A server.")
            else:
                await self._note("The A2A server is not running.")
        elif word in ("", "start"):
            self._agent.start_server()
        else:
            await self._note(
                f"`/serve {cmd_args.strip()}` is not a command. Use `/serve` "
                f"to start the A2A server and `/serve stop` to stop it.",
                "warn")
        self.set_timer(1.0, self._update_bar)

    async def _cmd_engine(self, cmd_args: str = "", **kwargs: Any) -> None:
        engine = cmd_args.strip()
        if engine not in agent_text.ENGINES:
            await self._note(f"Engines: {', '.join(agent_text.ENGINES)}",
                             "warn")
            return
        await self._note(f"Switching to the {engine} engine.")
        await self._rebuild(self._handle.switch_engine(engine))

    async def _cmd_workflow(self, cmd_args: str = "", **kwargs: Any) -> None:
        path = cmd_args.strip()
        if not path:
            await self._note("Usage: `/workflow path/to/workflow.yml`", "warn")
            return
        await self._rebuild(self._handle.switch_workflow(path))

    async def _cmd_trust(self, **kwargs: Any) -> None:
        from ovat.agentic import trust
        cwd = self.app_server.cwd
        trust.decide(cwd, "trust_cwd")
        found = s.find_workflow(cwd)
        if found is None:
            await self._note("This folder is trusted. It has no workflow.yml "
                             "to load.")
            return
        await self._note(f"This folder is trusted. Loading "
                         f"`{os.path.basename(found)}`.")
        await self._rebuild(self._handle.switch_workflow(found))

    async def _rebuild(self, switching) -> None:
        """Run a switch on the server handle; the banner shows the agent is
        loading until the server reports it ready (or says why not)."""
        try:
            await switching
        except Exception as exc:
            await self._note(f"Could not switch: {exc}", "warn")
            return
        self._refresh_banner()

    async def _cmd_trace(self, **kwargs: Any) -> None:
        await self._note(agent_text.trace_markdown(self._agent.last_trace))

    async def _cmd_yolo(self, **kwargs: Any) -> None:
        """The auto-approve profile, as Shift+Tab switches it, so the
        indicator and the server agree."""
        agents = self.app_server.resources.agents
        on = agents.active.name != "auto-approve"
        await agents.switch("auto-approve" if on else "default")
        self._refresh_profile_widgets()
        await self._note(*agent_text.yolo_text(on))

    async def _cmd_save(self, cmd_args: str = "", **kwargs: Any) -> None:
        await self._note(*agent_text.save_conversation(
            self._agent.agent, self.app_server.cwd, cmd_args))

    async def _cmd_load(self, cmd_args: str = "", **kwargs: Any) -> None:
        msg, kind = agent_text.load_conversation(
            self._agent, self.app_server.cwd, cmd_args)
        if kind == "info":
            self._handle.clear_anchors()
        await self._note(msg, kind)

    async def _cmd_doctor(self, cmd_args: str = "", **kwargs: Any) -> None:
        from ovat.tui.widgets.doctor import DoctorReport
        if cmd_args.strip() == "copy":
            done = [r for r in self.query(DoctorReport)
                    if r.checks is not None]
            if not done:
                await self._note("Nothing to copy yet: run `/doctor` first.")
                return
            copy_text_to_clipboard(
                self, done[-1].report,
                success_message="Copied the doctor report")
            return
        await self._mount_and_scroll(DoctorReport(self._agent.workflow))

    async def _cmd_telemetry(self, **kwargs: Any) -> None:
        from ovat.tui.telemetry import TelemetryView
        # A callable, not the agent: /engine builds a new one.
        session = self._agent
        self.push_screen(TelemetryView(
            agent=lambda: getattr(session, "agent", None)))


# ---- the entry point -----------------------------------------------------------

class CannotOpen(Exception):
    """`--continue` / `--resume` found nothing to open; the text says why."""


async def run_agent(workflow: str | None, *, cwd: str | None = None,
                    session_factory=s.AgentSession,
                    continue_session: bool = False,
                    resume_session_id: str | None = None) -> None:
    """Start the app server, run the app, and leave nothing running.

    The app closes the session on its way out (shutdown_cleanup sends
    `session/stop`); the handle then stops the server task and the agent,
    including the A2A server process `/serve` may have started.
    """
    try:
        session, handle = await start_ovat_app_server(
            workflow, cwd=cwd, session_factory=session_factory,
            continue_session=continue_session,
            resume_session_id=resume_session_id)
    except AppServerResponseError as exc:
        # Nothing saved to continue, or no saved session with that id.
        raise CannotOpen(exc.error.message) from None
    try:
        await _run_app_with_cleanup(OvatAgentApp(session, handle))
    finally:
        await handle.close()


def _trusted_workflow(cwd: str) -> str | None:
    """./workflow.yml, but only in a folder the user trusts.

    building a workflow starts its mcp_stdio commands, so a cloned
    repository must not get to run them just because `ovat` was opened in
    it. naming the file on the command line is an explicit choice and skips
    this check.
    """
    from ovat.agentic import trust
    found = s.find_workflow(cwd)
    if found is None or trust.status(cwd) == "trusted":
        return found
    print(f"{trust.not_loaded_reason(found)} Use /trust inside OVAT, "
          f"`ovat agent --trust`, or name it: "
          f"`ovat agent {os.path.basename(found)}`.",
          file=sys.stderr)
    return None


def _default_workflow(cwd: str) -> str | None:
    """The person's own workflow: `cd` to any project and type `ovat`."""
    from ovat.agentic import trust
    kept = userdata.default_workflow()
    if not kept.is_file():
        return None
    why = (None if trust.status(cwd) == "trusted"
           else trust.needs_trust_anywhere(str(kept)))
    if why is None:
        return str(kept)
    print(f"Your default workflow is not loaded in this folder, because {why}. "
          f"Use /trust inside OVAT or `ovat agent --trust` when you know the "
          f"folder.", file=sys.stderr)
    return None


def run(workflow: str | None = None, *,
        continue_session: bool = False,
        resume_session_id: str | None = None) -> None:
    """Entry point for `ovat agent`."""
    if workflow is None:
        workflow = _trusted_workflow(os.getcwd())
        if workflow is None:
            workflow = _default_workflow(os.getcwd())
    asyncio.run(run_agent(workflow,
                          continue_session=continue_session,
                          resume_session_id=resume_session_id))
