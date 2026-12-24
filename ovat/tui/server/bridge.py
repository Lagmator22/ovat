# ovat/tui/server/bridge.py
"""OVAT's agent events, translated into the history events the copied TUI
renders (ovat/tui/vibe/app_server/events.py and models.py).

The copied event handler draws tool calls, results and answers from
PublicEffectEntry / PublicMessageEntry objects. OVAT's agent reports
tool_started / tool_ended / subagent_status / remote_status and a final
answer. This is the one place that maps one onto the other, so the copied
widgets stay unchanged.

The app server (ovat/tui/server/projector.py) uses it to fill the session it
publishes: it sets `session_id` and `turn_id` so every entry names the
conversation and the turn it belongs to.
"""
import itertools
import re
import time

from ovat.agent.events import (REMOTE_STATUS, SUBAGENT_STATUS, TOOL_ENDED,
                               TOOL_STARTED, Event)
from ovat.tui.vibe.app_server._effect_models import (
    FileEditEffectDetail, FileEditEffectInput, FileEditEffectOutput,
    FileReadEffectDetail, FileReadEffectInput, FileReadEffectOutput,
    FileSearchEffectDetail, FileSearchEffectInput, FileSearchEffectMatch,
    FileSearchEffectOutput, FileWriteEffectDetail, FileWriteEffectInput,
    FileWriteEffectOutput, GenericEffectDetail, ShellEffectDetail,
    ShellEffectInput, ShellEffectOutput, SubagentEffectDetail,
    SubagentEffectInput, TodoEffectDetail, TodoEffectInput, TodoEffectItem,
    TodoEffectOutput, UserQuestionEffectDetail, WebFetchEffectDetail,
    WebFetchEffectInput, WebFetchEffectOutput, WebSearchEffectDetail,
    WebSearchEffectInput, WebSearchEffectOutput, WebSearchEffectSource)
from ovat.tui.vibe.app_server.events import (HistoryEntryAdded,
                                             HistoryEntryUpdated)
from ovat.tui.vibe.app_server.models import (CompletedEffectState,
                                             FailedEffectState,
                                             JsonPatchOperation,
                                             PublicEffectEntry,
                                             PublicEntryGenerationStatus,
                                             PublicError, PublicMessageEntry,
                                             PublicReasoningEntry,
                                             QuestionChoice,
                                             RunningEffectState,
                                             SkippedEffectState,
                                             TextContentBlock, UserQuestion,
                                             UserQuestionRequest)
from ovat.tui.vibe.utils.tool_presentation import (EffectCallDisplay,
                                                   EffectResultDisplay)

SESSION_ID = "ovat"

# (running verb, settled verb, status line) per built-in tool.
_WORDS = {
    "search_docs": ("Searching", "Searched", "Searching docs"),
    "transcribe": ("Transcribing", "Transcribed", "Transcribing audio"),
    "describe_image": ("Looking at", "Looked at", "Looking at an image"),
    # Built-in coding tools matching the frontend's presentation labels.
    "read_file": ("Reading", "Read", "Reading file"),
    "write_file": ("Creating", "Created", "Writing file"),
    "edit": ("Editing", "Edited", "Editing files"),
    "grep": ("Searching", "Searched", "Searching files"),
    "list_files": ("Listing", "Listed", "Listing files"),
    "shell": ("Running", "Ran", "Running command"),
    # Structured helper and web tools using the same verb-tuple format.
    "todo": ("Updating", "Updated", "Managing todos"),
    "ask_user": ("Asking", "Asked", "Waiting for user input"),
    "web_fetch": ("Fetching", "Fetched", "Fetching URL"),
    "web_search": ("Searching", "Searched", "Searching the web"),
}

# The prompt widget expects at least two options per question (adding an "Other"
# free-text entry automatically). Pad short choice lists so any question opens.
_PADDING = ("Not sure", "Skip")


def question_request(question: str, choices: list[str]) -> UserQuestionRequest:
    """Build a ``UserQuestionRequest`` wire payload for ``tui/server/questions.py``."""
    labels = [c[:60] for c in choices]
    for pad in _PADDING:
        if len(labels) >= 2:
            break
        if pad not in labels:
            labels.append(pad)
    return UserQuestionRequest(questions=[UserQuestion(
        question=question, options=[QuestionChoice(label=x) for x in labels])])


def _now_ms() -> int:
    return int(time.time() * 1000)


def _first_arg(arguments: dict) -> str:
    if not arguments:
        return ""
    value = next(iter(arguments.values()))
    text = " ".join(_TERMINAL_CONTROL.sub("", str(value)).split())
    return text if len(text) <= 80 else text[:79] + "…"


def _coding_detail(name: str, a: dict, display):
    """The TUI effect card for a coding tool call, from its arguments."""
    try:
        if name == "read_file":
            return FileReadEffectDetail(
                tool_name=name, display=display, input=FileReadEffectInput(
                    file_path=str(a.get("file_path", "")),
                    offset=a.get("offset"),
                    limit=a.get("limit") or FileReadEffectInput.DEFAULT_LIMIT))
        if name == "write_file":
            return FileWriteEffectDetail(
                tool_name=name, display=display, input=FileWriteEffectInput(
                    file_path=str(a.get("file_path", "")),
                    content=str(a.get("content", ""))))
        if name == "edit":
            return FileEditEffectDetail(
                tool_name=name, display=display, input=FileEditEffectInput(
                    file_path=str(a.get("file_path", "")),
                    old_string=str(a.get("old_string", "")),
                    new_string=str(a.get("new_string", "")),
                    replace_all=bool(a.get("replace_all", False))))
        if name == "grep":
            return FileSearchEffectDetail(
                tool_name=name, display=display, input=FileSearchEffectInput(
                    pattern=str(a.get("pattern", "")),
                    path=str(a.get("path") or "."),
                    max_matches=a.get("max_matches")))
        if name == "shell":
            return ShellEffectDetail(
                tool_name=name, display=display,
                input=ShellEffectInput(command=str(a.get("command", ""))))
        if name == "todo":
            todos = a.get("todos")
            return TodoEffectDetail(
                tool_name=name, display=display, input=TodoEffectInput(
                    action=str(a.get("action", "")),
                    todos=[TodoEffectItem(**t) for t in todos]
                    if isinstance(todos, list) else None))
        if name == "ask_user":
            return UserQuestionEffectDetail(
                tool_name=name, display=display, input=question_request(
                    str(a.get("question", "")),
                    [str(c) for c in a.get("choices") or []]))
        if name == "web_fetch":
            return WebFetchEffectDetail(
                tool_name=name, display=display, input=WebFetchEffectInput(
                    url=str(a.get("url", "")), timeout=a.get("timeout")))
        if name == "web_search":
            return WebSearchEffectDetail(
                tool_name=name, display=display, input=WebSearchEffectInput(
                    query=str(a.get("query", ""))))
    except (ValueError, TypeError):
        # A model that sends a number where a string belongs still gets a
        # card, just the generic one.
        return None
    return None


def _coding_output(shown: dict):
    """The TUI output model for what a coding tool reported, or None."""
    kind = shown.get("kind")
    if kind == "shell":
        stdout, stderr = shown.get("stdout", ""), shown.get("stderr", "")
        output = ShellEffectOutput(
            stdout=stdout, stderr=stderr, output=stdout + (
                ("\n" if stdout and not stdout.endswith("\n") and stderr
                 else "") + stderr),
            truncated=bool(shown.get("truncated")))
    elif kind == "edit":
        output = FileEditEffectOutput(
            file=shown["file"], old_string=shown.get("old_string"),
            new_string=shown.get("new_string"), occurrences=shown.get(
                "occurrences") or [])
    elif kind == "write_file":
        output = FileWriteEffectOutput(
            file_path=shown["file_path"], content=shown.get("content", ""),
            file_existed=bool(shown.get("file_existed")),
            previous_content=shown.get("previous_content"))
    elif kind == "read_file":
        output = FileReadEffectOutput(
            file_path=shown["file_path"], content=shown.get("content", ""),
            num_lines=shown.get("num_lines", 0),
            start_line=shown.get("start_line", 1),
            requested_offset=shown.get("requested_offset"),
            requested_limit=shown.get("requested_limit"),
            total_lines=shown.get("total_lines"),
            was_truncated=bool(shown.get("was_truncated")))
    elif kind == "grep":
        output = FileSearchEffectOutput(
            matches=shown.get("matches", ""),
            match_count=shown.get("match_count", 0),
            was_truncated=bool(shown.get("was_truncated")),
            parsed_matches=[FileSearchEffectMatch(**m) for m in
                            shown.get("parsed_matches") or []])
    elif kind == "todo":
        output = TodoEffectOutput(
            todos=[TodoEffectItem(**t) for t in shown.get("todos") or []])
    elif kind == "web_fetch":
        output = WebFetchEffectOutput(
            url=shown["url"], content=shown.get("content", ""),
            content_type=shown.get("content_type", "text/plain"),
            was_truncated=bool(shown.get("was_truncated")))
    elif kind == "web_search":
        output = WebSearchEffectOutput(
            query=shown.get("query", ""), answer=shown.get("answer", ""),
            sources=[WebSearchEffectSource(**x) for x in
                     shown.get("sources") or []])
    else:
        # ask_user renders its answer in the settled card line rather than a
        # structured result model.
        return None
    return output.model_dump(mode="json", by_alias=True)


def _coding_text(shown: dict) -> str:
    """A short plain line for the settled card: what the tool did."""
    kind = shown.get("kind")
    if kind == "shell":
        return shown.get("command", "")
    if kind == "grep":
        n = shown.get("match_count", 0)
        return f"{shown.get('pattern', '')} ({n} match{'' if n == 1 else 'es'})"
    if kind == "list_files":
        n = shown.get("count", 0)
        return f"{n} file{'' if n == 1 else 's'} in {shown.get('path', '.')}"
    if kind == "read_file":
        n = shown.get("num_lines", 0)
        return f"{n} line{'' if n == 1 else 's'} from {shown['file_path']}"
    if kind == "todo":
        n = len(shown.get("todos") or [])
        return f"{n} todo{'' if n == 1 else 's'}"
    if kind == "web_fetch":
        return shown.get("url", "")
    if kind == "web_search":
        n = len(shown.get("sources") or [])
        return f"{shown.get('query', '')} ({n} result{'' if n == 1 else 's'})"
    if kind == "ask_user":
        return ("no answer" if shown.get("cancelled")
                else shown.get("answer", ""))
    return shown.get("file") or shown.get("file_path") or ""


_TERMINAL_CONTROL = re.compile(
    r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"      # OSC ... BEL or ST
    r"|\x1b\[[0-?]*[ -/]*[@-~]"                  # CSI ... final byte
    r"|\x1b[@-Z\\-_]"                           # two-byte escapes
    r"|[\x00-\x08\x0b-\x1f\x7f-\x9f]")          # other C0, DEL and C1


def _one_line(text: str, limit: int = 120) -> str:
    """A message as one plain line cut to fit a card header. The text can come
    from a remote agent, and Textual passes escape bytes through to the
    terminal, so escape sequences and control characters are dropped."""
    line = " ".join(_TERMINAL_CONTROL.sub("", str(text)).split())
    return line if len(line) <= limit else line[:limit - 1] + "…"


class Bridge:
    def __init__(self, session_id: str = SESSION_ID, first_id: int = 1) -> None:
        self.session_id = session_id
        # Active turn ID for subsequent history entries (None outside a turn).
        self.turn_id: str | None = None
        self._entries: dict[str, PublicEffectEntry] = {}
        # The progress lines of each running call, kept for its settled card.
        self._progress: dict[str, list[str]] = {}
        self._ids = itertools.count(first_id)
        self._last_running: str | None = None

    def running(self, tool: str) -> PublicEffectEntry | None:
        """The newest tool call still running under this name, if any."""
        for entry in reversed(list(self._entries.values())):
            if entry.title == tool:
                return entry
        return None

    # ---- tools ---------------------------------------------------------------

    def _detail(self, name: str, kind: str, arguments: dict):
        if kind in ("subagent", "a2a"):
            agent = _TERMINAL_CONTROL.sub(
                "", str(arguments.get("agent") or name))
            task = _TERMINAL_CONTROL.sub("", str(
                arguments.get("task") or arguments.get("message") or ""))
            display = EffectCallDisplay(
                summary=f"{agent}: {task}", verb="Delegating to",
                message=agent, settled_verb="Delegated to",
                settled_message=agent, status_text=f"Delegating to {agent}")
            return SubagentEffectDetail(
                tool_name=name, display=display, agent_name=agent,
                input=SubagentEffectInput(task=task, agent=agent))
        verb, settled, status = _WORDS.get(
            name, ("Calling", "Called", f"Calling {name}"))
        message = _first_arg(arguments) or name
        display = EffectCallDisplay(
            summary=f"{name}({message})", verb=verb, message=message,
            settled_verb=settled, settled_message=message, status_text=status)
        if name == "search_docs":
            return FileSearchEffectDetail(tool_name=name, display=display)
        if name in ("transcribe", "describe_image"):
            return FileReadEffectDetail(tool_name=name, display=display)
        coding = _coding_detail(name, arguments, display)
        if coding is not None:
            return coding
        return GenericEffectDetail(tool_name=name, display=display,
                                   input=arguments or None)

    def tool_started(self, event: Event, kind: str) -> HistoryEntryAdded:
        d = event.data
        call_id = d.get("call_id") or f"call-{next(self._ids)}"
        detail = self._detail(d.get("name", "tool"), kind,
                              d.get("arguments") or {})
        if isinstance(detail, SubagentEffectDetail) and not detail.child_session_id:
            detail = detail.model_copy(update={"child_session_id": f"child-{call_id}"})
        entry = PublicEffectEntry(
            id=call_id, session_id=self.session_id, turn_id=self.turn_id,
            created_at=_now_ms(), updated_at=_now_ms(),
            generation_status=PublicEntryGenerationStatus.IN_PROGRESS,
            title=d.get("name", "tool"),
            detail=detail,
            state=RunningEffectState())
        self._entries[call_id] = entry
        self._last_running = call_id
        return HistoryEntryAdded(entry=entry)

    def tool_ended(self, event: Event) -> HistoryEntryUpdated | None:
        d = event.data
        previous = self._entries.pop(d.get("call_id"), None)
        if previous is None:
            return None
        original = previous
        status = d.get("status", "ok")
        duration_ms = float(d.get("duration_s") or 0) * 1000
        display = previous.detail.display
        shown = d.get("display") or {}
        # A failed call has no output to show, except a command that ran and
        # exited badly: its stdout and stderr are the point.
        has_output = shown and (not shown.get("failed")
                                or shown.get("kind") == "shell")
        output = _coding_output(shown) if has_output else None
        # What a delegated call showed while it ran, and a preview of what it
        # answered, stay on the settled card (unfolded with the card).
        body = "\n".join(self._progress.pop(previous.id, []))
        preview = _TERMINAL_CONTROL.sub("", shown.get("preview") or "")
        if preview:
            body += ("\n\n" if body else "") + preview
        if status == "ok":
            message = _coding_text(shown) or display.settled_message \
                or display.message or ""
            state = CompletedEffectState(
                duration_ms=duration_ms, output=output, output_text=body,
                display=EffectResultDisplay(
                    success=True, verb=display.settled_verb, message=message))
        elif status == "denied":
            state = SkippedEffectState(
                reason="not allowed",
                display=EffectResultDisplay(success=False, verb="Skipped",
                                             message="not allowed"))
        else:
            # A coding tool says why in its own sentence ("Error: ...").
            reason = shown.get("error") or f"{previous.title} failed"
            state = FailedEffectState(
                duration_ms=duration_ms, output=output, output_text=body,
                error=PublicError(message=reason),
                display=EffectResultDisplay(success=False, verb="Failed",
                                            message=reason if shown.get(
                                                "error") else previous.title))
            # The client builds a failed card's header from the call's own
            # settled wording whenever it has one ("Delegated to researcher"),
            # so that wording must say failed too.
            if display.settled_message is not None:
                detail = previous.detail.model_copy(update={
                    "display": display.model_copy(update={
                        "settled_verb": "Failed",
                        "settled_message": (_one_line(reason)
                                            if shown.get("error")
                                            else display.settled_message)})})
                previous = previous.model_copy(update={"detail": detail})
        entry = previous.model_copy(update={
            "state": state, "updated_at": _now_ms(),
            "generation_status": PublicEntryGenerationStatus.COMPLETED})
        if self._last_running == entry.id:
            self._last_running = None
        return HistoryEntryUpdated(previous=original, entry=entry, patch=[])

    def progress(self, event: Event) -> HistoryEntryUpdated | None:
        """A subagent's or remote agent's progress line, shown under the
        running call that started it."""
        d = event.data
        call_id = d.get("call_id") or self._last_running
        previous = self._entries.get(call_id) if call_id else None
        if previous is None:
            return None
        text = _TERMINAL_CONTROL.sub("", f"{d.get('agent')}: {d.get('text')}")
        lines = self._progress.setdefault(previous.id, [])
        separator = "\n" if lines else ""
        lines.append(text)
        return HistoryEntryUpdated(
            previous=previous, entry=previous,
            patch=[JsonPatchOperation(op="append", path="/state/outputText",
                                      value=separator + text)])

    def convert(self, event: Event, kinds: dict[str, str]):
        """The history event for one agent event, or None."""
        if event.type == TOOL_STARTED:
            kind = event.data.get("kind") or kinds.get(
                event.data.get("name"), "builtin")
            return self.tool_started(event, kind)
        if event.type == TOOL_ENDED:
            return self.tool_ended(event)
        if event.type in (SUBAGENT_STATUS, REMOTE_STATUS):
            return self.progress(event)
        return None

    # ---- answers -------------------------------------------------------------

    def answer(self, text: str, status: PublicEntryGenerationStatus = (
               PublicEntryGenerationStatus.COMPLETED)) -> HistoryEntryAdded:
        entry = PublicMessageEntry(
            id=f"msg-{next(self._ids)}", session_id=self.session_id,
            turn_id=self.turn_id, created_at=_now_ms(),
            updated_at=_now_ms(), generation_status=status,
            role="assistant", content=[TextContentBlock(text=text)])
        return HistoryEntryAdded(entry=entry)

    def reasoning(self, text: str, status: PublicEntryGenerationStatus = (
                  PublicEntryGenerationStatus.COMPLETED)) -> HistoryEntryAdded:
        """What a thinking model reasoned before it answered."""
        entry = PublicReasoningEntry(
            id=f"reasoning-{next(self._ids)}", session_id=self.session_id,
            turn_id=self.turn_id, created_at=_now_ms(),
            updated_at=_now_ms(), generation_status=status,
            text=text)
        return HistoryEntryAdded(entry=entry)
