# ovat/tui/server/questions.py
"""Interactive user questions mapped to ``user_input`` JSON-RPC callbacks.

When ``ask_user`` invokes ``QuestionBroker``, the agent worker thread blocks
until the TUI returns a ``callback/result`` containing a ``UserQuestionResult``
(or cancels cleanly on Esc).
"""
from __future__ import annotations

from dataclasses import dataclass

from pydantic import TypeAdapter

from ovat.agent.questions import QuestionRequest
from ovat.tui.server.approvals import _child_status, _unblock
from ovat.tui.server.bridge import question_request
from ovat.tui.server.projector import now_ms
from ovat.tui.server.rpc import RpcError
from ovat.tui.vibe.app_server.models import (BlockedSessionStatus,
                                             CallbackOutput,
                                             OpenCallbackState,
                                             PublicCallbackEntry,
                                             PublicEntryGenerationStatus,
                                             UserInputCallbackDetail,
                                             UserInputCallbackOutput)
from ovat.tui.vibe.app_server.protocol import (CallbackCallParams,
                                               CallbackCallResponse,
                                               CallbackResultParams,
                                               ProtocolErrorCode)

PREFIX = "question-"
_OUTPUT = TypeAdapter(CallbackOutput)


@dataclass
class _Open:
    request: QuestionRequest
    callback_id: str
    answer: dict | None = None
    child_id: str | None = None


class Questions:
    def __init__(self, ctx) -> None:
        self._ctx = ctx
        self._open: dict[str, _Open] = {}
        self._closed: set[str] = set()

    @staticmethod
    def owns(callback_id: str) -> bool:
        return callback_id.startswith(PREFIX)

    # ---- the broker asks -------------------------------------------------------

    def _broker_finished(self, request: QuestionRequest) -> None:
        """The broker ended a question nobody answered (timeout, turn or
        subagent cancelled); close it on the server's own loop."""
        try:
            self._ctx.loop.call_soon_threadsafe(
                self.cancel, f"{PREFIX}{request.id}",
                "No answer was given, so the agent was told nobody answered",
                True)
        except RuntimeError:
            pass                    # the loop is closed: the server is gone

    def request(self, request: QuestionRequest) -> None:
        ctx = self._ctx
        ctx.agent.questions.on_finish = self._broker_finished
        projector = ctx.projector
        broker = ctx.agent.questions
        if projector is None or ctx.rpc is None:
            broker.resolve(request.id, None)
            return
        if "user_input" not in ctx.capabilities.callback_kinds:
            broker.resolve(request.id, None)
            projector.warning(
                "The agent wanted to ask you a question, and this client "
                "cannot show one. It was told nobody answered.")
            return
        callback_id = f"{PREFIX}{request.id}"
        running = projector.bridge.running("ask_user")
        asked = question_request(request.question, request.choices)
        stamp = now_ms()
        child_id = f"child-{request.agent_call}" if request.agent_call else None
        if child_id not in projector.child_sessions:
            child_id = None
        _child_status(projector, child_id, BlockedSessionStatus(
            active_turn_id=ctx.turns.active_id or "",
            callback_id=callback_id, reason="user_input"))
        entry = PublicCallbackEntry(
            id=f"callback:{callback_id}", session_id=projector.session.id,
            turn_id=ctx.turns.active_id, created_at=stamp, updated_at=stamp,
            generation_status=PublicEntryGenerationStatus.IN_PROGRESS,
            related_entry_id=running.id if running else None,
            callback_id=callback_id,
            title=(f"Subagent {request.agent} has a question"
                   if request.agent else "The agent has a question"),
            detail=UserInputCallbackDetail(
                request=asked,
                related_entry_id=running.id if running else None),
            state=OpenCallbackState())
        self._open[callback_id] = _Open(request, callback_id, child_id=child_id)
        projector.open_callback(entry)
        projector.set_status({
            "type": "blocked", "activeTurnId": ctx.turns.active_id or "",
            "callbackId": callback_id, "reason": "user_input"})
        ctx.rpc.request("callback/call", CallbackCallParams(callback=entry),
                        lambda result, error: self._delivered(
                            callback_id, result, error))

    def _delivered(self, callback_id: str, result, error) -> None:
        accepted = False
        if error is None and result is not None:
            try:
                accepted = CallbackCallResponse.model_validate(
                    result, by_alias=True, by_name=False).accepted
            except Exception:
                accepted = False
        if not accepted:
            self.cancel(callback_id, "The client could not show this question")

    # ---- the person answers ----------------------------------------------------

    def answer(self, params: CallbackResultParams) -> None:
        ctx = self._ctx
        callback_id = params.callback_id
        if callback_id in self._closed:
            raise RpcError(ProtocolErrorCode.CALLBACK_CLOSED,
                           f"Callback is closed: {callback_id}")
        record = self._open.get(callback_id)
        if record is None:
            raise RpcError(ProtocolErrorCode.NOT_FOUND,
                           f"Callback not found: {callback_id}")
        if params.result.error is not None:
            output = {"type": "user_input",
                      "result": {"answers": [], "cancelled": True}}
        else:
            output = params.result.output
        try:
            parsed = _OUTPUT.validate_python(output, by_alias=True,
                                             by_name=False)
        except Exception:
            raise RpcError(ProtocolErrorCode.INVALID_PARAMS,
                           "That is not an answer to a question.")
        if not isinstance(parsed, UserInputCallbackOutput):
            raise RpcError(ProtocolErrorCode.CONFLICT,
                           "Callback answer has the wrong type")
        dumped = parsed.model_dump(mode="json", by_alias=True)
        if record.answer is not None:
            if record.answer == dumped:
                return
            raise RpcError(ProtocolErrorCode.CONFLICT,
                           "Callback already has a different answer")
        result = parsed.result
        text = None
        if not result.cancelled and result.answers:
            text = "; ".join(a.answer for a in result.answers)
        if not ctx.agent.questions.resolve(record.request.id, text):
            # The turn ended (or the wait timed out) before the answer came.
            self._open.pop(callback_id, None)
            self._closed.add(callback_id)
            raise RpcError(ProtocolErrorCode.CALLBACK_CLOSED,
                           f"Callback is closed: {callback_id}")
        record.answer = dumped
        projector = ctx.projector
        projector.close_callback(callback_id, {"status": "answered",
                                               "output": dumped})
        self._open.pop(callback_id, None)
        _unblock(projector, record.child_id, ctx.turns.active_id)
        projector.set_status({"type": "running",
                              "activeTurnId": ctx.turns.active_id or ""})

    # ---- the question went away ------------------------------------------------

    def cancel(self, callback_id: str, reason: str,
               resume: bool = False) -> None:
        record = self._open.pop(callback_id, None)
        if record is None:
            return
        self._closed.add(callback_id)
        self._ctx.agent.questions.resolve(record.request.id, None)
        _unblock(self._ctx.projector, record.child_id,
                 self._ctx.turns.active_id)
        self._ctx.projector.close_callback(callback_id, {
            "status": "cancelled", "reason": reason})
        if resume and self._ctx.turns.active_id and not self._open:
            self._ctx.projector.set_status({
                "type": "running", "activeTurnId": self._ctx.turns.active_id})

    def cancel_all(self, reason: str) -> None:
        for callback_id in list(self._open):
            self.cancel(callback_id, reason)

    def forget(self) -> None:
        self._open.clear()
        self._closed.clear()
