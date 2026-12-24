# ovat/agent/questions.py
"""Interactive user-question broker for the ``ask_user`` tool.

Mirrors ``ApprovalBroker`` in ``permissions.py``: the agent worker thread
blocks in ``request()`` until the UI calls ``resolve()`` with the answer text
or cancels pending prompts (returning ``None``). Headless contexts without a
``QuestionBroker`` attached to ``bus.asker`` return immediately so non-interactive
runs never hang waiting for input.
"""
import itertools
import threading
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class QuestionRequest:
    id: int
    question: str
    choices: list[str]
    answer: str | None = None         # None: nobody answered (cancelled)
    agent: str = ""                   # the subagent asking, "" for the main agent
    agent_call: str = ""              # its delegate call's id
    _done: threading.Event = field(default_factory=threading.Event,
                                   repr=False)


class QuestionBroker:
    """`on_request(request)` runs on the WORKER thread when a question
    opens; the UI hands it to its own thread and later calls
    resolve(request.id, answer) from anywhere."""

    def __init__(self, on_request: Callable[[QuestionRequest], None]
                 | None = None, timeout: float | None = 1800.0):
        self.on_request = on_request
        # Called when a question ends with no one answering (timeout, turn or
        # subagent cancelled), so a UI still showing it can close it.
        self.on_finish: Callable[[QuestionRequest], None] | None = None
        self.timeout = timeout
        self._open: dict[int, QuestionRequest] = {}
        self._lock = threading.Lock()
        self._ids = itertools.count(1)

    def __call__(self, question: str, choices: list[str]) -> str | None:
        """The asker signature ask_user expects. May block."""
        if self.on_request is None:
            return None
        from ovat.agent.events import CURRENT_SUBAGENT
        agent, agent_call = CURRENT_SUBAGENT.get()
        request = QuestionRequest(next(self._ids), question, list(choices),
                                  agent=agent, agent_call=agent_call)
        with self._lock:
            self._open[request.id] = request
        try:
            self.on_request(request)
        except Exception:
            self._finish(request, None)
        # A person who walked away is "no answer", not a thread stuck forever.
        if not request._done.wait(self.timeout):
            self._finish(request, None)
        return request.answer

    def resolve(self, request_id: int, answer: str | None) -> bool:
        """Answer an open question (None = cancelled). False if it was
        already closed."""
        with self._lock:
            request = self._open.get(request_id)
        if request is None:
            return False
        return self._finish(request, answer, by_person=True)

    def cancel_all(self) -> None:
        """No answer for everything still open (the turn was cancelled)."""
        with self._lock:
            pending = list(self._open.values())
        for request in pending:
            self._finish(request, None)

    def cancel_for_call(self, call_id: str) -> None:
        """No answer for open questions belonging to one subagent call."""
        if not call_id:
            return
        with self._lock:
            pending = [r for r in self._open.values()
                       if r.agent_call == call_id]
        for request in pending:
            self._finish(request, None)

    def pending(self) -> list[QuestionRequest]:
        with self._lock:
            return list(self._open.values())

    def _finish(self, request: QuestionRequest, answer: str | None,
                by_person: bool = False) -> bool:
        with self._lock:
            if self._open.pop(request.id, None) is None:
                return False
        request.answer = answer
        request._done.set()
        if not by_person and self.on_finish is not None:
            try:
                self.on_finish(request)
            except Exception:
                pass            # the UI's notice must never break the agent
        return True
