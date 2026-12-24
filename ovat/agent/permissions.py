# ovat/agent/permissions.py
"""Tool and subagent execution permission gating (``allow``, ``ask``, ``deny``).

Tools that read external sources, mutate files, or call remote APIs can
require interactive approval:

    allow  execute immediately
    ask    require interactive approval; deny in headless/non-interactive runs
    deny   never execute

In non-interactive modes (``ovat run``, benchmarks, A2A servers) no approver
is attached to the event bus, so ``ask`` evaluates to denial with an explanatory
message. In interactive sessions, ``ApprovalBroker.request()`` blocks the agent
worker thread until the UI resolves or cancels pending requests.
"""
import ipaddress
import itertools
import threading
from dataclasses import dataclass, field
from typing import Callable, Iterable
from urllib.parse import urlparse

from ovat.tools.project import ASK_BY_DEFAULT

ALLOW, ASK, DENY = "allow", "ask", "deny"
PERMISSIONS = (ALLOW, ASK, DENY)

# Decisions a person can give.
ONCE = "once"              # this call only
SESSION = "session"        # this tool, for the rest of the session
ALWAYS = "always"          # this tool, in this project, saved for next time
REFUSE = "deny"            # not this time


# Reasons that make one call its own question: an answer to one of them is
# never kept for the session or the project, however the person answers.
PER_CALL_REASONS = ("modifying sensitive file", "reading sensitive file",
                    "fetching from this machine")


def is_loopback(url: str) -> bool:
    """True for a URL on this machine (localhost, 127.x, ::1). The parsed
    host, never a substring: "localhost" is also in localhost.example.com."""
    host = (urlparse(url).hostname or "").rstrip(".").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def default_permission(kind: str, url: str | None = None,
                       name: str | None = None) -> str:
    """The permission a tool gets when the workflow names none.

    Anything that sends data off this machine asks; everything that stays
    local is allowed, which keeps every existing workflow working as before.
    The one local exception: the coding tools that change files or run
    commands (`name` says which builtin) ask, because a model that is wrong
    about a command costs the person their files.
    """
    if kind == "builtin" and name in ASK_BY_DEFAULT:
        return ASK
    if kind == "api":
        return ASK
    if kind in ("a2a", "mcp_http", "mcp_sse"):
        return ALLOW if url and is_loopback(url) else ASK
    return ALLOW


def gate(bus, name: str, arguments: dict, permission: str,
         reason: str = "") -> str | None:
    """None to go ahead, or the "Error: ..." sentence the model reads.

    `bus` is the agent's EventBus; its `approver`, when set, is called as
    approver(name, arguments, reason) -> bool and may block.
    """
    if permission == ALLOW:
        return None
    if permission == DENY:
        return (f"Error: {name} is not allowed in this workflow "
                f"(permission: deny). Answer without it.")
    approver = getattr(bus, "approver", None)
    if approver is None:
        return (f"Error: {name} needs a person's approval, and there is no "
                f"one to ask here. Run it from `ovat agent`, or set "
                f"permission: allow for it in the workflow.")
    try:
        allowed = approver(name, arguments, reason)
    except Exception:
        allowed = False
    if allowed:
        return None
    return (f"Error: the user did not allow {name} this time. Do not try "
            f"it again; answer without it, or ask the user.")


@dataclass
class ApprovalRequest:
    id: int
    tool: str
    arguments: dict
    reason: str = ""
    decision: str | None = None
    agent: str = ""            # the subagent asking, "" for the main agent
    agent_call: str = ""       # its delegate call's id
    _done: threading.Event = field(default_factory=threading.Event,
                                   repr=False)


class ApprovalBroker:
    """Asks a person, from the worker thread, through whatever UI is listening.

    `on_request(request)` is called on the WORKER thread when a request is
    opened; the UI must hand it to its own thread and later call
    resolve(request.id, decision) from anywhere.
    """

    def __init__(self, on_request: Callable[[ApprovalRequest], None]
                 | None = None, timeout: float | None = 600.0,
                 always: Iterable[str] = (),
                 on_always: Callable[[str], None] | None = None):
        self.on_request = on_request
        # Called (on the thread that ended it) when a request ends with no one
        # answering: the wait timed out, or the turn or a subagent was
        # cancelled. A UI that is still showing the question can close it.
        self.on_finish: Callable[[ApprovalRequest], None] | None = None
        self.timeout = timeout
        self.auto_approve = False            # /yolo: every ask is a yes
        # Tools a person said "always allow" to, in this project: loaded from
        # ~/.ovat/permissions.json (ovat/agentic/rules.py, never the project
        # folder) by whoever builds an INTERACTIVE session
        # (ovat/agentic/session.py), and saved through `on_always` when one
        # more is added. Only a broker has this, so a run with no person to
        # ask never sees it: gate() still says no there.
        self._always_allowed: set[str] = set(always)
        self.on_always = on_always
        self._session_allowed: set[str] = set()
        self._open: dict[int, ApprovalRequest] = {}
        self._lock = threading.Lock()
        self._ids = itertools.count(1)

    def __call__(self, tool: str, arguments: dict, reason: str = "") -> bool:
        """The approver signature permissions.gate() expects."""
        sensitive = reason.startswith(PER_CALL_REASONS)
        with self._lock:
            if not sensitive and (
                self.auto_approve
                or tool in self._session_allowed
                or tool in self._always_allowed
            ):
                return True
        if self.on_request is None:
            return False
        from ovat.agent.events import CURRENT_SUBAGENT
        agent, agent_call = CURRENT_SUBAGENT.get()
        request = ApprovalRequest(next(self._ids), tool, dict(arguments),
                                  reason, agent=agent, agent_call=agent_call)
        with self._lock:
            self._open[request.id] = request
        try:
            self.on_request(request)
        except Exception:
            self._finish(request, REFUSE)
        # A person who walked away is a no, not a thread stuck forever.
        if not request._done.wait(self.timeout):
            self._finish(request, REFUSE)
        if not sensitive and request.decision == SESSION:
            with self._lock:
                self._session_allowed.add(tool)
        elif not sensitive and request.decision == ALWAYS:
            with self._lock:
                self._always_allowed.add(tool)
            if self.on_always is not None:
                try:
                    self.on_always(tool)
                except Exception:
                    pass        # Caller's on_always callback handles any user notification.
        return request.decision in (ONCE, SESSION, ALWAYS)

    def resolve(self, request_id: int, decision: str) -> bool:
        """Answer an open request. False if it was already answered."""
        with self._lock:
            request = self._open.get(request_id)
        if request is None:
            return False
        return self._finish(request, decision, by_person=True)

    def cancel_all(self) -> None:
        """Deny everything still open (the turn was cancelled)."""
        with self._lock:
            pending = list(self._open.values())
        for request in pending:
            self._finish(request, REFUSE)

    def cancel_for_call(self, call_id: str) -> None:
        """Deny open requests belonging to one subagent delegate call."""
        if not call_id:
            return
        with self._lock:
            pending = [r for r in self._open.values()
                       if r.agent_call == call_id]
        for request in pending:
            self._finish(request, REFUSE)

    def pending(self) -> list[ApprovalRequest]:
        with self._lock:
            return list(self._open.values())

    def forget_session_grants(self) -> None:
        with self._lock:
            self._session_allowed.clear()

    def _finish(self, request: ApprovalRequest, decision: str,
                by_person: bool = False) -> bool:
        with self._lock:
            if self._open.pop(request.id, None) is None:
                return False
        request.decision = decision
        request._done.set()
        if not by_person and self.on_finish is not None:
            try:
                self.on_finish(request)
            except Exception:
                pass            # the UI's notice must never break the agent
        return True
