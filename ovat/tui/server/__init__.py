# ovat/tui/server/__init__.py
"""OVAT's JSON-RPC app server backing the terminal client.

The terminal frontend (`ovat/tui/vibe/`) talks exclusively over JSON-RPC via
`AppServerSession` (`ovat/tui/vibe/app_server/session.py`). This package
implements that server over OVAT's `AgentSession` (`ovat/agentic/session.py`)
so frontend modules stay decoupled from agent execution:

    rpc.py         JSON-RPC loop: framing, dispatch, errors, callbacks
    context.py     conversation container: AgentSession and shared state
    projector.py   session events mapped to numbered projector events
    turns.py       turn lifecycle, queue management, completion handling
    approvals.py   ApprovalBroker wired to JSON-RPC callbacks
    shell_runs.py  `!command` execution
    views.py       runtime, config, and statistics snapshots
    methods/       JSON-RPC method handlers
    bridge.py      tool, subagent, and remote status events -> history entries

Imports neither Textual nor network sockets.

`start_ovat_app_server` wires the memory transport, server task, client, and
session inside a single process.
"""
from __future__ import annotations

import asyncio
from importlib.metadata import PackageNotFoundError, version
from typing import Callable

from ovat.agentic.session import AgentSession
from ovat.tui.server.context import ServerContext
from ovat.tui.server.methods import all_routes
from ovat.tui.server.rpc import RpcServer
from ovat.tui.vibe.app_server.client import AppServerClient
from ovat.tui.vibe.app_server.protocol import (ClientCapabilities, ClientInfo,
                                               SessionOptions)
from ovat.tui.vibe.app_server.session import AppServerSession
from ovat.tui.vibe.app_server.transport import memory_transport_pair


class OvatServerHandle:
    """The server side of a running app server. Hold it next to the
    AppServerSession; `close()` is how everything ends."""

    def __init__(self, ctx: ServerContext, server: RpcServer,
                 task: asyncio.Task) -> None:
        self._ctx = ctx
        self._server = server
        self._server_task = task

    @property
    def agent_session(self) -> AgentSession | None:
        """OVAT's own session (the fake one, in tests)."""
        return self._ctx.agent

    @property
    def ready(self) -> bool:
        """The agent is built (False while it builds, or when it could not
        be)."""
        return self._ctx.is_ready

    @property
    def build_error(self) -> str | None:
        """Why there is no agent, when the build failed."""
        return self._ctx.build_error

    @property
    def history(self) -> list:
        """The whole conversation, including what the screen has let go of."""
        projector = self._ctx.projector
        return list(projector.history) if projector is not None else []

    def subscribe(self, listener: Callable[[object], None]
                  ) -> Callable[[], None]:
        """Hear every report the AgentSession makes (Ready, BuildFailed,
        TurnDone, Notice...), on the event loop, after the server has handled
        it. OVAT's own app uses it to keep its banner and bottom bar current.
        Returns the function that stops listening."""
        self._ctx.listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self._ctx.listeners:
                self._ctx.listeners.remove(listener)
        return unsubscribe

    async def switch_engine(self, engine: str) -> None:
        """`/engine`: build the agent again with another engine. Turns wait
        for it; a failure leaves the old agent working."""
        await self._ctx.rebuild(engine=engine)

    async def switch_workflow(self, path: str) -> None:
        """`/workflow`: build the agent from another workflow file."""
        await self._ctx.rebuild(workflow=path)

    def clear_anchors(self) -> None:
        """drop rewind anchors after replacing the agent's memory."""
        self._ctx.anchors.clear()

    @property
    def running(self) -> bool:
        return not self._server_task.done()

    async def close(self) -> None:
        """Stop the server task, close the agent session, leave nothing
        running. Safe to call twice, and after the client closed first."""
        # A server that is already ending (the client sent session/stop) is
        # waited for, not cancelled: cancelling it would cut its shutdown
        # short and leave the agent session half closed.
        if not self._server_task.done() and not self._server.stopping:
            self._server_task.cancel()
        await asyncio.gather(self._server_task, return_exceptions=True)
        await self._ctx.close()


def serve_on_memory(workflow: str | None, *,
                    session_factory: Callable = AgentSession,
                    cwd: str | None = None):
    """Start the server on one end of a memory transport and return the
    client's end with the handle. For callers (and tests) that want to speak
    JSON-RPC themselves; the app uses start_ovat_app_server."""
    loop = asyncio.get_running_loop()
    client_transport, server_transport = memory_transport_pair()
    ctx = ServerContext(workflow, session_factory, cwd, loop)
    server = RpcServer(server_transport, all_routes(), ctx,
                       on_close=ctx.close)
    ctx.rpc = server
    task = loop.create_task(server.serve(), name="ovat-app-server")
    return client_transport, OvatServerHandle(ctx, server, task)


async def start_ovat_app_server(
        workflow: str | None, *,
        session_factory: Callable = AgentSession, cwd: str | None = None,
        continue_session: bool = False, resume_session_id: str | None = None,
        client_info: ClientInfo | None = None,
        capabilities: ClientCapabilities | None = None
) -> tuple[AppServerSession, OvatServerHandle]:
    """Start the server, connect the copied client to it, open a session.

    `session_factory(workflow, sink, cwd=...)` makes the AgentSession; the
    default is the real one, a test passes a fake. Returns the client's
    AppServerSession (what the copied app uses) and the handle to the server.

    Closing: `await session.close()` (it sends `session/stop`), then
    `await handle.close()`.
    """
    client_transport, handle = serve_on_memory(
        workflow, session_factory=session_factory, cwd=cwd)
    client = AppServerClient(client_transport)
    try:
        session = await AppServerSession.start(
            client,
            client_info=client_info or ClientInfo(
                name="ovat-agent", version=_version(), title="OVAT agent",
                entrypoint="cli"),
            capabilities=capabilities or ClientCapabilities(
                callback_kinds=["approval", "user_input"]),
            session_options=SessionOptions(cwd=cwd),
            resume_session_id=resume_session_id,
            continue_session=continue_session)
    except BaseException:
        # Clean up server task and agent session after client initialization fails.
        await client.close()
        await handle.close()
        raise
    return session, handle


def _version() -> str:
    try:
        return version("ovat")
    except PackageNotFoundError:
        return "unknown"
