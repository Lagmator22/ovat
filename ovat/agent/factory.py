# ovat/agent/factory.py
"""Component factory wiring a validated ``WorkflowConfig`` into an agent.

Instantiates providers (LLM, embeddings, RAG retriever), tools, and the
selected agent engine from string configuration keys so backends can be
swapped cleanly via YAML without code changes.
"""
import copy
import logging
import os
from pathlib import Path

from ovat.agent.events import EventBus, observed
from ovat.agent.loop import AgentLoop
from ovat.agent.permissions import default_permission
# AGENT_TYPES is re-exported: the CLI and /config import it from here.
from ovat.config.workflow import AGENT_TYPES, WorkflowConfig  # noqa: F401
from ovat.providers.backend import LLMBackend
from ovat.providers.base import (EmbeddingsProvider, LLMProvider,
                                 RetrieverProvider)
from ovat.providers.llm_ovms import OVMSLLMProvider
from ovat.tools import ask_user as ask_user_tool
from ovat.tools import describe_image as describe_image_tool
from ovat.tools import edit as edit_tool
from ovat.tools import grep as grep_tool
from ovat.tools import list_files as list_files_tool
from ovat.tools import read_file as read_file_tool
from ovat.tools import shell as shell_tool
from ovat.tools import todo as todo_tool
from ovat.tools import web_fetch as web_fetch_tool
from ovat.tools import web_search as web_search_tool
from ovat.tools import write_file as write_file_tool
from ovat.tools.project import project_root
from ovat.tools import search_docs as search_docs_tool
from ovat.tools import transcribe as transcribe_tool


log = logging.getLogger(__name__)


# Built-in tool JSON schemas shown to the model; callables are bound separately
# because search_docs closes over the runtime retriever.
BUILTIN_TOOL_SCHEMAS = {
    "search_docs": search_docs_tool.SCHEMA,
    "transcribe": transcribe_tool.SCHEMA,
    "describe_image": describe_image_tool.SCHEMA,
    "read_file": read_file_tool.SCHEMA,
    "write_file": write_file_tool.SCHEMA,
    "edit": edit_tool.SCHEMA,
    "grep": grep_tool.SCHEMA,
    "list_files": list_files_tool.SCHEMA,
    "shell": shell_tool.SCHEMA,
    "todo": todo_tool.SCHEMA,
    "ask_user": ask_user_tool.SCHEMA,
    "web_fetch": web_fetch_tool.SCHEMA,
    "web_search": web_search_tool.SCHEMA,
}

# How much of AGENTS.md / OVAT.md goes into the prompt. A small local model
# has a small context; a long file would push the actual task out of it.
PROJECT_CONTEXT_FILES = ("AGENTS.md", "OVAT.md")
PROJECT_CONTEXT_CHARS = 12_000


def where_you_are(root) -> str:
    """The machine and the folder, as one block of the system prompt. Models
    guess otherwise: one ran `for i in {1..500}` on cmd.exe, and most spend
    their first steps finding out what a project looks like."""
    import platform
    from ovat.tools.list_files import walk
    windows = os.name == "nt"
    system = {"Darwin": "macOS"}.get(platform.system(), platform.system())
    lines = [f"- System: {system} {platform.release()}, {platform.machine()}",
             "- The shell tool runs " + (
                 "cmd.exe: use Windows commands (dir, type, findstr), or "
                 "powershell -Command \"...\"" if windows else "/bin/sh"),
             f"- Project folder: {root}. Tools take paths relative to it."]
    try:
        head = (Path(root) / ".git" / "HEAD").read_text(encoding="utf-8").strip()
        lines.append("- Git: yes, on branch " + head.split("\n")[0]
                     .removeprefix("ref: refs/heads/")[:60]
                     if head.startswith("ref:") else "- Git: yes")
    except (OSError, UnicodeDecodeError):
        lines.append("- Git: this folder is not a repository")
    top: dict[str, int] = {}
    total = 0
    for rel, _ in walk(Path(root), Path(root)):
        total += 1
        name, slash, _ = rel.partition("/")
        top[name + slash] = top.get(name + slash, 0) + 1
        if total >= 5000:
            break
    # Names come from the project, which may be anybody's: one short line each.
    shown = [f"{name} ({count})" if name.endswith("/") else name
             for name, count in ((" ".join(n.split())[:60], c)
                                 for n, c in sorted(top.items()))]
    lines.append("- In it: " + (", ".join(shown[:60]) or "nothing yet")
                 + (", ..." if len(shown) > 60 else ""))
    return "## Where you are\n\n" + "\n".join(lines)


def compose_system_prompt(config: WorkflowConfig, root=None) -> str | None:
    """The agent's system prompt, plus the project's own instructions when
    `agent.project_context` is on.

    One place for it: build_agent, and the session's "new conversation",
    both ask here, so a /clear keeps the project context. Read at call time
    (not cached) so an edit to AGENTS.md shows up on the next build.
    """
    prompt = config.agent.system_prompt
    if not config.agent.project_context:
        return prompt
    root = root or project_root()
    parts = []
    for name in PROJECT_CONTEXT_FILES:
        try:
            with (root / name).open(encoding="utf-8", errors="replace") as source:
                text = source.read(PROJECT_CONTEXT_CHARS + 1).strip()
        except OSError:
            continue
        if not text:
            continue
        note = ""
        if len(text) > PROJECT_CONTEXT_CHARS:
            text = text[:PROJECT_CONTEXT_CHARS].rstrip()
            note = (f"\n\n[{name} was cut at {PROJECT_CONTEXT_CHARS} "
                    f"characters; read the file for the rest.]")
        parts.append(f"## Project instructions from {name}\n\n{text}{note}")
    parts.insert(0, where_you_are(root))
    block = "\n\n".join(parts)
    return f"{prompt}\n\n{block}" if prompt else block


def build_llm(config: WorkflowConfig) -> LLMProvider:
    """Build the configured ``LLMProvider`` from ``config.model``.

    Returns the abstract ``LLMProvider`` base rather than a concrete class so
    all configured providers remain interchangeable. Neither provider loads
    weights or connects on construction, allowing headless validation.
    """
    m = config.model
    if m.provider == "genai":
        # Imported lazily, exactly like build_embedder does: the OVMS path
        # must not pay openvino_genai's import cost.
        from ovat.providers.llm_genai import GenAILLMProvider
        # The same ceiling the OVMS path takes. GenAILLMProvider's own 256
        # default cut every agent answer short, and the "uncapped" local chat
        # does not apply here: that chat streams and Esc stops it, while an
        # agent turn is one blocking call nobody can interrupt mid-generation.
        return GenAILLMProvider(m.name, m.device,
                                max_new_tokens=m.max_tokens,
                                enable_thinking=m.enable_thinking)
    if m.provider != "ovms":
        raise ValueError(
            f"Unknown model provider '{m.provider}'. Supported: ovms, genai."
        )
    backend = LLMBackend.from_config(config)
    return OVMSLLMProvider(base_url=backend.url, model=backend.model,
                           timeout=backend.timeout,
                           temperature=backend.temperature,
                           max_tokens=backend.max_tokens,
                           sampling=backend.openai_kwargs(),
                           extra_body=backend.extra_body(),
                           stream=(m.device.upper() != "NPU"),
                           api_key=backend.api_key)


def build_embedder(config: WorkflowConfig) -> EmbeddingsProvider:
    """Instantiate the configured ``EmbeddingsProvider`` lazily.

    Lazy imports avoid pulling ``openvino_genai`` into processes that only
    build non-RAG workflows.
    """
    if config.rag is None:
        # A real exception with a real message, not `assert`. An AssertionError
        # carries no text -- str(AssertionError()) is "" -- and every caller
        # wraps this in `except Exception`, so an assert here reaches the user
        # as "Could not build the retriever: " with nothing after the colon.
        # That is worse than the traceback it was meant to prevent: a blank
        # error tells you neither what happened nor what to do. Asserts are
        # also stripped by `python -O`, so the guarantee evaporates in exactly
        # the build where you would want it most.
        raise ValueError(
            "this workflow has no rag: section, so there is no embedder to "
            "build. Add one, or call build_rag(), which returns None here "
            "rather than raising.")
    emb = config.rag.embeddings
    if emb.provider == "genai":
        from ovat.providers.embeddings_genai import GenAIEmbeddingsProvider
        # Validate the directory before openvino_genai fails with a low-level
        # runtime assertion so the user receives actionable setup guidance.
        if not os.path.isdir(emb.model):
            raise RuntimeError(
                f"embeddings model not found at {emb.model!r}. Export it once "
                f"with:\n"
                f"  pip install \"ovat[convert]\"\n"
                f"  optimum-cli export openvino --model BAAI/bge-small-en-v1.5 "
                f"--task feature-extraction {emb.model}\n"
                f"then run 'ovat index <folder> <config>'. "
                f"'ovat doctor <config>' reports this too.")
        return GenAIEmbeddingsProvider(model_path=emb.model, device=emb.device)
    if emb.provider == "ovms":
        from ovat.providers.embeddings_ovms import OVMSEmbeddingsProvider
        # The server path reuses the same OVMS url (and timeout) the LLM uses.
        return OVMSEmbeddingsProvider(base_url=config.model.ovms_url, model=emb.model,
                                      timeout=config.model.request_timeout,
                                      api_key=config.model.ovms_api_key()
                                      or "not-needed")
    raise ValueError(
        f"Unknown embeddings provider '{emb.provider}'. Supported: genai, ovms."
    )


def build_retriever(config: WorkflowConfig,
                    embedder: EmbeddingsProvider) -> RetrieverProvider:
    """Pick and build the vector store named in config.rag.retriever.provider.

    Takes the embedder as an argument (composition) so a test can hand in a fake
    embedder and exercise the whole store without loading a real model.
    """
    if config.rag is None:
        # A real exception, not `assert`, for the reason build_embedder gives.
        raise ValueError(
            "this workflow has no rag: section, so there is no retriever to "
            "build. Add one, or call build_rag(), which returns None here "
            "rather than raising.")
    ret = config.rag.retriever
    if ret.provider in ("sqlite-vec", "sqlite_vec"):
        from ovat.providers.retriever_sqlitevec import SQLiteVecRetrieverProvider
        return SQLiteVecRetrieverProvider(
            embedder=embedder,
            dim=config.rag.embeddings.dim,
            db_path=ret.db_path,
        )
    if ret.provider in ("memory", "in-memory", "in_memory"):
        from ovat.providers.retriever_memory import InMemoryRetrieverProvider
        # db_path is deliberately ignored rather than rejected: a config that
        # switches backend to try something out should not also have to delete
        # a line that now means nothing.
        return InMemoryRetrieverProvider(
            embedder=embedder,
            dim=config.rag.embeddings.dim,
        )
    raise ValueError(
        f"Unknown retriever provider '{ret.provider}'. "
        f"Supported: sqlite-vec, memory."
    )


def build_rag(config: WorkflowConfig) -> RetrieverProvider | None:
    """Build the full RAG retriever, or None when no rag section is configured.

    Returning None on purpose: a workflow without a `rag:` block keeps
    search_docs in stub mode, which is exactly what the wiring tests rely on.
    """
    if config.rag is None:
        return None
    embedder = build_embedder(config)
    return build_retriever(config, embedder)


def _make_search_docs(retriever: RetrieverProvider | None):
    """Bind the retriever into the search_docs callable the loop will run.

    When retriever is None the tool returns its obvious stub. When it is a real
    retriever the same tool returns real chunks with citations. The agent loop
    cannot tell the difference; only the wiring here changed.
    """
    return lambda query, top_k=5: search_docs_tool.search_docs_impl(
        query, top_k, retriever
    )


def _make_transcribe(tool_cfg=None, root=None):
    """Bind this tool's configured model and device into the callable.

    Default-arg binding, for the same reason _make_mcp_caller uses it: the
    loop calls these with the MODEL's arguments only, so anything from the
    config has to be captured here rather than looked up later.
    """
    model = getattr(tool_cfg, "model", None)
    device = getattr(tool_cfg, "device", None)
    return lambda path, language="en", _m=model, _d=device, _r=root: (
        transcribe_tool.transcribe_impl(path, language,
                                        model=_m, device=_d, root=_r))


def _make_describe_image(tool_cfg=None, root=None):
    """Same binding as _make_transcribe, for the vision model."""
    model = getattr(tool_cfg, "model", None)
    device = getattr(tool_cfg, "device", None)
    return lambda image_path, prompt="Describe this image in one paragraph.", \
        _m=model, _d=device, _r=root: (
            describe_image_tool.describe_image_impl(image_path, prompt,
                                                    model=_m, device=_d,
                                                    root=_r))


def _make_coding_tools(root, stop) -> dict:
    """The coding tools, bound to this project folder.

    `root` is the working directory when the agent is built (default-arg
    binding again: the engines pass only the model's arguments). `stop` is
    the bus's cancel flag, which is how Esc ends a running shell command.
    """
    return {
        "read_file": lambda file_path, offset=None, limit=2000, _r=root: (
            read_file_tool.read_file_impl(file_path, _r, offset, limit)),
        "write_file": lambda file_path, content, _r=root: (
            write_file_tool.write_file_impl(file_path, content, _r)),
        "edit": lambda file_path, old_string, new_string, replace_all=False,
        _r=root: edit_tool.edit_impl(file_path, old_string, new_string, _r,
                                     replace_all),
        "grep": lambda pattern, path=".", glob=None, max_matches=None,
        _r=root: grep_tool.grep_impl(pattern, _r, path, glob, max_matches),
        "list_files": lambda path=".", pattern=None, _r=root: (
            list_files_tool.list_files_impl(_r, path, pattern)),
        "shell": lambda command, timeout=None, _r=root, _s=stop: (
            shell_tool.shell_impl(command, _r, timeout, _s)),
    }


def _make_web_search(tool_cfg=None):
    """Bind this entry's provider, instance address and key variable NAME."""
    return lambda query, _p=getattr(tool_cfg, "provider", None), \
        _u=getattr(tool_cfg, "base_url", None), \
        _k=getattr(tool_cfg, "api_key_env", None): (
            web_search_tool.web_search_impl(query, _p, _u, _k))


def _make_mcp_caller(server, tool_name: str, call_timeout: float | None = None):
    """Bind one remote MCP tool into a plain callable for the loop.

    Default-arg binding on purpose: a lambda closing over loop variables would
    capture the LAST tool of the server, the classic late-binding trap.
    """
    extra = {"timeout": call_timeout} if call_timeout else {}
    return lambda _server=server, _name=tool_name, **kwargs: (
        _server.call_tool(_name, kwargs, **extra)
    )


def _make_a2a_tool(tool_cfg, servers: list | None, events: EventBus | None,
                   runner):
    """A remote A2A agent as one {schema, function} tool.

    The SDK is imported here and only here on the build path, so a workflow
    without `type: a2a` never needs the [a2a] extra. One unreachable peer
    must not stop the run from starting (unlike a broken MCP command, it is
    another machine that may come back): its card is read with a short
    budget, a miss is logged, and the first call tries again.
    """
    from ovat.a2a.protocol import PeerError
    from ovat.a2a.sdk import require_sdk
    from ovat.tools import a2a_call
    require_sdk()
    from ovat.a2a.sdk.client import SDKPeer
    from ovat.a2a.tokens import peer_token

    token = peer_token(tool_cfg.url, tool_cfg.token_env)
    peer = SDKPeer(tool_cfg.url, token=token or None,
                   timeout=tool_cfg.timeout or 900.0)
    if servers is not None:
        servers.append(peer)           # close_agent() closes it
    card = None
    try:
        card = peer.card()
    except PeerError as exc:
        log.warning("remote agent %s at %s: %s (%s); will retry on first "
                    "use", tool_cfg.name, tool_cfg.url, exc.kind, exc.detail)
    schema = copy.deepcopy(a2a_call.SCHEMA)
    schema["function"]["name"] = tool_cfg.name
    schema["function"]["description"] = (
        tool_cfg.description
        or a2a_call.describe(tool_cfg.name, tool_cfg.url, card))
    missing = bool(tool_cfg.token_env) and not token
    return {
        "schema": schema,
        # Through the runner, like a subagent: a tab, a row in /agents and a
        # cancel of its own.
        "function": lambda message, _p=peer, _c=tool_cfg, _m=missing: (
            runner.track(
                _c.name, "a2a", message, "", _c.url,
                lambda _id, stop: a2a_call.a2a_call_impl(
                    message, _p, _c.name, _c.url, events, _c.token_env, _m,
                    return_totals=True, stop=stop))),
        "kind": "a2a",
        "runner": runner,
        "card": card,                  # None when it could not be read yet
    }


def close_agent(agent) -> None:
    """Shut down anything the agent spawned. Safe to call twice, or never.

    `mcp_servers` holds everything with a close(): MCP servers and A2A
    peers (each owns a thread and a connection). Of the MCP side, only
    mcp_stdio tools own a real OS resource: each launches a subprocess
    with its own event-loop thread. Nothing used to own them for shutdown, so
    they lived until the interpreter exited via MCPStdioServer's atexit hook.
    For `ovat run` that is fine. For the TUI, where every `/engine` switch
    rebuilds the agent, and for `ovat connect` serving many requests, the
    subprocesses accumulate.

    A free function rather than a method because the four engine adapters are
    different classes and none of them should have to learn about MCP.
    """
    for server in getattr(agent, "mcp_servers", ()) or ():
        try:
            server.close()
        except Exception:
            # Shutting down must not raise: one wedged server should not stop
            # the others being closed, nor take down the caller.
            pass
    llm = getattr(agent, "llm", None)
    close_llm = getattr(llm, "close", None)
    if callable(close_llm):
        try:
            close_llm()
        except Exception:
            pass
    retriever = getattr(agent, "retriever", None)
    close_retriever = getattr(retriever, "close", None)
    if callable(close_retriever):
        try:
            close_retriever()
        except Exception:
            pass
    close_agent_loop = getattr(agent, "close", None)
    if callable(close_agent_loop):
        try:
            close_agent_loop()
        except Exception:
            pass


def build_tools(config: WorkflowConfig,
                retriever: RetrieverProvider | None = None,
                servers: list | None = None,
                events: EventBus | None = None) -> dict:
    """Convert ``config.tools`` into ``{name: {schema, function, kind, permission}}``.

    Supports built-in in-process tools, MCP servers (stdio/http/sse), and A2A
    peers under one normalized dict interface, recording ``kind`` per entry
    for remote A2A exposure filtering.
    """
    # Each builder takes the tool's OWN config, so `model:` and `device:` in
    # workflow.yml reach the tool that declared them. search_docs ignores it;
    # its model is the embedder in the rag: section.
    store = todo_tool.TodoStore()          # this agent's list, never saved
    ask_bus = events if events is not None else EventBus()
    root = project_root()
    builders = {
        "search_docs": lambda cfg: _make_search_docs(retriever),
        "transcribe": lambda cfg, _r=root: _make_transcribe(cfg, root=_r),
        "describe_image": lambda cfg, _r=root: _make_describe_image(
            cfg, root=_r),
        "todo": lambda cfg: (lambda action, todos=None, _s=store:
                             todo_tool.todo_impl(action, todos, _s)),
        # Reads bus.asker when called, so an interface that connects after
        # the build (the agent TUI) can still be asked through.
        "ask_user": lambda cfg: (lambda question, choices=None, _b=ask_bus:
                                 ask_user_tool.ask_user_impl(
                                     question, choices, _b)),
        "web_fetch": lambda cfg: web_fetch_tool.web_fetch_impl,
        "web_search": _make_web_search,
    }
    coding = _make_coding_tools(
        root, events.stop if events is not None else None)
    builders.update({name: (lambda cfg, _f=fn: _f)
                     for name, fn in coding.items()})
    tools = {}
    # One runner for everything handed to another agent, so /agents, the tabs
    # and cancel see `subagents:` and `type: a2a` tools alike.
    from ovat.agent.subagents import SubagentRunner
    runner = SubagentRunner(config.subagents,
                            events if events is not None else EventBus())

    def claim(key: str, entry) -> None:
        """A name is one tool. A second tool with it used to replace the
        first without a word, and with it the first one's permission."""
        if key in tools:
            raise ValueError(
                f"Tool name '{key}' is used twice: by '{tools[key]['_entry'].name}' "
                f"({tools[key]['_entry'].type}) and by '{entry.name}' "
                f"({entry.type}). Rename or remove one.")

    for tool_cfg in config.tools:
        if tool_cfg.type == "builtin":
            if tool_cfg.name not in BUILTIN_TOOL_SCHEMAS:
                raise ValueError(
                    f"Unknown builtin tool '{tool_cfg.name}'. "
                    f"Available: {list(BUILTIN_TOOL_SCHEMAS)}"
                )
            claim(tool_cfg.name, tool_cfg)
            tools[tool_cfg.name] = {
                "schema": BUILTIN_TOOL_SCHEMAS[tool_cfg.name],
                "function": builders[tool_cfg.name](tool_cfg),
                "kind": "builtin",
                "_entry": tool_cfg,
            }
        elif tool_cfg.type in ("mcp_stdio", "mcp_http", "mcp_sse"):
            from ovat.tools.mcp_client import (MCPHttpServer, MCPStdioServer,
                                               openai_schema_from_mcp_tool)
            if tool_cfg.type == "mcp_stdio":
                if not tool_cfg.command:
                    raise ValueError(
                        f"Tool '{tool_cfg.name}' has type mcp_stdio but no "
                        f"command to launch the server with."
                    )
                server = MCPStdioServer(tool_cfg.command, env=tool_cfg.env)
            else:
                transport = "sse" if tool_cfg.type == "mcp_sse" else "http"
                server = MCPHttpServer(
                    tool_cfg.url,
                    transport=transport,
                    connect_timeout=tool_cfg.timeout or 30.0,
                    headers=tool_cfg.headers,
                    token_env=tool_cfg.token_env,
                )
            server.mcp_name = tool_cfg.name
            if servers is not None:
                # Handed back so somebody owns the server's lifetime.
                servers.append(server)
            for remote in server.tools:
                tool_key = (f"{tool_cfg.name}__{remote.name}"
                            if remote.name in tools else remote.name)
                claim(tool_key, tool_cfg)
                schema = openai_schema_from_mcp_tool(remote)
                schema["function"]["name"] = tool_key
                tools[tool_key] = {
                    "schema": schema,
                    "function": _make_mcp_caller(server, remote.name,
                                                 tool_cfg.call_timeout),
                    "kind": tool_cfg.type,
                    "mcp_source": tool_cfg.name,
                    "mcp_tool_name": remote.name,
                    "_entry": tool_cfg,
                }
        elif tool_cfg.type == "a2a":
            claim(tool_cfg.name, tool_cfg)
            tools[tool_cfg.name] = {**_make_a2a_tool(tool_cfg, servers, events,
                                                     runner),
                                    "_entry": tool_cfg}
        else:
            raise ValueError(
                f"Unsupported tool type '{tool_cfg.type}' for '{tool_cfg.name}'. "
                f"Supported: builtin, mcp_stdio, mcp_http, mcp_sse, a2a."
            )
    # Every tool from THIS config entry gets its permission: an mcp_stdio
    # entry's applies to each tool its server advertises.
    for tool_cfg in config.tools:
        default = default_permission(tool_cfg.type, tool_cfg.url,
                                    tool_cfg.name)
        for spec in tools.values():
            if spec.get("_entry") is tool_cfg:
                spec["permission"] = tool_cfg.permission or default
    for spec in tools.values():
        spec.pop("_entry", None)
        spec.setdefault("permission", "allow")
    if config.subagents:
        from ovat.agent.subagents import make_delegate_tool
        if "delegate" in tools:
            raise ValueError("a tool named 'delegate' clashes with the tool "
                             "subagents: adds; rename it.")
        for sub in config.subagents:
            if sub.workflow and not os.path.isfile(sub.workflow):
                raise ValueError(
                    f"subagent '{sub.name}': its workflow "
                    f"'{sub.workflow}' does not exist (looked in "
                    f"{os.path.abspath(sub.workflow)}).")
        tools["delegate"] = make_delegate_tool(config.subagents, None, runner)
    return tools


def observe_tools(tools: dict, bus: EventBus) -> dict:
    """The same tools, each function wrapped to report to `bus`.

    Kept apart from build_tools on purpose: build_tools decides WHAT the
    tools are, this decides how they are watched. All four engines call
    tools[name]["function"], so this one step gives every engine tool events
    and a cancel check (see ovat/agent/events.py).
    """
    return {name: {**spec, "function": observed(
                name, spec["function"], bus,
                spec.get("permission", "allow"))}
            for name, spec in tools.items()}


def build_agent(config: WorkflowConfig, skip_rag: bool = False,
                select_tools=None, events: EventBus | None = None):
    """Assemble and return a configured agent ready for ``.run()``.

    Dispatches on ``config.agent.type``. Set ``skip_rag=True`` for dry runs to
    keep ``search_docs`` in stub mode without loading local embedding weights.
    If ``select_tools`` is provided, only the returned tool subset is exposed
    to the model (used by ``ovat a2a serve``).
    """
    # Build RAG first so the in-process search_docs has its retriever.
    #
    # This does NOT reach a standalone MCP server, which the previous comment
    # here claimed. configure() sets a module-level slot in THIS process; a
    # `type: mcp_stdio` tool runs in a separate one and cannot see it. Such a
    # server builds its own retriever from --config; see
    # search_docs.configure_from_config.
    # Checked BEFORE anything is built. The framework engines each construct
    # their own client from a URL: LangChain a ChatOpenAI, LlamaIndex an
    # OpenAILike, the Agents SDK an AsyncOpenAI. None can consume an
    # in-process GenAILLMProvider, so the combination cannot work. Rejecting
    # it here means the user gets a sentence naming the fix, instead of
    # openvino_genai failing to find a model directory several steps later.
    if config.model.provider == "genai" and config.agent.type != "native":
        raise ValueError(
            f"model.provider 'genai' runs in-process and cannot be used with "
            f"agent.type '{config.agent.type}', which needs an "
            f"OpenAI-compatible URL. Use agent.type: native, or "
            f"model.provider: ovms."
        )
    # The project's AGENTS.md joins the prompt here, once, so all four
    # engines (which read config.agent.system_prompt) get the same text.
    prompt = compose_system_prompt(config)
    if prompt != config.agent.system_prompt:
        config = config.model_copy(update={
            "agent": config.agent.model_copy(update={"system_prompt": prompt})})
    retriever = None if skip_rag else build_rag(config)
    llm = None
    # Tracked so close_agent() can terminate spawned subprocesses cleanly.
    mcp_servers: list = []
    # One bus per agent: the TUI and the A2A server subscribe to it, and its
    # `stop` flag is how either of them cancels a run.
    if events is None:
        events = EventBus()

    def _cleanup_partial() -> None:
        for server in mcp_servers:
            try:
                server.close()
            except Exception:
                pass
        if llm is not None and callable(getattr(llm, "close", None)):
            try:
                llm.close()
            except Exception:
                pass
        if retriever is not None and callable(getattr(retriever, "close", None)):
            try:
                retriever.close()
            except Exception:
                pass

    try:
        agent_type = config.agent.type
        llm = build_llm(config) if agent_type == "native" else None
        tools = build_tools(config, retriever=retriever, servers=mcp_servers,
                            events=events)
        if select_tools is not None:
            tools = select_tools(tools)
        tools = observe_tools(tools, events)
        quiet = None
        if agent_type != "native":
            from ovat.agent.quiet import QuietFinish
            quiet = QuietFinish(lambda: build_llm(config),
                                config.agent.system_prompt, events.stop)
            tools = quiet.watch(tools)

        subagent_runner = next((t["runner"] for t in tools.values()
                                if t.get("runner") is not None), None)

        def _own(agent):
            """Hand the agent its subprocesses, retriever and its event bus."""
            agent.mcp_servers = mcp_servers
            agent.events = events
            agent.retriever = retriever
            if quiet is not None:
                agent.quiet = quiet
            if llm is not None and not hasattr(agent, "llm"):
                agent.llm = llm
            if subagent_runner is not None:
                agent.subagent_runner = subagent_runner
            return agent

        if agent_type == "native":
            from ovat.agent import room
            loop = AgentLoop(
                llm=llm,
                tools=tools,
                system_prompt=config.agent.system_prompt,
                max_iterations=config.agent.max_iterations,
                engine_name=agent_type,
                stop=events.stop,
                events=events,
            )
            loop.room_at = room.limit(*room.context_window(config))
            return _own(loop)
        # Each framework is imported INSIDE its branch so the native path never
        # pays the import cost of a framework it does not use, and so a machine
        # with only one of them installed still runs the others' configs' errors
        # as readable text rather than an ImportError at module load.
        if agent_type == "react":
            from ovat.agent.langchain_agent import build_react_agent
            return _own(build_react_agent(config, tools))

        if agent_type == "llamaindex":
            from ovat.agent.llamaindex_agent import build_llamaindex_agent
            return _own(build_llamaindex_agent(config, tools))

        if agent_type == "openai-agents":
            from ovat.agent.openai_agents_agent import build_openai_agents_agent
            return _own(build_openai_agents_agent(config, tools))

        raise ValueError(
            f"Unknown agent type '{agent_type}'. Supported: "
            f"{', '.join(AGENT_TYPES)}."
        )
    except Exception:
        _cleanup_partial()
        raise
