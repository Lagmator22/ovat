# ovat/a2a/exposure.py
"""Tool exposure policy for remote A2A callers.

Unlike local workflows where a user selects tools directly, remote callers can
craft prompts to invoke any exposed tool. Served agents are therefore built
with only the exposed subset (via ``build_agent(..., select_tools=...)``) so
hidden tools are absent from both the Agent Card and the model's tool menu.

Default exposure rules (restrictive by default):
- File-path builtins (``transcribe``, ``describe_image``) are hidden so remote
  requests cannot reference arbitrary local files.
- ``mcp_stdio`` tools are hidden because third-party servers execute arbitrary
  local behavior.
- ``a2a`` tools and ``delegate`` (subagents) are hidden to prevent unapproved
  relaying to downstream agents or cloud APIs.
- Coding tools (``read_file``, ``write_file``, ``edit``, ``grep``, ``shell``),
  web tools (``web_fetch``, ``web_search``), and ``ask_user`` are never exposed
  remotely, even when listed in ``expose_tools``.
- Safe local tools (such as ``search_docs``) are exposed unless restricted.

Setting ``expose_tools`` explicitly overrides the default deny rules (except
for permanently blocked local/interactive tools). Offering ``delegate`` is
refused when a workflow subagent itself holds one of those blocked tools: the
caller would reach it through the subagent.
"""
from dataclasses import dataclass, field

from ovat.tools.project import NEVER_REMOTE

# Builtins whose arguments name a file on this machine.
PATH_TOOLS = frozenset({"transcribe", "describe_image"})

_HIDDEN_BY_KIND = {
    "mcp_stdio": "an MCP tool; list it in a2a.server.expose_tools to offer it",
    "mcp_http": "an MCP tool; list it in a2a.server.expose_tools to offer it",
    "mcp_sse": "an MCP tool; list it in a2a.server.expose_tools to offer it",
    "a2a": "it would let a caller send messages on to another agent",
    "subagent": "it would let a caller hand tasks on to this workflow's "
                "subagents",
}


def _hidden_from_remote(name: str, spec: dict) -> bool:
    """True for a tool the default rules never offer a remote caller."""
    kind = spec.get("kind", "builtin")
    return (kind in _HIDDEN_BY_KIND
            or (kind == "builtin" and (name in NEVER_REMOTE
                                       or name in PATH_TOOLS)))


def without_remote_tools(tools: dict) -> dict:
    """`tools` as a subagent reached by a remote caller may use them: the
    parent's default exposure rules, applied to the subagent's own tools. A
    served agent's delegate hands the subagent a build made through this, so
    the rule holds when the call happens, whatever its workflow file says by
    then."""
    return {n: spec for n, spec in tools.items()
            if not _hidden_from_remote(n, spec)}


@dataclass
class Exposure:
    exposed: list[str] = field(default_factory=list)
    hidden: dict[str, str] = field(default_factory=dict)   # name -> why
    warnings: list[str] = field(default_factory=list)

    def select(self, tools: dict) -> dict:
        """The subset of `tools` a served agent is built with."""
        chosen = {n: spec for n, spec in tools.items() if n in self.exposed}
        for spec in chosen.values():
            runner = spec.get("runner")
            if runner is not None:
                # What delegate hands a subagent now follows the remote rules.
                runner.remote = True
        return chosen


def _reach_of_subagents(subagents) -> tuple[list[str], list[str], list[str]]:
    """What a caller could do through `delegate`, by subagent: the ones whose
    own workflow holds a tool that is never offered remotely, the ones with
    tools that are held back from a remote caller by default (they are
    dropped when the call comes from far away), and the ones whose workflow
    could not be read."""
    from ovat.config.workflow import load_workflow
    never, dropped, unreadable = [], [], []
    for sub in subagents or ():
        if not sub.workflow:
            continue
        try:
            child = load_workflow(sub.workflow)
        except Exception:
            unreadable.append(sub.name)
            continue
        refused = [t.name for t in child.tools
                   if t.type == "builtin" and t.name in NEVER_REMOTE]
        if refused:
            never.append(f"{sub.name} ({', '.join(refused)})")
        held = [t.name for t in child.tools
                if t.name not in refused and (
                    t.type != "builtin" or t.name in PATH_TOOLS)]
        if held:
            dropped.append(f"{sub.name} ({', '.join(held)})")
    return never, dropped, unreadable


def decide(tools: dict, expose_tools: list[str] | None,
           subagents=None) -> Exposure:
    """Split built `tools` ({name: {schema, function, kind}}) in two.

    `subagents` (the workflow's SubagentConfig list) is what `delegate` hands
    work to: offering it must not open the back door that listing read_file
    directly is refused for."""
    result = Exposure()
    if expose_tools is not None:
        coding = [n for n in expose_tools if n in tools
                  and tools[n].get("kind", "builtin") == "builtin"
                  and n in NEVER_REMOTE]
        if coding:
            raise ValueError(
                f"a2a.server.expose_tools names {', '.join(coding)}, which "
                f"act on this machine (files, commands, web requests or its "
                f"user). They are never offered to a remote caller; remove "
                f"them from the list.")
        if "delegate" in expose_tools and "delegate" in tools:
            never, dropped, unreadable = _reach_of_subagents(subagents)
            if never:
                raise ValueError(
                    f"a2a.server.expose_tools offers delegate, and these "
                    f"subagents have tools that are never offered to a "
                    f"remote caller: {'; '.join(never)}. A caller could "
                    f"use them through delegate. Take delegate out of the "
                    f"list, or the tools out of that subagent's workflow.")
            if unreadable:
                raise ValueError(
                    f"a2a.server.expose_tools offers delegate, but the "
                    f"workflow of {', '.join(unreadable)} cannot be read, "
                    f"so what that subagent could do for a remote caller "
                    f"is not known. Fix its path or take delegate out of "
                    f"the list.")
            if dropped:
                result.warnings.append(
                    f"delegate is exposed: these subagents lose the tools "
                    f"in brackets when a remote caller reaches them, as the "
                    f"agent itself would not offer them: "
                    f"{'; '.join(dropped)}.")
        unknown = [n for n in expose_tools if n not in tools]
        if unknown:
            raise ValueError(
                f"a2a.server.expose_tools names {', '.join(unknown)}, which "
                f"this workflow does not have. Its tools: "
                f"{', '.join(tools) or 'none'}.")
        for name in tools:
            if name in expose_tools:
                result.exposed.append(name)
                if name in PATH_TOOLS:
                    result.warnings.append(
                        f"{name} is exposed and takes a file path: a caller "
                        f"can name any file this user can read.")
            else:
                result.hidden[name] = "not listed in a2a.server.expose_tools"
        return result

    for name, spec in tools.items():
        kind = spec.get("kind", "builtin")
        if kind == "builtin" and name in NEVER_REMOTE:
            result.hidden[name] = (f"{NEVER_REMOTE[name]}, and is never "
                                   f"offered to a remote caller")
        elif kind in _HIDDEN_BY_KIND:
            result.hidden[name] = _HIDDEN_BY_KIND[kind]
        elif name in PATH_TOOLS:
            result.hidden[name] = ("takes a file path; list it in "
                                   "a2a.server.expose_tools to offer it")
        else:
            result.exposed.append(name)
    return result
