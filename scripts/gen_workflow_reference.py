#!/usr/bin/env python
"""Generate docs/workflow_yaml_reference.md from the pydantic schema.

WHY THIS IS GENERATED. A reference table is a second copy of the schema, and
this project's own rule is that two copies drift. The first field added after
a hand-written table ships undocumented, and the first default changed after it
ships a table that is confidently wrong -- which is worse than no table, since
a reader has no reason to distrust it.

So the half that drifts -- names, types, defaults, constraints, which fields
are required -- is read from the models themselves. Only PROSE lives here, in
PURPOSE below, because pydantic cannot hold what the `#` comments in
workflow.py say, and those comments are worth more than a `description=`
one-liner would be.

tests/test_docs.py enforces both halves: every schema field must appear in
PURPOSE, and the committed markdown must match what this script produces. A
field added without a line here fails the suite rather than shipping
undocumented.

    python scripts/gen_workflow_reference.py          # rewrite the doc
    python scripts/gen_workflow_reference.py --check  # CI-style, no write
"""
import argparse
import os
import sys
import typing

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ovat.config import workflow as w  # noqa: E402

OUTPUT = os.path.join("docs", "workflow_yaml_reference.md")

#: One sentence per field, keyed (section, field). The long WHY belongs in the
#: source comments; this is the short WHAT a reader scanning a table needs.
PURPOSE = {
    ("model", "name"): "Model the server serves, e.g. `Qwen3.5-4B-int4-ov`.",
    ("model", "provider"): "`ovms` talks to the server and can call tools; "
                           "`genai` runs in-process and cannot.",
    ("model", "device"): "Where the model runs. `NPU` needs a channel-wise "
                         "INT4 export; see the README.",
    ("model", "ovms_url"): "OpenAI-compatible endpoint. Ends in `/v3` unless "
                           "a gateway sits in front.",
    ("model", "ovms_port"): "Port `ovat serve` binds OVMS to. Unset: the "
                            "port in a local `ovms_url`.",
    ("model", "tool_parser"): "How OVMS decodes tool calls. `qwen3coder` for "
                              "Qwen3.5, Qwen3.6 and Qwen3-Coder, `hermes3` "
                              "for Qwen3, `phi4` for Phi-4-mini, `gptoss`, "
                              "`llama3` for Llama-3.2, `devstral`. Derived "
                              "from `name` when omitted; `hermes3` for a "
                              "family OVAT does not recognise.",
    ("model", "reasoning_parser"): "For thinking models that emit a separate "
                                   "reasoning channel.",
    ("model", "enable_thinking"): "Turn a thinking model's reasoning on or "
                                  "off via its chat template. Unset leaves "
                                  "the template's default.",
    ("model", "source_model"): "Hugging Face id `ovat serve` downloads on "
                               "first run.",
    ("model", "model_repository_path"): "Folder OVMS keeps its models in.",
    ("model", "request_timeout"): "Cap on one HTTP request, in seconds. A CPU "
                                  "agent turn can genuinely take minutes.",
    ("model", "temperature"): "Sampling temperature, applied by every engine. "
                              "`0.0` keeps tool calls well-formed.",
    ("model", "max_tokens"): "Ceiling on one reply. `null` is unbounded, "
                             "which lets a model that never stops run until "
                             "the client gives up.",
    ("model", "top_p"): "Nucleus sampling cut-off. Unset sends nothing. The "
                        "Qwen3.5 card suggests 0.8 without thinking.",
    ("model", "top_k"): "Sample from the k most likely tokens; `-1` for all. "
                        "Unset sends nothing.",
    ("model", "min_p"): "Drop tokens below this fraction of the top token's "
                        "probability. Unset sends nothing.",
    ("model", "presence_penalty"): "Discourages repetition. The Qwen3.5 card "
                                   "suggests 1.5 against endless loops. Unset "
                                   "sends nothing.",
    ("model", "seed"): "Fixed seed, so a sampled run repeats. Unset means a "
                       "random seed.",
    ("model", "enable_prefix_caching"): "Reuse KV cache across turns sharing "
                                        "a prefix. A large multi-turn win.",
    ("model", "ovms_binary"): "Where the `ovms` executable is. Rarely needed: "
                              "`ovat setup` installs somewhere OVAT finds.",
    ("model", "ovms_cache_size_gb"): "KV cache size in GB. Setting it also "
                                     "makes the cache **static** rather than "
                                     "dynamic. Whole numbers only.",
    ("model", "ovms_tool_guided_generation"): "Make OVMS hold each tool "
                                             "call to the tool's schema while "
                                             "generating. Read by `ovat serve`.",
    ("model", "ovms_max_prompt_len"): "Longest prompt OVMS accepts. On `NPU` "
                                      "an unset value becomes **4096**, "
                                      "because OVMS's own NPU cap of 1024 is "
                                      "smaller than one agent turn; set it to "
                                      "go lower. Left to OVMS on CPU and GPU.",
    ("model", "context_window"): "Model context window in tokens. The native "
                                 "engine makes room in a long task at 75% of "
                                 "it, and the TUI meter shows it. Set it for a "
                                 "big model on a big server: unset, at most "
                                 "60,000 tokens are used. Unset reads "
                                 "`max_position_embeddings` from a local "
                                 "model folder (or `ovms_max_prompt_len` on "
                                 "`NPU`).",

    ("model", "ovms_bind_address"): "Address `ovat serve` makes OVMS listen "
                                    "on. The default keeps it on this "
                                    "machine; `0.0.0.0` opens it to the "
                                    "network. `ovat serve --host` overrides "
                                    "it.",
    ("model", "ovms_api_key_env"): "Name of an environment variable holding "
                                   "an API key (not the key itself). `ovat "
                                   "serve` makes OVMS require it, and OVAT "
                                   "sends it.",

    ("tools", "name"): "`search_docs`, `transcribe`, `describe_image`, the "
                       "coding tools `list_files`, `read_file`, `write_file`, `edit`, "
                       "`grep`, `shell` (they work inside the folder you "
                       "run from; the last three ask first), `todo` (the "
                       "agent's own task list), `ask_user` (asks the person "
                       "a question; agent TUI only), `web_fetch` and "
                       "`web_search` (ask first), or any tool an MCP server "
                       "advertises.",
    ("tools", "type"): "`builtin` runs in-process; `mcp_stdio` launches an "
                       "external MCP server; `mcp_http` and `mcp_sse` connect "
                       "to a remote MCP server over Streamable HTTP or SSE; "
                       "`a2a` asks another agent over A2A (needs `pip install "
                       "'ovat[a2a]'`).",
    ("tools", "command"): "Argv that launches the MCP server. Required when "
                          "`type: mcp_stdio`.",
    ("tools", "env"): "Extra environment for an `mcp_stdio` server, which "
                      "otherwise sees only HOME, PATH and a few more. "
                      "`${VAR}` is expanded from your shell; an unset "
                      "variable is an error.",
    ("tools", "headers"): "Extra HTTP headers for an `mcp_http` or `mcp_sse` "
                          "server. `${VAR}` in values is expanded from your "
                          "shell; an unset variable is an error.",
    ("tools", "model"): "Where this tool's own weights live. `transcribe` and "
                        "`describe_image` only.",
    ("tools", "device"): "Device for this tool's model, separate from the "
                         "agent's. Omit to let the device router choose.",
    ("tools", "url"): "Base URL of the remote agent or MCP server. Required "
                      "when `type: a2a`, `mcp_http`, or `mcp_sse`.",
    ("tools", "token_env"): "NAME of the environment variable holding the "
                            "bearer token for that remote agent or MCP "
                            "server. Never the token itself.",
    ("tools", "call_timeout"): "Seconds one call of an MCP tool may take "
                               "before it is given up on (default 120).",
    ("tools", "timeout"): "Seconds to wait for the remote agent or MCP "
                          "server. Unset: 900 for `a2a`, 30 for `mcp_http` "
                          "and `mcp_sse`.",
    ("tools", "description"): "What the model is told this agent does. "
                              "Unset: built from the agent's card.",
    ("tools", "permission"): "`allow`, `ask` (a person says yes first; "
                             "with nobody to ask, as in `ovat run`, it does "
                             "not run) or `deny`. Unset: `ask` for an `a2a`, "
                             "`mcp_http` or `mcp_sse` tool on another machine "
                             "and for the `write_file`, `edit`, `shell`, "
                             "`web_fetch` and `web_search` tools, `allow` "
                             "otherwise.",
    ("tools", "provider"): "Which search service `web_search` uses: "
                           "`searxng`, `tavily`, `serper` or `brave`. "
                           "`web_search` only. Unset: the tool tells the "
                           "person how to set it up.",
    ("tools", "base_url"): "Address of your SearXNG instance, for example "
                           "`http://localhost:8080`. `web_search` with "
                           "`provider: searxng` only.",
    ("tools", "api_key_env"): "NAME of the environment variable holding the "
                              "search API key (tavily, serper, brave). "
                              "Never the key itself. `web_search` only.",

    ("agent", "type"): "Which engine runs the tool loop: `native` (built in), "
                       "`react` (LangChain), `llamaindex`, or "
                       "`openai-agents`. Each non-native one needs its "
                       "matching extra, e.g. `pip install 'ovat[langchain]'`.",
    ("agent", "max_iterations"): "Safety cap on tool-calling rounds before "
                                 "the loop gives up.",
    ("agent", "system_prompt"): "The agent's persona and standing "
                                "instructions.",
    ("agent", "project_context"): "Add the AGENTS.md and OVAT.md of the "
                                  "folder you run from to the system "
                                  "prompt (cut at 12,000 characters each). "
                                  "Off by default.",

    ("rag.embeddings", "provider"): "`genai` embeds in-process; `ovms` asks "
                                    "the server.",
    ("rag.embeddings", "model"): "Folder holding the embedding model.",
    ("rag.embeddings", "device"): "Device for the embedder. Small and "
                                  "static-shaped, so NPU suits it.",
    ("rag.embeddings", "dim"): "Vector width. **Must match the model** -- "
                               "bge-small is 384. A mismatch corrupts the "
                               "index rather than erroring.",

    ("rag.retriever", "provider"): "`sqlite-vec` persists to `db_path`; "
                                   "`memory` keeps nothing after the run.",
    ("rag.retriever", "db_path"): "Where `sqlite-vec` writes the index. "
                                  "Ignored by `memory`.",

    ("rag.chunk", "size"): "Characters per chunk before embedding.",
    ("rag.chunk", "overlap"): "Characters shared with the next chunk, so "
                              "meaning is not cut in half at a boundary.",

    ("(top level)", "model"): "The model section. **Required.**",
    ("(top level)", "tools"): "Tools the agent may call. Omit for a "
                              "tool-less agent.",
    ("(top level)", "agent"): "How the loop behaves.",
    ("(top level)", "rag"): "Vector search for `search_docs`. Omit and the "
                            "tool answers in a documented stub mode.",
    ("(top level)", "a2a"): "How `ovat a2a serve` offers this workflow to "
                            "other agents. Omit to serve with safe defaults.",
    ("a2a", "server"): "Settings for `ovat a2a serve`.",

    ("a2a.server", "name"): "Name on the Agent Card. Unset: the workflow "
                            "file's name.",
    ("a2a.server", "description"): "Text on the Agent Card, which is "
                                   "public. Never taken from "
                                   "`system_prompt`.",
    ("a2a.server", "skills"): "Skills on the card. Unset: one per exposed "
                              "tool, described by the tool itself.",
    ("a2a.server", "host"): "Address to listen on. The default is this "
                            "machine only.",
    ("a2a.server", "port"): "Port to listen on.",
    ("a2a.server", "public_url"): "URL the card advertises, when callers "
                                  "reach this server through a tunnel or "
                                  "proxy.",
    ("a2a.server", "tokens"): "Caller name to the NAME of the environment "
                              "variable holding that caller's token. "
                              "Unset: one generated token for the "
                              "project, kept in your own folder "
                              "(`ovat a2a token` prints it).",
    ("a2a.server", "expose_tools"): "Tools a remote caller may trigger. "
                                    "Unset: every builtin that takes no "
                                    "file path; MCP tools only when listed.",
    ("a2a.server", "expose_sources"): "Citations sent back: file `names`, "
                                      "`full` paths, or `none`.",
    ("a2a.server", "max_message_chars"): "Longest message accepted.",
    ("a2a.server", "max_queue"): "Tasks allowed to wait for the model "
                                 "before new ones are declined.",
    ("a2a.server", "rate_limit_per_min"): "Messages per caller per minute.",
    ("a2a.server", "task_timeout_s"): "Seconds one task may run before it "
                                      "fails.",
    ("a2a.server", "max_contexts"): "Conversations kept in memory at once; "
                                    "the oldest is dropped first.",
    ("a2a.server", "max_turns_per_context"): "Messages in one conversation "
                                             "before the caller must start "
                                             "a new one.",
    ("a2a.server", "max_hops"): "How many agents deep a request may "
                                "travel, so two agents cannot call each "
                                "other forever.",
    ("a2a.server", "allow_remote_approvals"):
        "Whether a remote caller that supports confirmations may approve "
        "`permission: ask` tools on this server. Off by default, so `ask` "
        "tools are refused on remote requests. Turn it on only for callers "
        "you would trust at this machine's keyboard.",
    ("a2a.server", "audit_log"): "JSON Lines file recording every answer "
                                 "that left. `null` turns it off.",

    ("a2a.server.skills", "id"): "Stable id of the skill.",
    ("a2a.server.skills", "name"): "Short name shown to people.",
    ("a2a.server.skills", "description"): "What the skill does.",
    ("a2a.server.skills", "tags"): "Keywords. The spec requires at least "
                                   "one.",
    ("a2a.server.skills", "examples"): "Example requests.",

    ("(top level)", "subagents"): "Specialists the agent may hand a whole "
                                  "task to, through one `delegate` tool. "
                                  "Used by `ovat agent`.",
    ("subagents", "name"): "Short id: lowercase letters, digits, `-`, `_`.",
    ("subagents", "description"): "What it is good at. The main model "
                                  "reads this to choose it.",
    ("subagents", "workflow"): "Another OVAT workflow file, run "
                               "in-process with a fresh conversation per "
                               "task. A relative path is read from the "
                               "folder of this file first, then from the "
                               "folder OVAT was started in.",
    ("subagents", "api"): "A model behind an OpenAI-compatible API, such as "
                          "a cloud provider. Its data leaves this machine.",
    ("subagents", "a2a"): "Another agent reached over A2A.",
    ("subagents", "system_prompt"): "Instructions for an `api` subagent.",
    ("subagents", "permission"): "`allow`, `ask` or `deny`. Unset: `ask` "
                                 "for `api` and for `a2a` off this machine, "
                                 "`allow` otherwise.",
    ("subagents.api", "base_url"): "The API's base URL, e.g. "
                                   "`https://api.mistral.ai/v1`.",
    ("subagents.api", "model"): "Model name at that API.",
    ("subagents.api", "api_key_env"): "NAME of the environment variable "
                                      "holding the API key.",
    ("subagents.api", "max_tokens"): "Longest answer it may write.",
    ("subagents.api", "temperature"): "Sampling temperature.",
    ("subagents.api", "enable_thinking"): "`false` turns thinking off for a "
                                          "model that thinks by default "
                                          "(Qwen3, Qwen3.5 on OVMS or vLLM): "
                                          "it sends "
                                          "`chat_template_kwargs`. Unset "
                                          "sends nothing, which is right for "
                                          "a provider that does not know it.",
    ("subagents.api", "timeout"): "Seconds to wait for its answer.",
    ("subagents.a2a", "url"): "The agent's base URL.",
    ("subagents.a2a", "token_env"): "NAME of the environment variable "
                                    "holding its bearer token.",
    ("subagents.a2a", "timeout"): "Seconds to wait for its answer.",

    ("(top level)", "model_search_paths"): "Extra folders to scan for local "
                                           "model exports. Searched first, "
                                           "ahead of `OVAT_MODELS`, "
                                           "`./models` and `~/models`, so a "
                                           "workflow that says where its "
                                           "models live wins over the shell.",
}

SECTIONS = [
    ("(top level)", w.WorkflowConfig, "The six sections, plus one setting."),
    ("model", w.ModelConfig, "Which model to run, where, and how to reach it."),
    ("tools", w.ToolConfig, "One entry per tool. `tools:` is a LIST."),
    ("agent", w.AgentConfig, "Which engine drives the tool loop."),
    ("rag.embeddings", w.EmbeddingsConfig, "Turning text into vectors."),
    ("rag.retriever", w.RetrieverConfig, "Where those vectors are kept."),
    ("rag.chunk", w.ChunkConfig, "How a document is sliced before embedding."),
    ("subagents", w.SubagentConfig,
     "One specialist per entry. `subagents:` is a LIST."),
    ("subagents.api", w.SubagentAPIConfig,
     "A subagent behind an OpenAI-compatible API."),
    ("subagents.a2a", w.SubagentA2AConfig, "A subagent reached over A2A."),
    ("a2a", w.A2AConfig, "Agent2Agent. Needs `pip install 'ovat[a2a]'`."),
    ("a2a.server", w.A2AServerConfig,
     "How `ovat a2a serve` offers this workflow. Safe by default."),
    ("a2a.server.skills", w.A2ASkillConfig,
     "One skill on the Agent Card. `skills:` is a LIST."),
]


def type_name(annotation) -> str:
    """A YAML author's name for a Python annotation.

    `str | None` is written as `string | null`, because the reader is writing
    YAML and `None` is not a thing they can type.
    """
    simple = {str: "string", int: "integer", float: "float", bool: "boolean",
              type(None): "null"}
    if annotation in simple:
        return simple[annotation]
    origin = typing.get_origin(annotation)
    if origin is list:
        inner = typing.get_args(annotation)
        return f"list[{type_name(inner[0])}]" if inner else "list"
    if origin is dict:
        # Before the union branch below, which reads ANY args as a union:
        # dict[str, str] used to come out as "string | string".
        inner = typing.get_args(annotation)
        return (f"map of {type_name(inner[0])} to {type_name(inner[1])}"
                if inner else "map")
    args = typing.get_args(annotation)
    if args:                                   # a union
        return " \\| ".join(type_name(a) for a in args)
    # A nested config is a SECTION to whoever is writing the YAML; the Python
    # class name is an implementation detail they never type.
    name = getattr(annotation, "__name__", str(annotation))
    if name.endswith("Config"):
        return "section"
    return name


def constraint(field) -> str:
    """Any bound pydantic is enforcing, as the reader would state it."""
    parts = []
    for item in field.metadata:
        for attribute, symbol in (("gt", ">"), ("ge", ">="),
                                  ("lt", "<"), ("le", "<=")):
            value = getattr(item, attribute, None)
            if value is not None:
                parts.append(f"{symbol} {value}")
    return ", ".join(parts) or "-"


def default_text(field) -> str:
    if field.is_required():
        return "**required**"
    value = field.get_default(call_default_factory=True)
    if value is None:
        return "`null`"
    if value == [] or value == {}:
        return "empty"
    if isinstance(value, w.StrictModel):
        return "defaults"
    # YAML spells booleans lowercase. Printing Python's `True` in a reference
    # a reader copies from is a small lie that produces a real config error.
    if isinstance(value, bool):
        return f"`{str(value).lower()}`"
    return f"`{value}`"


def render() -> str:
    lines = [
        "# workflow.yml reference",
        "",
        "Every field OVAT accepts, with its type, default and constraints.",
        "",
        "> **Generated from the schema** by `scripts/gen_workflow_reference.py`.",
        "> Types, defaults and constraints are read from `ovat/config/workflow.py`,",
        "> so they cannot drift from the code. Edit that file, then re-run the",
        "> script. `tests/test_docs.py` fails if this file is stale or if a field",
        "> is missing a description.",
        "",
        "Unknown keys are **errors**, not ignored: a typo fails immediately and",
        "by name rather than silently leaving a default in charge.",
        "",
        "---",
        "",
    ]
    for title, model, blurb in SECTIONS:
        lines += [f"## `{title}`", "", blurb, "",
                  "| Field | Type | Default | Constraints | Purpose |",
                  "| --- | --- | --- | --- | --- |"]
        for name, field in model.model_fields.items():
            purpose = PURPOSE.get((title, name), "")
            lines.append(f"| `{name}` | {type_name(field.annotation)} | "
                         f"{default_text(field)} | {constraint(field)} | "
                         f"{purpose} |")
        lines.append("")
    lines += ["---", "",
              "## A complete example", "",
              "```yaml",
              "model:",
              "  name: Qwen3.5-4B-int4-ov",
              "  source_model: OpenVINO/Qwen3.5-4B-int4-ov",
              "  device: GPU",
              "  tool_parser: qwen3coder",
              "",
              "tools:",
              "  - name: search_docs",
              "    type: builtin",
              "  - name: transcribe",
              "    type: builtin",
              "    model: models/whisper-base-int8-ov",
              "    device: CPU",
              "",
              "agent:",
              "  type: native",
              "  max_iterations: 10",
              # Directive, and it has to be. "Answer from the user's documents"
              # never tells the model to CALL anything, and with an audio tool
              # also on the menu this example ran away: measured on the AI PC,
              # 0 tool calls, 4096 completion tokens of repetition, 135s, on a
              # freshly restarted server -- while examples/rag/workflow.yml,
              # same model and question, answered with a citation in 9.9s. The
              # wording below is that example's, extended to say which tool is
              # for audio, and is 4/4 clean on the same box.
              "  system_prompt: >-",
              "    Always call search_docs before answering a question about",
              "    the user's files, and cite the source path you used. Call",
              "    transcribe only for audio files. If the documents do not",
              "    contain the answer, say so plainly rather than guessing.",
              "",
              "rag:",
              "  embeddings:",
              "    provider: genai",
              # The path the README's optimum-cli command actually exports to,
              # and the field's own default two tables above. The "-ov" suffix
              # here matched neither, so the example could not run: `ovat
              # index` stopped at "embeddings model not found".
              "    model: models/bge-small-en-v1.5",
              "    dim: 384",
              "  retriever:",
              "    provider: sqlite-vec",
              "    db_path: ovat_index.db",
              "```",
              ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="fail if the committed doc is out of date")
    args = parser.parse_args()

    generated = render()
    if args.check:
        try:
            with open(OUTPUT, encoding="utf-8") as handle:
                current = handle.read()
        except OSError:
            print(f"{OUTPUT} is missing; run this script without --check")
            return 1
        if current != generated:
            print(f"{OUTPUT} is out of date; re-run this script")
            return 1
        print(f"{OUTPUT} is current")
        return 0

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as handle:
        handle.write(generated)
    print(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
