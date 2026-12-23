# ovat/config/workflow.py
"""Strict Pydantic schema and loader for OVAT ``workflow.yml`` files.

Validates model configuration, tools, agent runtime selection, RAG settings,
subagents, and A2A serving options into a typed ``WorkflowConfig`` instance.
"""
import os
import re
from typing import Literal
from urllib.parse import urlsplit

import yaml
from pydantic import (BaseModel, ConfigDict, Field, field_validator,
                      model_validator)


# What an environment variable name looks like (POSIX shell rules). Anything
# else in a field that wants a NAME is almost certainly a pasted secret.
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# The values each choice field accepts. Checked when the YAML loads, so a typo
# such as `device: GPUU` is one error naming the field, not a failure later in
# a server, a pipeline or the factory. The factory reads these same tuples.
AGENT_TYPES = ("native", "react", "llamaindex", "openai-agents")
TOOL_TYPES = ("builtin", "mcp_stdio", "mcp_http", "mcp_sse", "a2a")
MODEL_PROVIDERS = ("ovms", "genai")
EMBEDDINGS_PROVIDERS = ("genai", "ovms")
RETRIEVER_PROVIDERS = ("sqlite-vec", "memory")
_RETRIEVER_ALIASES = ("sqlite_vec", "in-memory", "in_memory")
# OpenVINO device names. A suffix is allowed: GPU.1 picks a card,
# AUTO:GPU,CPU and HETERO:GPU,CPU list devices.
_DEVICES = ("CPU", "GPU", "NPU", "AUTO", "HETERO", "MULTI")


def _one_of(value: str, allowed: tuple, what: str, extra: tuple = ()) -> str:
    if value not in allowed + extra:
        raise ValueError(f"Unknown {what} '{value}'. Supported: "
                         f"{', '.join(allowed)}.")
    return value


def _check_device(value: str | None, field: str) -> str | None:
    if value is None:
        return value
    base = re.split(r"[.:]", value, maxsplit=1)[0]
    if base not in _DEVICES:
        raise ValueError(f"{field} '{value}' is not an OpenVINO device. Use "
                         f"CPU, GPU or NPU (or GPU.1, AUTO, HETERO:GPU,CPU).")
    return value


class StrictModel(BaseModel):
    """Base for every config section: unknown YAML keys are ERRORS.

    pydantic's default silently IGNORES keys it does not know, so a typo like
    `max_iteration:` (missing s) would just... do nothing, and the default
    would quietly apply. extra="forbid" turns typos into immediate, named
    errors; for a config-driven toolkit that is the whole safety story.
    """

    model_config = ConfigDict(extra="forbid")


class ModelConfig(StrictModel):
    """Which model to talk to and how. Mirrors the OVMS serving settings."""

    name: str                                   # the model name OVMS serves
    # Which LLM backend runs this model. The same knob EmbeddingsConfig and
    # RetrieverConfig already have; ModelConfig was the one place it was
    # missing, which is why build_llm could only ever return OVMS.
    #   ovms  = the OVMS server at ovms_url (tool calling works)
    #   genai = local openvino_genai on this machine, NO server needed, but
    #           it cannot request tools at all (see llm_genai.chat), so it is
    #           plain chat rather than an agent. `ovat chat` is the better
    #           local path; this exists so the contract is honest.
    provider: str = "ovms"
    device: str = "CPU"                         # CPU, GPU, or NPU
    ovms_url: str = "http://localhost:8000/v3"  # OVMS OpenAI-compatible endpoint
    # Port for OVMS to bind to when running via `ovat serve`. It may differ
    # from the port in ovms_url on purpose: examples/plano puts a gateway on
    # 8000 in front of OVMS on 8002.
    ovms_port: int = Field(default=8000, ge=1, le=65535)
    # How OVMS decodes tool calls. None means "derive it from the model name"
    # (see _derive_tool_parser below); an explicit value always wins.
    tool_parser: str | None = None
    # reasoning_parser enables structured reasoning separation for models that
    # emit dedicated reasoning tags; leave None for standard chat/instruct models.
    reasoning_parser: str | None = None
    # Turn a thinking model's reasoning on or off via the chat template's
    # `enable_thinking` flag. None preserves the template default; sent to
    # OVMS via chat_template_kwargs and to openvino_genai via ChatHistory context.
    enable_thinking: bool | None = None
    # Used by `ovat serve` to locate or pull the model repository on disk.
    source_model: str | None = None             # HF id, e.g. OpenVINO/Qwen3-8B-int4-ov
    model_repository_path: str = "models"       # folder on disk where models live
    # Cap on ONE HTTP request to OVMS. Without any cap the OpenAI SDK waits
    # ~10 minutes on a hung server, so a number is still needed; the question
    # is only which one.
    #
    # 120s looked generous and was not. Measured on a CPU-only Ubuntu 24.04
    # box with Qwen3.5-0.8B: a plain 32-token completion comes back in ONE
    # SECOND, so the server is plainly healthy -- but an agent request carries
    # the system prompt, the tool schemas and the whole history, and a verbose
    # small model then generates for minutes on CPU. The first cold run took
    # 1056s. What the user saw was "Request timed out." from a server that was
    # answering fine, which reads as a broken install on the very first
    # command a new user runs.
    #
    # 20 minutes. That is long enough that no honest CPU generation is cut
    # off, and the cost is the opposite case: a genuinely wedged server now
    # takes 20 minutes to say so rather than 2. That trade is deliberate. A
    # slow machine is COMMON and the failure is silent and confusing; a hung
    # server is RARE and, when it happens, `ovat doctor` names it in seconds.
    # Anyone who wants the old behaviour sets this to 120 in their workflow.
    request_timeout: float = 1200.0
    # Sampling temperature, applied by EVERY engine. It lives here rather
    # than in each engine because two of them used to hardcode 0 while the
    # other two took the server's default, which made a cross-engine
    # benchmark meaningless: react and llamaindex returned byte-identical
    # answers across repeated runs while native and openai-agents varied, so
    # their tight run-to-run spread measured determinism, not stability.
    # 0.0 by default: an agent that has to emit well-formed tool calls wants
    # the most likely token, and a reproducible run is worth more here than a
    # varied one.
    temperature: float = Field(default=0.0, ge=0)
    # Ceiling on ONE reply, sent to OVMS as max_tokens.
    #
    # WHY THERE IS A DEFAULT AT ALL. Nothing capped a generation before this,
    # on any engine: OVMSLLMProvider defaulted max_tokens to None and omitted
    # the key, and no config field existed to set one. A model that never
    # emits a stop token therefore generates until the CLIENT gives up, which
    # is 1200s (request_timeout) for `ovat run` and 600s for a bench worker.
    #
    # That is not hypothetical, and it is not one engine's bug. Measured on
    # this machine: llamaindex ran 13 minutes on one request, and on a
    # separate occasion the native loop ran past 600s -- different engines,
    # different positions in the bench, same unbounded generation. Its
    # signature in ovms.log is the KV cache climbing monotonically for the
    # whole run (0.62 -> 3.6 GB in ~9 minutes, one scheduled request), because
    # every new token needs more cache. The cache growth is the SYMPTOM; the
    # runaway is the cause, which is the opposite of how it was first read.
    #
    # Greedy decoding makes it likelier, and this project asks for greedy
    # decoding: temperature defaults to 0.0 just above, and degenerate
    # repetition is a well-known failure mode of it.
    #
    # 4096 is chosen against measurement, not taste. The longest legitimate
    # answers seen here are 458-929 completion tokens, so this is roughly 4x
    # headroom over anything real, while turning a ten-minute hang into a
    # bounded reply that `finish_reason: "length"` labels honestly. Set it to
    # None to restore the old unbounded behaviour.
    max_tokens: int | None = Field(default=4096, gt=0)
    # Sampling beyond temperature. Every one defaults to None, which means
    # "do not send it", so OVMS's own defaults apply and no existing config
    # changes behaviour.
    #
    # WHY THEY EXIST. The Qwen3.5 model card recommends presets built from
    # these (non-thinking, general tasks: temperature 0.7, top_p 0.8, top_k
    # 20, presence_penalty 1.5). The warning that greedy decoding "can lead
    # to performance degradation and endless repetitions" is on the Qwen3
    # card (Qwen/Qwen3-8B), not Qwen3.5's; Qwen3.5's card only says
    # presence_penalty can reduce endless repetitions. OVMS accepts all of them
    # (docs/model_server_rest_api_chat.md). Measured on OVMS 2026.4.1
    # (2026-10-08): the Qwen3.5 card's thinking preset showed no measurable
    # effect on OVAT's agents, so nothing here is switched on.
    #
    # seed makes a sampled run repeatable, the job temperature 0.0 was doing.
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=-1)     # -1 = all tokens
    min_p: float | None = Field(default=None, ge=0, le=1)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    seed: int | None = Field(default=None, ge=0, le=4294967295)
    # Prefix caching reuses KV-cache across turns that share a prefix (the
    # whole conversation history does): a big multi-turn speedup. A knob
    # because not every OVMS build/device supports it; was hardcoded before.
    enable_prefix_caching: bool = True
    # Where the ovms executable lives (file or its folder). On Windows OVMS
    # is usually unzipped somewhere (setupvars.bat setups) and NOT on PATH,
    # so `ovat serve`/`ovat models` accept the location here. Also settable
    # via the OVAT_OVMS environment variable; PATH still works too.
    ovms_binary: str | None = None
    # KV cache OVMS may use, in GB. None means "do not pass the flag", so the
    # server keeps its own default and this changes nothing for anyone who
    # does not set it.
    #
    # SETTING THIS CHANGES THE KIND OF CACHE, not just its size. Unset, OVMS
    # allocates dynamically and the cache GROWS -- measured here, 248.5 MB ->
    # 5.6 GB across one session, sitting at or near 100% of whatever was
    # allocated at the time for 61.6% of all readings. Set, the log says
    # `Cache type: static` and the size stops moving (a flat 999.6 MB at
    # --cache_size 1). Only in that second regime does "98-100%" mean the
    # cache is actually full.
    #
    # Why it is worth having. A static cache that fills has a documented
    # consequence: OVMS preempts requests and recomputes them, and "when
    # preemption is not possible ... the request gets terminated when no more
    # cache can be assigned to it, even before reaching stopping criteria"
    # (docs/llm/reference.md). A generation cut there can halve a
    # `<tool_call>` block, and a parser cannot decode a fragment -- it passes
    # it through as prose and the agent answers having run no tool.
    #
    # The earlier note here claimed that mechanism as the measured cause of a
    # 4/4-vs-17/17 result on a DYNAMIC cache. That inference does not hold:
    # with three fifths of all dynamic readings above 95%, "it failed at
    # 98-100%" is a base rate rather than a finding. The mechanism above is
    # documented; that it caused those particular failures is not established.
    #
    # INT, NOT FLOAT, and that is not a detail. OVMS declares this option as
    # `optional uint64 cache_size` (docs/llm/reference.md), and its parser
    # rejects anything with a decimal point. A float field stringified even a
    # whole number as "1.0", so EVERY value of this setting made the server
    # refuse to start:
    #
    #     error parsing options: Argument '1.0' failed to parse
    #
    # which `ovat serve` surfaced only as "OVMS exited without becoming
    # ready". The setting had therefore never worked once since it was added.
    # Whole GB is also all OVMS can express, so an int is the honest type: a
    # request for 1.5 GB is now a config error naming the constraint, rather
    # than a server that silently will not boot.
    ovms_cache_size_gb: int | None = Field(default=None, gt=0)

    # Longest prompt OVMS will accept, sent as --max_prompt_len.
    #
    # THIS IS AN NPU BLOCKER, not a tuning knob. OVMS caps an NPU prompt at
    # 1024 tokens unless this is passed, and one agent turn is a system prompt
    # plus every tool schema plus the history -- which passes 1024 almost at
    # once. MEASURED on an AI PC serving Qwen3-8B-int4-cw-ov on NPU: the very
    # first chat message came back as
    #
    #   Mediapipe execution failed ... node "LLMExecutor" failed:
    #   Input length exceeds the maximum allowed length
    #
    # which names neither the cap nor the flag that raises it. The flag was
    # documented in two comments here and passed by nothing.
    #
    # Left as None on GPU and CPU, where OVMS's own default is generous and
    # this should not be second-guessed. On NPU an unset value becomes
    # NPU_DEFAULT_MAX_PROMPT_LEN below, because the alternative is a device
    # that cannot answer a single agent question out of the box.
    ovms_max_prompt_len: int | None = Field(default=None, gt=0)

    # Make OVMS constrain each tool call to the request's tool schema while it
    # generates (--enable_tool_guided_generation, XGrammar). In OVMS since
    # July 2025 and in the 2026.2.1 parameter table; OVAT never passed it.
    # Measured on the AI PC: Qwen3.5 wrote malformed <parameter> markup 4
    # times in 5 on a fresh server, the drift Ollama #18563 also records.
    # Measured on OVMS 2026.4.1 (2026-10-08), 15 questions x 4 engines: 55/60
    # with it on against 56/60 off, so it stays off.
    ovms_tool_guided_generation: bool = False
    # Total context window of the model in tokens (used by the TUI context
    # indicator). When unset, OVAT reads max_position_embeddings from a local
    # model folder's config.json (or ovms_max_prompt_len on NPU), or 0 when
    # the window is unknown.
    context_window: int | None = Field(default=None, gt=0)

    # Which network address `ovat serve` tells OVMS to listen on
    # (--rest_bind_address). OVMS's own default is every interface, 0.0.0.0,
    # and with no API key its /v3 endpoints need no password (both from the
    # OVMS parameter table). So a plain `ovat serve` used to put the model on
    # the whole network. 127.0.0.1 keeps it on this machine; set 0.0.0.0 (or
    # use `ovat serve --host`) to reach it from another one.
    ovms_bind_address: str = "127.0.0.1"
    # The NAME of an environment variable that holds an API key, never the
    # key itself, so the secret stays out of the YAML. When set, `ovat serve`
    # hands the key to OVMS (--api_key_file) and every OVAT client sends it.
    # OVMS checks it on the /v3 generation endpoints only.
    ovms_api_key_env: str | None = None

    # Which OVMS parser suits which model family. Data, not branching, so a
    # new family is one line. Longest prefix first: "qwen3.5" has to be tested
    # before "qwen3", or every Qwen3.5 model matches the Qwen3 rule.
    # Qwen3.5 is measured on live OVMS (see AGENTS.md). The rest are the pairs
    # OVMS 2026.2.1's own demos start a model with (agentic_ai and
    # code_local_assistant READMEs), matched no wider than the model named
    # there: OVMS documents phi4 for Phi-4-mini, not for every Phi-4.
    # Gemma 4 is measured too (E4B on OVMS 2026.4.1, 2026-12-23: search,
    # files, shell, todo and delegate all decoded with gemma4).
    # mistral and lfm2 are parsers OVMS accepts but pairs with no model in
    # its docs, so they are left to the fallback rather than guessed.
    _PARSER_BY_FAMILY = (("qwen3.5", "qwen3coder"),
                         ("qwen3_5", "qwen3coder"),
                         ("qwen3.6", "qwen3coder"),
                         ("qwen3-coder", "qwen3coder"),
                         ("qwen3", "hermes3"),
                         ("qwen2", "hermes3"),
                         ("gemma-4", "gemma4"),
                         ("phi-4-mini", "phi4"),
                         ("gpt-oss", "gptoss"),
                         ("llama-3.2", "llama3"),
                         ("devstral", "devstral"))
    _DEFAULT_TOOL_PARSER = "hermes3"

    @field_validator("ovms_api_key_env")
    @classmethod
    def _api_key_env_is_a_variable_name(cls, value):
        """A name like OVAT_OVMS_KEY. Someone pasting the key itself here is
        the mistake this catches: it would sit in the YAML in plain text."""
        if value is not None and not _ENV_NAME.fullmatch(value):
            raise ValueError(
                "ovms_api_key_env must be the NAME of an environment "
                "variable (letters, digits and _, not starting with a "
                f"digit), not the key itself. Got {value!r}.")
        return value

    def ovms_api_key(self) -> str | None:
        """The API key from the environment, or None when none is configured.

        Raises ValueError when the variable is named but not set, because
        sending no key to a server that wants one only comes back as a bare
        401 that names neither the variable nor the setting.
        """
        if self.ovms_api_key_env is None:
            return None
        key = os.environ.get(self.ovms_api_key_env, "")
        if not key:
            raise ValueError(
                f"model.ovms_api_key_env names {self.ovms_api_key_env}, but "
                f"that environment variable is not set. Set it to the OVMS "
                f"API key, or remove ovms_api_key_env from the workflow.")
        return key

    @field_validator("provider")
    @classmethod
    def _known_provider(cls, value):
        return _one_of(value, MODEL_PROVIDERS, "model provider")

    @field_validator("device")
    @classmethod
    def _known_device(cls, value):
        return _check_device(value, "model.device")

    @model_validator(mode="after")
    def _top_k_is_never_zero(self):
        """OVMS reads -1 as "all tokens" and N >= 1 as a cut-off; 0 is
        neither, and would silently mean whatever the server decides."""
        if self.top_k == 0:
            raise ValueError("top_k must be -1 (all tokens) or at least 1")
        return self

    @model_validator(mode="after")
    def _url_and_port_agree(self):
        """One of ovms_url and ovms_port, on this machine, says the other.

        `ovms_url: http://localhost:8001/v3` alone made `ovat serve` start on
        8000 while every other command talked to 8001. Both written down stay
        as they are: a gateway in front of OVMS needs them to differ
        (examples/plano)."""
        given = self.model_fields_set
        parts = urlsplit(self.ovms_url)
        try:
            port, host = parts.port, (parts.hostname or "").lower()
        except ValueError:
            return self             # not a usable port; the URL check says so
        if host not in ("localhost", "127.0.0.1", "::1"):
            return self
        if "ovms_url" in given and "ovms_port" not in given and port:
            self.ovms_port = port
        elif "ovms_port" in given and "ovms_url" not in given:
            self.ovms_url = f"http://localhost:{self.ovms_port}/v3"
        return self

    @model_validator(mode="after")
    def _derive_tool_parser(self):
        """Fill in tool_parser from the model name when it was left out.

        The field used to default to a hardcoded "hermes3", which is WRONG for
        Qwen3.5 -- that family emits <function=..><parameter=..> and hermes3
        expects a JSON body, so nothing decodes and the agent answers fluently
        having called no tool. Every shipped config names qwen3coder, so the
        bad default was latent by convention only: any config a user wrote
        themselves without the field hit it.

        "auto" is not the fix either. Measured on live OVMS 2026.2.1: with no
        --tool_parser flag it selected no parser at all and returned tool
        calls as text. OVMS 2026.4.1 does detect qwen3coder for Qwen3.5
        (measured 2026-10-08), but scored no better than the derived value,
        and a named parser also keeps a 2026.2.1 install working. So OVAT derives the answer from information it already
        has -- the model name -- and falls back to the historical default for
        families it does not recognise, rather than guessing.

        An explicit value is never touched.
        """
        if self.tool_parser is None:
            name = (self.name or "").lower()
            self.tool_parser = next(
                (parser for family, parser in self._PARSER_BY_FAMILY
                 if family in name),
                self._DEFAULT_TOOL_PARSER)
        return self


class ToolConfig(StrictModel):
    """One tool the agent is allowed to use."""

    name: str                       # Must match a supported builtin or custom tool
    # "builtin" runs an in-process OVAT tool (e.g. search_docs, transcribe).
    # "mcp_stdio" launches `command` as an MCP server subprocess and imports
    # every tool it advertises.
    type: str = "builtin"
    command: list[str] | None = None  # the mcp_stdio server launch command
    # Extra environment for an mcp_stdio server. The mcp SDK starts a server
    # with only a short allowlist of the parent's variables (HOME, PATH, ...)
    # on purpose, so a third-party server cannot read every secret in the
    # shell. That also meant OVAT's own servers never saw OVAT_WHISPER_MODEL
    # and friends. Listing a variable here passes it on; ${VAR} in a value is
    # expanded from the parent, so a secret can stay out of the YAML.
    env: dict[str, str] | None = None
    # Extra HTTP headers for an mcp_http or mcp_sse server. ${VAR} in a value
    # is expanded from the parent environment, just like env above.
    headers: dict[str, str] | None = None

    # Where this tool's own weights live, and what runs them. Only the tools
    # that load a model read these: `transcribe` and `describe_image`.
    #
    # WHY THEY ARE HERE rather than in the environment. They used to be
    # OVAT_WHISPER_MODEL and OVAT_VLM_MODEL, set by `export` before the run.
    # That makes workflow.yml an incomplete description of the agent: hand the
    # file to a colleague, a CI runner or a container and the run fails, with
    # nothing in the file to say what is missing. A workflow should be the
    # whole answer.
    #
    # Naming, deliberately: `model`, not `whisper_model`. The tool is
    # `transcribe`, and any OpenVINO speech-to-text export can serve it -- the
    # old env var named one family and implied the rest were unsupported.
    #
    # Unset means fall back to the env var, then to the tool's documented
    # default, so nothing that works today stops working.
    model: str | None = None
    device: str | None = None       # CPU, GPU or NPU; unset asks DeviceManager

    @field_validator("type")
    @classmethod
    def _known_type(cls, value):
        if value not in TOOL_TYPES:
            raise ValueError(f"Unsupported tool type '{value}'. Supported: "
                             f"{', '.join(TOOL_TYPES)}.")
        return value

    @field_validator("device")
    @classmethod
    def _known_device(cls, value):
        return _check_device(value, "tools[].device")

    # type: a2a, mcp_http or mcp_sse. For a2a, another agent reached over A2A
    # and used as ONE tool; for mcp_http and mcp_sse, a remote MCP server
    # whose advertised tools are imported just like mcp_stdio.
    url: str | None = None          # base URL of the remote agent or MCP server
    # The NAME of the environment variable holding the bearer token, never
    # the token itself: a workflow is a file people share and commit.
    token_env: str | None = None
    timeout: float | None = Field(default=None, gt=0)   # unset: 900 s (a2a) / 30 s (mcp)
    description: str | None = None  # replaces the card's text in the menu
    # type: mcp_stdio, mcp_http, mcp_sse: how long ONE tool call may take.
    call_timeout: float | None = Field(default=None, gt=0)   # unset: 120 s

    # Whether the tool may run: allow, ask (a person says yes first; with
    # nobody to ask, as in `ovat run`, that means no), or deny. Unset: ask
    # for anything that sends data off this machine (an a2a tool on another
    # host), allow for the rest, so existing workflows behave as before.
    permission: Literal["allow", "ask", "deny"] | None = None

    # The builtin web_search tool: which search service answers. Not required
    # here on purpose: a web_search with no provider loads, and the tool then
    # tells the person how to set it up (a workflow shared without a key
    # should still start). api_key_env is the NAME of the variable holding
    # the key, never the key, like token_env above.
    provider: Literal["searxng", "tavily", "serper", "brave"] | None = None
    base_url: str | None = None     # searxng: the address of your instance
    api_key_env: str | None = None

    @model_validator(mode="after")
    def _search_fields_belong_to_web_search(self):
        used = [k for k, v in (("provider", self.provider),
                               ("base_url", self.base_url),
                               ("api_key_env", self.api_key_env))
                if v is not None]
        if used and not (self.type == "builtin"
                         and self.name == "web_search"):
            raise ValueError(f"{', '.join(used)} only apply to the builtin "
                             f"web_search tool")
        if self.api_key_env is not None:
            _check_env_name(self.api_key_env, "api_key_env")
        return self

    @model_validator(mode="after")
    def _call_timeout_is_for_mcp(self):
        if self.call_timeout is not None and not self.type.startswith("mcp_"):
            raise ValueError("call_timeout only applies to type: mcp_stdio, "
                             "mcp_http and mcp_sse tools")
        return self

    @model_validator(mode="after")
    def _env_needs_a_subprocess(self):
        """A builtin runs inside this process, where an env would do nothing."""
        if self.env and self.type != "mcp_stdio":
            raise ValueError("env only applies to type: mcp_stdio tools, "
                             "which run as their own process")
        if self.headers and self.type not in ("mcp_http", "mcp_sse"):
            raise ValueError("headers only apply to type: mcp_http and "
                             "type: mcp_sse tools")
        return self

    @model_validator(mode="after")
    def _a2a_fields_belong_to_a2a(self):
        """url and friends mean nothing to a builtin, so say so by name."""
        if self.description is not None and self.type != "a2a":
            raise ValueError("description only applies to type: a2a tools")
        remote_only = {"url": self.url, "token_env": self.token_env,
                       "timeout": self.timeout}
        if self.type not in ("a2a", "mcp_http", "mcp_sse"):
            used = [k for k, v in remote_only.items() if v is not None]
            if used:
                raise ValueError(f"{', '.join(used)} only apply to "
                                 f"type: a2a, mcp_http or mcp_sse tools")
            return self
        if not self.url or not self.url.startswith(("http://", "https://")):
            raise ValueError(
                f"a type: {self.type} tool needs url: http(s)://host:port, "
                f"the address of the remote server or agent")
        if self.token_env is not None:
            _check_env_name(self.token_env, "token_env")
        return self


class AgentConfig(StrictModel):
    """How the agent loop behaves."""

    # Execution engine running the agent loop. "native" uses ovat.agent.loop;
    # framework adapters delegate to optional extras:
    #   react          LangChain      (pip install 'ovat[langchain]')
    #   llamaindex     LlamaIndex     (pip install 'ovat[llamaindex]')
    #   openai-agents  OpenAI Agents  (pip install 'ovat[openai-agents]')
    # A str checked against AGENT_TYPES rather than a Literal, so the error
    # is one sentence naming every engine.
    type: str = "native"
    max_iterations: int = Field(default=10, ge=1)   # cap on model-tool rounds
    system_prompt: str | None = None    # optional persona for the agent
    # Add the project folder's AGENTS.md (and OVAT.md) to the system prompt
    # when the agent is built. Off by default: an existing workflow must not
    # start reading files it never read before.
    project_context: bool = False

    @field_validator("type")
    @classmethod
    def _known_engine(cls, value):
        if value not in AGENT_TYPES:
            raise ValueError(f"Unknown agent type '{value}'. Supported: "
                             f"{', '.join(AGENT_TYPES)}.")
        return value


class EmbeddingsConfig(StrictModel):
    """Which embedder turns text into vectors, and where it runs.

    The whole point of pulling this into config is the ABC swap: change
    `provider` from genai to ovms and a different concrete EmbeddingsProvider
    gets built, with no code edit anywhere else.
    """

    provider: str = "genai"     # genai = local openvino_genai; ovms = server /v3
    # For genai this is a path to an OpenVINO model folder on disk. For ovms it
    # is the served model name. Same field, read differently per provider.
    model: str = "models/bge-small-en-v1.5"
    device: str = "CPU"         # genai only: CPU or NPU on the AI PC
    dim: int = Field(default=384, ge=1)   # bge-small emits 384 floats

    @field_validator("provider")
    @classmethod
    def _known_provider(cls, value):
        return _one_of(value, EMBEDDINGS_PROVIDERS, "embeddings provider")

    @field_validator("device")
    @classmethod
    def _known_device(cls, value):
        return _check_device(value, "rag.embeddings.device")


class RetrieverConfig(StrictModel):
    """Which vector store holds the chunks and answers nearest-neighbour search."""

    # Two backends, both behind the same RetrieverProvider socket:
    #   sqlite-vec  persists to db_path, so an index survives between
    #               `ovat index` and a later `ovat run`. The default, because
    #               that separation is the normal way RAG is used here.
    #   memory      holds everything in the process and keeps no file. Nothing
    #               survives the run, so indexing and querying have to happen
    #               in the SAME process -- good for a demo, a test, or a
    #               machine where SQLite itself is the problem.
    # usearch/hnsw can slot in later without touching the factory call.
    provider: str = "sqlite-vec"
    # Where sqlite-vec keeps the index. Ignored by the memory backend, which
    # has nowhere to put it.
    db_path: str = "ovat_index.db"

    @field_validator("provider")
    @classmethod
    def _known_provider(cls, value):
        return _one_of(value, RETRIEVER_PROVIDERS, "retriever provider",
                       extra=_RETRIEVER_ALIASES)


class ChunkConfig(StrictModel):
    """How `ovat index` slices a document before embedding it."""

    size: int = Field(default=512, ge=1)    # characters per chunk
    # Characters shared with the next chunk, so meaning is not cut in half at
    # a boundary. Smaller than size, or the window would never move forward.
    overlap: int = Field(default=64, ge=0)

    @model_validator(mode="after")
    def _overlap_is_smaller_than_size(self):
        if self.overlap >= self.size:
            raise ValueError(
                f"rag.chunk.overlap ({self.overlap}) must be smaller than "
                f"rag.chunk.size ({self.size}).")
        return self


class RagConfig(StrictModel):
    """The retrieval-augmented-generation block that powers search_docs.

    Heads up: this whole section is optional. Leave it out and search_docs runs
    in stub mode (handy for wiring tests). Add it and the factory builds a real
    embedder + retriever and search_docs returns real chunks with citations.
    """

    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    retriever: RetrieverConfig = Field(default_factory=RetrieverConfig)
    chunk: ChunkConfig = Field(default_factory=ChunkConfig)


def _check_env_name(value: str, field: str) -> None:
    if not _ENV_NAME.fullmatch(value):
        raise ValueError(
            f"{field} takes the NAME of an environment variable (like "
            f"OVAT_A2A_TOKEN), not a token. Put the token in that variable, "
            f"so it never sits in a file people share.")


class SubagentAPIConfig(StrictModel):
    """A model behind any OpenAI-compatible API (a cloud provider, a remote
    OVMS, vLLM, Ollama ...). It sees only the task text it is sent."""

    base_url: str                   # e.g. https://api.mistral.ai/v1
    model: str
    # NAME of the environment variable holding the API key, never the key.
    api_key_env: str | None = None
    max_tokens: int = Field(default=2048, gt=0)
    temperature: float = Field(default=0.0, ge=0)
    timeout: float = Field(default=300.0, gt=0)
    # Qwen3 and Qwen3.5 behind OVMS, vLLM and similar think by default. False
    # sends chat_template_kwargs {enable_thinking: false}. Unset sends nothing,
    # which is right for a provider that does not know the field.
    enable_thinking: bool | None = None

    @model_validator(mode="after")
    def _key_is_a_variable_name(self):
        if self.api_key_env is not None:
            _check_env_name(self.api_key_env, "api_key_env")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("api.base_url must start with http:// or https://")
        return self


class SubagentA2AConfig(StrictModel):
    """Another agent reached over A2A (OVAT or not)."""

    url: str
    token_env: str | None = None
    timeout: float = Field(default=900.0, gt=0)

    @model_validator(mode="after")
    def _check(self):
        if not self.url.startswith(("http://", "https://")):
            raise ValueError("a2a.url must start with http:// or https://")
        if self.token_env is not None:
            _check_env_name(self.token_env, "token_env")
        return self


_SUBAGENT_NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}")


class SubagentConfig(StrictModel):
    """A specialist the agent can hand a whole task to (the `delegate` tool).

    Exactly one of `workflow`, `api` or `a2a` says where it runs. Each task
    starts a fresh conversation: the subagent sees the task text, not this
    chat, which keeps both contexts small.
    """

    name: str
    description: str                # what the main model reads to choose it
    workflow: str | None = None     # another OVAT workflow, run in-process
    api: SubagentAPIConfig | None = None
    a2a: SubagentA2AConfig | None = None
    system_prompt: str | None = None    # for `api` subagents
    # Unset: ask for api, and for a2a off this machine; allow otherwise.
    permission: Literal["allow", "ask", "deny"] | None = None

    @model_validator(mode="after")
    def _exactly_one_place(self):
        if not _SUBAGENT_NAME.fullmatch(self.name):
            raise ValueError(
                f"subagent name {self.name!r}: lowercase letters, digits, "
                f"- and _, starting with a letter")
        places = [k for k in ("workflow", "api", "a2a")
                  if getattr(self, k) is not None]
        if len(places) != 1:
            raise ValueError(
                f"subagent {self.name} needs exactly one of workflow, api or "
                f"a2a (found: {', '.join(places) or 'none'})")
        return self


class A2ASkillConfig(StrictModel):
    """One skill advertised on the Agent Card. The spec requires tags."""

    id: str
    name: str
    description: str
    tags: list[str] = Field(default_factory=lambda: ["ovat"], min_length=1)
    examples: list[str] = Field(default_factory=list)


class A2AServerConfig(StrictModel):
    """How `ovat a2a serve` shows this workflow to other agents.

    Every default is the safe one: this machine only, a token always,
    file names (not paths) in citations, and a log of every answer that
    leaves. Loosening any of them is a line someone has to write.
    """

    name: str | None = None              # card name; default: the file stem
    # The card is PUBLIC. Never defaults to the system prompt, which can hold
    # private instructions.
    description: str | None = None
    skills: list[A2ASkillConfig] | None = None   # None: one per exposed tool
    host: str = "127.0.0.1"
    port: int = Field(default=9100, gt=0, lt=65536)
    public_url: str | None = None        # what the card says, behind a tunnel
    # caller name -> NAME of the env var holding that caller's token. Empty:
    # one generated token for the project (in ~/.ovat, never the project:
    # see ovat/a2a/tokens.py), for a caller named "local".
    tokens: dict[str, str] = Field(default_factory=dict)
    # None: the safe default set (no tool that takes a file path, no MCP
    # tool). A list names exactly which tools a remote caller may trigger.
    expose_tools: list[str] | None = None
    expose_sources: Literal["names", "full", "none"] = "names"
    max_message_chars: int = Field(default=8000, gt=0)
    max_queue: int = Field(default=4, ge=0)
    rate_limit_per_min: int = Field(default=30, gt=0)
    # One OVMS on one iGPU serves everyone, and a CPU run was measured at
    # 1056 s, so the default is long rather than tidy.
    task_timeout_s: float = Field(default=900.0, gt=0)
    max_contexts: int = Field(default=16, gt=0)
    max_turns_per_context: int = Field(default=20, gt=0)
    max_hops: int = Field(default=3, ge=1)
    # off by default: an authenticated caller is not the operator, and must
    # not approve `ask` tools on this machine unless the operator says so.
    allow_remote_approvals: bool = False
    audit_log: str | None = ".ovat/a2a/audit.jsonl"   # None: no log

    @model_validator(mode="after")
    def _tokens_are_variable_names(self):
        for caller, env in self.tokens.items():
            if not caller:
                raise ValueError("a2a.server.tokens: a caller name is empty")
            _check_env_name(env, f"a2a.server.tokens.{caller}")
        return self


class A2AConfig(StrictModel):
    """Agent2Agent settings. Only `ovat a2a serve` reads `server`."""

    server: A2AServerConfig = Field(default_factory=A2AServerConfig)


class WorkflowConfig(StrictModel):
    """The whole workflow: one model, some tools, one agent, optional RAG."""

    model: ModelConfig
    # Separate empty list per instance via default_factory.
    tools: list[ToolConfig] = Field(default_factory=list)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    # None means "no RAG configured" -> search_docs stays in stub mode.
    rag: RagConfig | None = None

    # Extra directories searched for local OpenVINO model exports before
    # ./models, ~/models, and OVAT_MODELS, keeping workflows self-contained
    # when models live on separate drives or shared storage.
    model_search_paths: list[str] = Field(default_factory=list)

    # Agent2Agent: how `ovat a2a serve` exposes this workflow. None: the
    # workflow is not meant to be served (it still can be, with defaults).
    a2a: A2AConfig | None = None

    # Specialists the agent may hand a task to. When this list is not empty
    # the agent gets one extra tool, `delegate`, naming them.
    subagents: list[SubagentConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _tool_names_are_unique(self):
        # A repeated name used to overwrite the first entry silently, so a
        # `permission: deny` line followed by the same tool again came out as
        # an ordinary, asking tool.
        names = [t.name for t in self.tools]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(
                f"tool names must be unique, and these are listed more than "
                f"once: {', '.join(dupes)}. Keep one entry for each, with "
                f"the permission you want.")
        return self

    @model_validator(mode="after")
    def _subagent_names_are_unique(self):
        names = [s.name for s in self.subagents]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"subagent names must be unique: {', '.join(dupes)}")
        return self


def load_workflow(path: str) -> WorkflowConfig:
    """Read a YAML file from disk and validate it into a WorkflowConfig.

    Parses text with ``yaml.safe_load`` and validates the resulting mapping via
    Pydantic so schema errors surface immediately with clear field names.
    """
    with open(path, "r", encoding="utf-8") as f:
        # `or {}` because yaml.safe_load returns None for a file that is empty
        # or contains only comments. WorkflowConfig(**None) then raised
        # "argument after ** must be a mapping, not NoneType" -- a Python
        # internals message where the user needed "your workflow has no model
        # section". An empty mapping lets pydantic say that instead.
        data = yaml.safe_load(f) or {}
    # The SAME failure the comment above describes, one shape along: a file
    # that parses as a list or a scalar. `- model: x` gives a list, and
    # WorkflowConfig(**[...]) raised
    #
    #   TypeError: argument after ** must be a mapping, not list
    #
    # which escaped _load_config entirely -- it catches YAMLError and
    # ValidationError, and a TypeError is neither -- so the user got a
    # twelve-frame traceback where they needed one sentence. Fixing the None
    # case with `or {}` and leaving this one is the kind of near-miss that
    # only shows up when someone's editor reformats a file.
    if not isinstance(data, dict):
        raise ValueError(
            f"a workflow must be a YAML mapping of key: value pairs, but "
            f"{path} parses as a {type(data).__name__}. A leading '- ' makes "
            f"a list; remove it, or check the indentation of the first line.")
    config = WorkflowConfig(**data)
    _rebase_subagent_workflows(config, path)
    return config


def _rebase_subagent_workflows(config: WorkflowConfig, path: str) -> None:
    """A subagent's `workflow:` that is relative means "next to this file".

    It used to be read from the folder OVAT was started in, so a setup that
    worked from one folder failed from another, or from the TUI started
    elsewhere. A file that is not next to the parent but is in the current
    folder is still found there, so an older config keeps working."""
    base = os.path.dirname(os.path.abspath(path))
    for sub in config.subagents:
        if not sub.workflow or os.path.isabs(sub.workflow):
            continue
        beside = os.path.join(base, sub.workflow)
        if os.path.isfile(beside):
            sub.workflow = beside
