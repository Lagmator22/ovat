<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ovat-logo-dark.png">
  <img src="docs/assets/ovat-logo-light.png" width="520px" alt="OpenVINO Agentic Toolkit for AIPC">
</picture>

<h3 align="center">
Build a tool-calling AI agent on an Intel AI PC from one YAML file and one command.
</h3>

<p align="center">
 <a href="https://lagmator22.github.io/ovat-navigate/"><b>Docs site</b></a> • <a href="#quickstart"><b>Quickstart</b></a> • <a href="examples/"><b>Examples</b></a> • <a href="docs/workflow_yaml_reference.md"><b>Reference</b></a> • <a href="docs/ARCHITECTURE.md"><b>Architecture</b></a> • <a href="docs/BLOG.md"><b>Walkthrough</b></a> • <a href="#platform-support"><b>Platforms</b></a>
</p>

[![PyPI](https://img.shields.io/pypi/v/ovat)](https://pypi.org/project/ovat/)
[![Python](https://img.shields.io/pypi/pyversions/ovat)](https://pypi.org/project/ovat/)
[![License](https://img.shields.io/pypi/l/ovat)](LICENSE)

https://github.com/user-attachments/assets/c1facde1-b789-4df4-ae0f-7576ee8549e4

<sub>What OVAT is, on an Intel AI PC: one file, a check by <code>ovat doctor</code>, your own notes and a meeting recording (1:39).<br>
More videos: <a href="#agent-demo">it fixes a bug</a>, <a href="#engines-demo">four engines, one question</a>, <a href="#voice-demo">talk instead of type</a>.</sub>


</div>

```bash
pip install ovat
ovat setup                                    # install the model server, once
ovat init workflow.yml                        # write a starter config
ovat serve workflow.yml                       # start the model server
ovat run workflow.yml --input "what do my notes say about Q3?"
```

The starter config has no document index yet, so until you add a `rag:`
section `search_docs` answers with a placeholder. `ovat doctor workflow.yml`
says so. [Search your documents](#search-your-documents-rag) shows how to
index your notes.

An **agent** is a language model that can call your functions ("tools"):
search your files, transcribe a recording, describe an image. OVAT builds
that agent from a config file and runs it on your own machine, through
[OpenVINO Model Server](https://docs.openvino.ai/2026/model-server/ovms_what_is_openvino_model_server.html)
(OVMS). The model runs on your machine and needs no API key. OVAT sends
nothing on its own; see [What leaves the machine](#what-leaves-the-machine)
for the tools that do, when you add them.

> **New here?** The [OVAT docs site](https://lagmator22.github.io/ovat-navigate/)
> walks through the project and the codebase step by step.

> **GSoC 2026, OpenVINO project #18.** The full agent runs on Windows and
> Linux with an Intel CPU, GPU or NPU. macOS works for development and for
> local chat. See [Platform support](#platform-support).

---

## How it works

You write `workflow.yml`. OVAT checks it, wires up the model, the tools and
document search, and hands them to an **engine**: the loop that talks to the
model. The model runs on an OVMS server (Windows, Linux) or, for local chat,
inside the OVAT process itself.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/core-flow-dark.svg">
  <img src="docs/assets/diagrams/core-flow-light.svg" alt="One request flowing through OVAT: workflow.yml is checked against a strict schema, the agent factory wires the model, tools and search, one of four engines runs the loop, and the model runs on an OVMS server or locally through openvino_genai, on an Intel CPU, GPU or NPU. The answer comes back with its sources.">
</picture>

The engine runs a simple loop. It sends your question to the model. If the
reply asks for a tool, OVAT runs the tool and sends the result back. When a
reply asks for nothing, that reply is the answer.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/agent-loop-dark.svg">
  <img src="docs/assets/diagrams/agent-loop-light.svg" alt="The agent loop: the question goes to the model; a reply that asks for a tool makes the tool run as Python on your machine; the result goes back to the model; a reply with no tool call is the answer, shown with its sources. The loop stops after max_iterations rounds.">
</picture>

---

## Why OVAT

A tool-calling agent against OVMS is about 50 lines of code that every project
writes again: build the client, write each tool's JSON schema by hand, call the
model, check whether it asked for a tool, run the tool, add the result, loop,
cap the number of rounds, keep the history.

OVAT turns that into a config file:

```yaml
model:
  name: Qwen3.5-4B-int4-ov
  device: GPU
tools:
  - name: search_docs
    type: builtin
agent:
  type: native
  max_iterations: 10
```

The loop, the schemas, the history and the error handling are OVAT's job.
Moving from a 16 GB GPU machine to an 8 GB CPU laptop is a three-line edit:
compare [`examples/workflow.yml`](examples/workflow.yml) with
[`examples/minimal.yml`](examples/minimal.yml).

Every field, with its type, default and limits, is in
[`docs/workflow_yaml_reference.md`](docs/workflow_yaml_reference.md). That file
is generated from the code, so it cannot go out of date. A misspelt key is an
error, not something silently ignored.

---

## One config, four agent frameworks

`agent.type` picks the engine. Nothing else in the file changes: not the tools,
not the prompt, not a line of Python.

<a id="engines-demo"></a>

https://github.com/user-attachments/assets/c96179fc-8b35-4d1c-ad27-3c3287209a16

<sub>One question answered through all four engines, then a run trace and `ovat bench` (1:38).</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/engines-dark.svg">
  <img src="docs/assets/diagrams/engines-light.svg" alt="agent.type in workflow.yml selects one of four engines: native (built in), react (LangChain), llamaindex or openai-agents. All four talk to the same OVMS server with the same model, tools and endpoint.">
</picture>

`ovat bench` sends the same question through every engine against the same
server and prints the results side by side:

<div align="center">
<img src="docs/assets/screens/bench-tokens-all-four.png" width="800px" alt="ovat bench on examples/rag/workflow.yml on the Intel AI PC: native, react, llamaindex and openai-agents all answer ok, and every engine reports its tokens in and out and its tool calls.">
</div>

Recorded on an Intel AI PC (LunarLake, Arc 140V GPU) serving Qwen3.5-4B-int4-ov.
All four engines report the tokens OVMS counts. A number OVAT does not know
stays a dash instead of turning into a misleading `0`.

---

## Install

| | Needs | Notes |
| --- | --- | --- |
| **Python** | 3.10 to 3.14 | `python3 --version` |
| **OS (full agent)** | Windows 11, Ubuntu 22.04 or 24.04, RHEL 9 | OVMS is x86-64 only |
| **OS (development)** | the above, plus macOS | everything except serving |
| **RAM** | 8 GB minimum, 16 GB comfortable | the default model wants about 5 GB |
| **Disk** | about 8 GB, or about 15 GB with RAG | RAG pulls in torch through the `convert` extra |

```bash
pip install ovat
```

Extras, so you install only what you need:

| Extra | Gives you |
| --- | --- |
| *(none)* | the native engine, all built-in tools, MCP, RAG, telemetry |
| `langchain`, `llamaindex`, `openai-agents` | the matching `agent.type` |
| `tui` | the agent TUI (`ovat`, `ovat tui` or `ovat agent`) and local voice dictation. On Linux, voice needs the system library `libportaudio2` |
| `a2a` | the Agent2Agent server and client (`ovat a2a ...`, `type: a2a`) |
| `pdf` | reading PDFs: `read_file`, `ovat index` and PDFs dropped on the agent TUI (part of `tui`) |
| `convert` | `optimum-cli`, to convert Hugging Face models to OpenVINO format |
| `all` | everything above except `convert` |
| `dev` | `all`, plus pytest |

```bash
pip install "ovat[all]"
```

Then install the model server, once per machine:

```bash
ovat setup
```

It picks the right OVMS download for your OS (and, on Linux, your distro),
checks its SHA-256, and unpacks it into `~/.ovat/ovms`. **Nothing is added to
`PATH` and no environment variable is needed.** OVAT is tested against
**OVMS 2026.4.1**. If you already have an older OVMS, `ovat setup` and
`ovat doctor` say so, and `ovat setup --force` replaces it. On macOS, `ovat
setup` explains why there is nothing to install and what to use instead.

Why the pin matters: on the same 15 questions through all four engines, OVMS
2026.4.1 answered 56 of 60 correctly and 2026.2.1 answered 42 of 60. The
newer server also gave the same answer on every repeat, and its peak memory
was 4.9 GB against 17.3 GB. Measured on Windows on a LunarLake AI PC; not
yet repeated on Linux.

> **Linux needs a few system packages first.** A minimal image ships with no
> Python, and OVMS needs `libxml2`:
> ```bash
> sudo apt update && sudo apt install -y python3 python3-venv python3-pip libxml2 curl   # Ubuntu 22.04 / 24.04
> sudo dnf install -y python3 python3-pip libxml2 curl                                   # RHEL 9 / Rocky / Alma
> ```
> Ubuntu 26.04 is not supported yet, because there is no OVMS build for it.
> `ovat setup` warns before downloading.
>
> **OVMS on Linux also needs Jinja2 in the system Python.** The Linux OVMS
> uses your system Python, and its archive does not include Jinja2. OVMS's own
> [bare-metal guide](https://github.com/openvinotoolkit/model_server/blob/v2026.4.1/docs/deploying_server_baremetal.md)
> says to run this (on RHEL 9 use `pip3.12`):
> ```bash
> pip3 install "Jinja2==3.1.6" "MarkupSafe==3.0.2"
> ```
> Without it, `ovat serve` says OVMS is ready, and then every chat request
> fails with a 400 "Chat template not loaded correctly". `ovat setup` prints
> this step, `ovat doctor` checks it, and `ovat serve` warns if `ovms.log`
> shows the problem. On Ubuntu 24.04 pip can refuse with
> "externally-managed-environment". Then install into a folder and point
> `PYTHONPATH` at it before `ovat serve`:
> ```bash
> python3 -m pip install --target "$HOME/.ovat/pylibs" "Jinja2==3.1.6" "MarkupSafe==3.0.2"
> export PYTHONPATH="$HOME/.ovat/pylibs"
> ```
> Windows needs nothing: the Windows OVMS zip carries its own Python with
> Jinja2 inside. Other Linux distros: not verified.

> **Using a GPU or NPU?** Update the driver first. An old driver usually shows
> up as the device simply missing from `ovat doctor`, not as an error.
> [GPU (Windows)](https://www.intel.com/content/www/us/en/download/785597/intel-arc-iris-xe-graphics-windows.html),
> [NPU (Windows)](https://www.intel.com/content/www/us/en/download/794734/intel-npu-driver-windows.html),
> [GPU (Linux)](https://docs.openvino.ai/2026/get-started/install-openvino/configurations/configurations-intel-gpu.html),
> [NPU (Linux)](https://docs.openvino.ai/2026/get-started/install-openvino/configurations/configurations-intel-npu.html).
> On Windows also install the
> [Visual C++ Redistributable](https://aka.ms/vs/17/release/VC_redist.x64.exe);
> OVMS will not start without it.

[Installing OVMS by hand](docs/ARCHITECTURE.md#installing-it-by-hand-air-gapped-machines-or-a-build-you-already-have)
is documented for machines with no internet access.

---

## Get a model

`ovat serve` downloads the model on its first run. To fetch it yourself (the
only option on macOS):

```bash
hf download OpenVINO/Qwen3.5-4B-int4-ov --local-dir models/OpenVINO/Qwen3.5-4B-int4-ov
```

These are already converted to OpenVINO format. Nothing else to do.

| Model | Download | RAM | Use it when |
| --- | --- | --- | --- |
| [`Qwen3.5-4B-int4-ov`](https://huggingface.co/OpenVINO/Qwen3.5-4B-int4-ov) | **3.5 GB** | 4.1 GB, peak 4.5 GB | **Default.** Text, vision and tools in one model |
| [`gemma-4-E4B-it-int4-ov`](https://huggingface.co/OpenVINO/gemma-4-E4B-it-int4-ov) | 7.1 GB | 7.4 GB | the quickest answers with tools in our runs |
| [`Qwen3-8B-int4-ov`](https://huggingface.co/OpenVINO/Qwen3-8B-int4-ov) | 4.9 GB | 5.3 GB, peak 5.9 GB | longer reasoning, slower; no vision |
| [`Qwen3.5-0.8B-int4-ov`](https://huggingface.co/OpenVINO/Qwen3.5-0.8B-int4-ov) | **0.9 GB** | 1.5 GB | chat on an 8 GB machine. **It does not call tools reliably** |
| [`whisper-base-int8-ov`](https://huggingface.co/OpenVINO/whisper-base-int8-ov) | 0.08 GB | small | the `transcribe` tool |

Measured on 30 December 2026 on an Intel AI PC (Core Ultra 7 258V, 32 GB,
Windows 11, OVMS 2026.4.1), with the model on the GPU and after five short
questions, read from the OVMS process (the model's memory lives there, not in
OVAT). A long conversation needs more. OVMS 2026.2.1 peaked at 6.5 GB with
Qwen3.5-4B in August. 8 GB machines should start with the 0.8B model, for chat.
[Where the memory actually goes](docs/ARCHITECTURE.md#telemetry).

How they did in the agent TUI on a 32 GB Core Ultra AI PC (Arc 140V, OVMS
2026.4.1, December 2026), 46 checks each over chat, tools, approvals,
subagents, A2A, saved conversations and all four engines:

| Model | Checks | A question that searches your files |
| --- | --- | --- |
| Gemma 4 E4B | 43, and all of them after fixes made since | about 7 s |
| Qwen3.5-4B | 45 (the miss was a wrong check) | about 10 s |
| Qwen3-8B | 46 | about 17 s |
| Qwen3.5-0.8B | chat and commands, not tools | |

Bigger is not better on this machine. Qwen3.6-35B-A3B loads but leaves under
3 GB of memory free, and a one word answer took about a minute.

RAG (answering from your own documents) also needs an **embedder**, a small
model that turns text into numbers. It is the one model you convert yourself:

```bash
pip install "ovat[convert]"
optimum-cli export openvino --model BAAI/bge-small-en-v1.5 \
    --task feature-extraction models/bge-small-en-v1.5
```

---

## Quickstart

```bash
ovat setup                                    # 1. install OVMS (once per machine)
ovat init workflow.yml                        # 2. write a starter config
ovat doctor workflow.yml                      # 3. check the machine and the config
ovat run workflow.yml --dry-run               # 4. build the agent, no server needed
ovat serve workflow.yml                       # 5. start OVMS
ovat run workflow.yml -i "summarise my notes" # 6. ask something
ovat serve workflow.yml --stop                # 7. shut it down
```

`ovat doctor` is the fastest way to find out what is wrong. It checks the
machine and the config together, and every yellow row says what to do. Here
it is on an Intel AI PC, all green:

<div align="center">
<img src="docs/assets/screens/doctor.png" width="720px" alt="ovat doctor on Windows with examples/rag/workflow.yml: twelve checks ok, including OpenVINO devices CPU, GPU and NPU, device routing, OVMS serving, the embeddings model and OVMS reachable">
</div>

**Step 5 takes a while the first time**, because it downloads the model.
`serve` shows the elapsed time and only gives up after five minutes with *no
progress at all*, so a slow connection is fine. If you skipped step 1,
`ovat serve` offers to install OVMS for you.

OVMS listens on this machine only (`127.0.0.1`). To reach it from another
machine, run `ovat serve workflow.yml --host 0.0.0.0`, and set
`model.ovms_api_key_env` so it asks for a key: without one, anyone on the
network can use the model.

On **macOS** there is no OVMS. Use the local path instead. `ovat chat` answers
from your indexed documents and needs no server:

```bash
git clone https://github.com/Lagmator22/ovat.git && cd ovat   # for the examples
hf download OpenVINO/Qwen3.5-0.8B-int4-ov --local-dir models/Qwen3.5-0.8B-int4-ov

pip install "ovat[convert]"                                   # for the embedder
optimum-cli export openvino --model BAAI/bge-small-en-v1.5 \
    --task feature-extraction models/bge-small-en-v1.5

ovat index ./examples/rag/docs examples/rag/workflow.yml
ovat chat examples/rag/workflow.yml -i "What is OVAT's memory budget?"
```

`ovat chat` finds a local model by itself (or take one with `--model-path`).
It has no answer length cap by default: the answer streams until the model
stops, and Ctrl-C stops it early. `--max-tokens N` sets a cap.

---

## Every command

| Command | What it does |
| --- | --- |
| `ovat setup` | Install OVMS for this machine. Once, no `PATH` edits |
| `ovat init [path]` | Write a starter `workflow.yml`, with the device detected on this machine |
| `ovat doctor [config]` | Check Python, dependencies, devices, OVMS and a config |
| `ovat serve <config>` | Start OVMS in the background, on this machine only. `--host 0.0.0.0` opens it to the network, `--stop` shuts it down |
| `ovat run <config> -i "..."` | Ask the agent a question. `--trace`, `--telemetry`, `--dry-run`, engine flags |
| `ovat chat <config> -i "..."` | Answer from your documents with a local model. No server, no tools |
| `ovat index <folder> <config>` | Read a folder of `.md` and `.txt` files into the search index |
| `ovat models [list\|pull]` | List or download OVMS models |
| `ovat bench <config> -i "..."` | One question through several engines, side by side. `--repeat N` |
| `ovat telemetry` | Live CPU, memory and Intel hardware numbers. `--once` for one snapshot |
| `ovat tui` | The agent TUI, same as `ovat agent` and as `ovat` with no arguments |
| `ovat agent [config]` | The agent TUI: a local coding and research agent with tools, approvals, subagents, saved sessions and voice. `--continue`, `--resume <id>`, `--trust` |
| `ovat a2a serve\|card\|call\|token` | Offer a workflow to other agents over A2A, or ask one |

`ovat <command> --help` lists every option.

---

## Examples

| Use case | Folder | Shows |
| --- | --- | --- |
| **RAG** | [`examples/rag/`](examples/rag/) | Answers from your own documents, and lists the files the search returned |
| **ReAct** | [`examples/react/`](examples/react/) | The same agent through LangChain, and all four engines compared |
| **Audio + vision** | [`examples/audio-multimodal/`](examples/audio-multimodal/) | Transcribe a `.wav`, describe an image |
| **OpenTelemetry** | [`examples/plano/`](examples/plano/) | Request traces through the plano AI gateway |
| **Agent, subagents, A2A** | [`examples/agent/`](examples/agent/) | `ovat agent` with a local, an A2A and a cloud subagent |
| **Coding agent** | [`examples/coding/`](examples/coding/) | `ovat agent` reading, editing and testing your own project |

Each folder has its own README with the exact commands.

> The examples are **not** in the pip package; clone the repo to run them.
> Everything else in this README works from `pip install ovat` alone.

---

## Search your documents (RAG)

RAG means "retrieval-augmented generation": find the right passages in your
documents first, then let the model answer from them. `ovat index` does the
first half once. Every question then searches that index.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/rag-dark.svg">
  <img src="docs/assets/diagrams/rag-light.svg" alt="RAG in two steps. Index once: files are cut into chunks, turned into 384 numbers each by bge-small, and stored in a sqlite-vec file. Every question: the question is turned into numbers, the closest chunks are found, and the model answers from them and names the source files.">
</picture>

OVAT prints the `sources:` line itself, from what the search returned, rather
than hoping the model remembers to cite. If you edit a document after
indexing, `ovat run` and `ovat chat` tell you which files changed, so you know
to run `ovat index` again.

---

## Engines, tools and MCP

Pick an engine for one run without editing the file:

```bash
ovat run workflow.yml -i "..." --react              # or --langchain
ovat run workflow.yml -i "..." --llamaindex
ovat run workflow.yml -i "..." --openai-sdk         # or --openai-agents
ovat bench workflow.yml -i "..." --out report.json  # all four, side by side
```

`native` is OVAT's own loop and needs nothing extra. The other three are
LangChain, LlamaIndex and the OpenAI Agents SDK, each pointed at your local
OVMS. All four record the token counts OVMS sends back, so `ovat bench` and
`ovat run --trace` show tokens for every engine.

Thirteen tools are built in. Name the ones you want under `tools:`.

| Tool | What it does | Default |
| --- | --- | --- |
| `search_docs` | Searches your indexed documents and returns the source paths | allow |
| `transcribe` | Turns speech in an audio file into text | allow |
| `describe_image` | Describes an image or answers a question about it | allow |
| `list_files` | Lists the project's files | allow |
| `read_file` | Reads a file in the project | allow |
| `grep` | Searches the project's files | allow |
| `todo` | Keeps the agent's task list | allow |
| `ask_user` | Asks you a question and waits | allow |
| `write_file` | Creates or replaces a file in the project | ask |
| `edit` | Replaces text in a file | ask |
| `shell` | Runs a command in the project folder | ask |
| `web_fetch` | Fetches a web page. Connects directly and ignores proxy settings | ask |
| `web_search` | Searches the web | ask |

`ask` means you are asked first (once, for the session, or always). With
nobody to ask (`ovat run`, `ovat bench`, an A2A server) an `ask` tool does
not run. The file tools stay inside the project folder; `shell` runs there
but is not fenced in, so read each command before you allow it. "Always
allow" is kept in `~/.ovat/permissions.json`, one entry per project, never in
the project itself. Remote A2A callers are never offered the coding tools,
the web tools or `ask_user`.

Set `agent.project_context: true` and the project's `AGENTS.md` or `OVAT.md`
is added to the prompt (capped in size).

Models misspell file names. If a tool is asked for a file that does not exist,
it looks nearby for a very similar name, uses that, and says so in its result,
so you can always see which file was really used.

Any [MCP](https://modelcontextprotocol.io) server (MCP is a standard way to
plug tools into an agent) works as a tool too. Three built-in tools,
`search_docs`, `transcribe` and `describe_image`, also run as MCP servers
(`python -m ovat.tools.search_docs`), so other agents can use them.

```yaml
tools:
  - name: filesystem
    type: mcp_stdio
    command: ["npx", "-y", "@modelcontextprotocol/server-filesystem", "/docs"]
    env:                         # optional: variables this server needs
      API_TOKEN: ${MY_TOKEN}     # ${VAR} is read from your shell
```

An MCP server starts with only a few of your environment variables (such as
`HOME` and `PATH`), so a stranger's server cannot read every secret in your
shell. `env:` passes on the ones it needs.

---

### What leaves the machine

OVAT itself sends nothing. These send what you give them, and only when your
workflow names them: `web_fetch`, `web_search`, `api` subagents, A2A peers and
MCP servers. Two libraries OVAT uses can also call out on their own:

- **OpenVINO** is set up to send a usage event to Google Analytics when it is
  imported, unless you opt out. Run `opt_in_out --opt_out` once (the command
  comes with OpenVINO).
- **FastMCP** checks PyPI for a newer FastMCP when an MCP server starts. OVAT
  turns this off for its own tool servers.

## Which device runs what

OVAT asks OpenVINO which devices this machine has, and suggests where each
model should run. `ovat init` writes the agent model's device into
`workflow.yml`, and anything you set there wins.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/devices-dark.svg">
  <img src="docs/assets/diagrams/devices-light.svg" alt="Device routing. On an AI PC the agent model and vision go to the GPU, embeddings to the NPU, and speech to text to the CPU. With only a CPU, everything runs on the CPU.">
</picture>

**The NPU can run the agent too, tool calls included**, but it needs a
model built for it: a channel-wise INT4 export (the `-int4-cw-ov` models), not
the usual `-int4-ov`. [`examples/document-qa-npu.yml`](examples/document-qa-npu.yml)
is a measured tool-calling run with `Qwen3-8B-int4-cw-ov` on a LunarLake NPU.
The details are in
[ARCHITECTURE.md, Devices](docs/ARCHITECTURE.md#devices-and-the-openvino-runtime).

---

## The terminal UI

`pip install "ovat[tui]"`, then run `ovat`, `ovat tui` or `ovat agent`: all
three open the same app, a chat-first TUI and a local coding and research
agent. The conversation is the whole screen: answers stream in, each tool
call is a card (file changes show as diffs), and the bar shows the model,
device and live CPU, GPU, NPU and RAM. The built-in tools that write, run a
command or leave the machine ask first: once, for the session, or always. MCP
servers you start over stdio, and MCP or A2A servers on localhost, are allowed
by default; give them `permission: ask` to be asked.

<a id="agent-demo"></a>

https://github.com/user-attachments/assets/1d49ea07-c241-4682-87e0-29ad0195cc07

<sub>The agent finds and fixes a bug, asking before each step. Then `/serve`, `/agents`, live power use and a trace (1:28).</sub>

<div align="center">
<img src="docs/assets/screens/agent-tui/hero-agent-start.png" width="860px" alt="The OVAT agent TUI right after start on an Intel AI PC: the banner says OVAT v1.6.0, Qwen3.5-4B-int4-ov on GPU, native engine, 1 tool and 3 subagents. A warning says the folder is not trusted yet and names /trust. The slash menu is open, and the bar shows live CPU, GPU, NPU and RAM.">
</div>

Workflows can name **subagents**: another OVAT workflow, an agent reached
over A2A, or a model behind any OpenAI-compatible API. A remote A2A agent
can ask for approval on the machine that serves it. Voice dictation is
local: the audio never leaves the machine. [`examples/agent/`](examples/agent/)
and [`examples/coding/`](examples/coding/) have the commands.

The TUI is three layers: the terminal client, OVAT's own app server, and
`AgentSession`, which runs the engine. Every tool call passes one wrapper, and
its events travel back up to the screen:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/agent-tui-dark.svg">
  <img src="docs/assets/diagrams/agent-tui-light.svg" alt="You type in the terminal client. It sends a JSON-RPC request to OVAT's app server, which starts a turn on AgentSession. AgentSession runs the chosen engine on a worker thread; the engine asks the model on OVMS, and every tool call goes through one wrapper that reports events. The events travel back up the same layers and the client draws them.">
</picture>

A subagent is one tool, `delegate(agent, task)`, with three kinds behind it:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/subagents-dark.svg">
  <img src="docs/assets/diagrams/subagents-light.svg" alt="The main agent gets one tool, delegate(agent, task). A subagent is another OVAT workflow in this process, a model behind an OpenAI-compatible API, or an agent reached over A2A. Answers come back framed as information. Progress is reported as events and shown in the /agents table.">
</picture>

Here `/serve` offers the open workflow to other agents over A2A, and the same
TUI then asks it a question through the `team_docs` subagent. The answer
comes back over A2A, and the bar says `a2a serving`:

<div align="center">
<img src="docs/assets/screens/agent-tui/hero-agent-serve-and-a2a-answer.png" width="860px" alt="The agent TUI after /serve: the A2A server listens on 127.0.0.1 port 9100 and prints its card address, the exposed tool search_docs, and that delegate is not exposed. A question to the team_docs subagent is answered over A2A, and the bar shows a2a serving.">
</div>

A request over A2A is checked at four doors before any model work starts:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/a2a-flow-dark.svg">
  <img src="docs/assets/diagrams/a2a-flow-light.svg" alt="A caller sends a message. The server checks the host, the body size and the bearer token, then admission limits, then gives each caller and conversation its own agent. A run takes the conversation lock and then the one-model gate, runs only the exposed tools, and the answer comes back as a task update.">
</picture>

`/agents` is the live table of every subagent call, with its kind, status,
time and tokens. Press `x` on a row to cancel that one child while the parent
carries on:

<div align="center">
<img src="docs/assets/screens/agent-tui/hero-agent-agents-table.png" width="860px" alt="The /agents screen: the A2A server is serving, four configured subagents (researcher as a workflow, team_docs over A2A, cloud and local_api as API subagents), and a table with the team_docs call finished ok in 12.51 seconds with 1663 tokens.">
</div>

Anything that leaves the agent asks first. Every tool call goes through the
same permission check, and a subagent that is a model behind an API shows
where the task would be sent:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/approval-flow-dark.svg">
  <img src="docs/assets/diagrams/approval-flow-light.svg" alt="The model asks for a tool. One wrapper, events.observed, checks the permission of that tool or subagent. Allow runs it. Ask opens an approval panel with once, session, always and deny when someone is there to answer, and counts as no when nobody is. Deny sends the model a plain sentence.">
</picture>

You choose once, for the session, for this project, or deny:

<div align="center">
<img src="docs/assets/screens/agent-tui/agent-approval-local-api.png" width="800px" alt="The approval panel for the local_api subagent: it warns that the task is sent to http://localhost:8000/v3 and offers Allow once, Allow for the remainder of the session, Always allow this tool in this project, and Deny.">
</div>

- `ovat` loads the folder's `workflow.yml` only once you trust the folder,
  because loading a workflow starts the tools it lists, and a cloned
  repository should not get to do that. `ovat init` trusts the folder it
  writes into. Elsewhere, run `/trust` in the TUI or `ovat agent --trust`, or
  name the file: `ovat agent workflow.yml`. Trust is kept in
  `~/.ovat/trusted.json`, never in the project.
- Sessions are saved. `ovat agent --continue` or `--resume <id>` (or
  `/resume`) brings one back, `Esc Esc` rewinds, `/branch` forks, `/compact`
  summarizes.
- `Shift+Tab` approves every tool for the session, `!cmd` runs a shell
  command, `/` lists the commands.
- `/model`, `/thinking` and `/config` change the workflow and save it to
  `workflow.yml` with your comments kept; `/theme` and `/mcp` switch the
  look and the MCP servers.
- `/todo` shows the task list. `/agents` is a live table of subagents and
  peers: press `x` to cancel one child while the parent carries on.
- `/voice` turns dictation on, `Ctrl+R` records and a level bar shows what
  the microphone hears. It keeps listening until you press `Ctrl+R` again or
  10 seconds pass without speech; `Esc` cancels. The model comes from the
  workflow's `transcribe` tool or `OVAT_WHISPER_MODEL`; with neither, OVAT takes
  the best Whisper it finds in `models` or `~/models` (large-v3-turbo on a GPU,
  a small one on a CPU). It uses the microphone of the machine OVAT runs on.
- Drag a picture, a PDF or a text file onto the prompt, or type `@` and its
  name. A model with vision (Gemma 4, Qwen3.5) sees the picture itself; the text
  of a PDF is read page by page, and the pages of a scan are shown as pictures.

<a id="voice-demo"></a>

https://github.com/user-attachments/assets/95708621-3b32-40ab-8f7d-e509c97c7c7b

<sub>Voice dictation: `Ctrl+R` records, local Whisper turns it into text, `Enter` sends it (49 seconds).</sub>

You can see what the agent did. `/trace` lists the turns of the last answer,
which tool ran in each, how long it took and how many tokens went in and out
(here the model called `search_docs` twice, then handed the question to a
subagent for 53 seconds). `/status` and `/tools` show the totals and the
permission of every tool:

<div align="center">
<img src="docs/assets/screens/agent-tui/agent-trace-and-model-picker.png" width="800px" alt="The /tools table with search_docs and delegate, the /status token totals, and the /trace of the last answer: three turns with the tool calls search_docs and delegate and their times and token counts. The /model picker is open at the bottom.">
</div>

`/config` shows every setting and where it comes from, and saves a change
into `workflow.yml` with your comments kept:

<div align="center">
<img src="docs/assets/screens/agent-tui/hero-agent-config-settings.png" width="860px" alt="The /config settings screen: active model, device, engine, enable_thinking and theme, then temperature, max_tokens, request_timeout, max_iterations, the system prompt and the permission of each tool and subagent.">
</div>

The CLI never needs it. `textual` and `pyfiglet` come only with the `[tui]`
extra, and a test makes sure a plain install imports neither of them, nor
LangChain, LlamaIndex, the Agents SDK or the A2A SDK.

---

## Telemetry

```bash
ovat run workflow.yml -i "..." --trace trace.json      # one run's trace
ovat run workflow.yml -i "..." --telemetry live.jsonl  # numbers sampled during the run
ovat telemetry                                         # live table for the machine
ovat telemetry --once                                  # one snapshot
```

Two rules the numbers follow. **Unknown stays unknown**: a missing token count
is `null`, never `0`. **A missing source says why**: on a Mac you see "Intel
Unified Telemetry does not run on macOS", not a row of zeros. Note that
`--trace` measures the *OVAT* process. With OVMS serving, the model lives in
the OVMS process, so measure that one instead.
[How telemetry works](docs/ARCHITECTURE.md#telemetry).

In the agent TUI, `/telemetry` opens these live numbers. Here a local
model is answering: Intel package power reads 23.5 W, the GPU clock reads
1,950 MHz, the KV cache reads 66.7% of its current allocation, and the NPU is
idle because the model runs on the GPU:

<div align="center">
<img src="docs/assets/screens/agent-tui/hero-agent-telemetry-load.png" width="860px" alt="The /telemetry screen inside the agent TUI while a model answers: cards for NPU 0 percent, KV cache 66.7 percent, power 23.5 W, system CPU 25.9 percent and RAM 39.7 percent, and a table of live numbers with the Intel package and GPU power rows and the per-core CPU load.">
</div>

---

## Platform support

| | macOS | Windows 11 | Linux |
| --- | --- | --- | --- |
| `init` `doctor` `index` `telemetry` | ✅ | ✅ | ✅ |
| `chat` (local model, no server) and the TUI | ✅ | ✅ | ✅ |
| `setup` `serve` `models` `run` `bench` | ❌ no OVMS for macOS | ✅ | ✅ |
| GPU | ❌ CPU only | ✅ verified | ✅ verified in WSL2 |
| NPU | ❌ | ✅ verified | ⚠️ not verified |

✅ means it was run on that platform. On Linux the GPU was run in Ubuntu 24.04
under WSL2 (a Core Ultra 7 258V, December 2026): a question with a tool call
took 6 seconds, against 24 on its CPU. It needs Intel's current
[compute runtime](https://github.com/intel/compute-runtime/releases); the one
Ubuntu 24.04 ships is older than that GPU. A plain Linux install was not
tried. The Linux NPU is **not verified**: WSL2 does not offer it.

OVMS has builds for Ubuntu 22.04, 24.04 and RHEL. On a newer Ubuntu it does
not start, and `ovat doctor` says so.

OVMS also has no build for Apple Silicon. Its x86 Docker image runs under
Rosetta, which is fine for small test models and slow for real ones.

---

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| The agent answers fluently but **never calls a tool** | Wrong `tool_parser`. Leave it out and OVAT picks it from the model name (`qwen3coder` for Qwen3.5, `hermes3` for Qwen3) |
| `serve` says ready, but every chat request fails with a 400 "Chat template not loaded correctly" (Linux) | The system Python has no Jinja2. See [Install](#install), or run `ovat doctor` |
| `OVMS exited without becoming ready`, empty log | The `python_off` build of OVMS, or a missing Visual C++ Redistributable |
| `ovat doctor` finds no OVMS | Run `ovat setup`, or set `OVAT_OVMS` to the folder you unpacked |
| `doctor` says your OVMS is older than 2026.4.1 | `ovat setup --force` |
| No GPU or NPU listed in `doctor` | The driver is out of date. See [Install](#install) |
| `search_docs` returns `[stub]` | No `rag:` section, or no `--config` on the MCP command |
| A warning that indexed documents changed | Run `ovat index` on that folder again |
| `serve` looks stuck | The first run downloads the model. Watch `ovms.log` |
| Voice says there is no model | Set the `transcribe` tool's model, or `OVAT_WHISPER_MODEL` |
| Voice fails on Linux | Install the system library `libportaudio2` |

`ovat doctor <config>` diagnoses most other problems.

---

## Documentation

| | |
| --- | --- |
| [Docs site](https://lagmator22.github.io/ovat-navigate/) | A guided tour of the project and the codebase |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | How OVAT is built: the parts, four engines, both ways to run a model, and the design principles |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Why: each design decision, the alternatives, and the measurement behind it |
| [`docs/workflow_yaml_reference.md`](docs/workflow_yaml_reference.md) | Every `workflow.yml` field. Generated from the code |
| [`docs/AGENT_TUI.md`](docs/AGENT_TUI.md) | The agent TUI, screen by screen, with screenshots from an AI PC |
| [`docs/BLOG.md`](docs/BLOG.md) | A walkthrough: what OVAT is and how to use it |
| [`examples/`](examples/) | Six runnable use cases |
| [`AGENTS.md`](AGENTS.md) | Contributor notes: hard rules and known traps |

---

## Development

```bash
git clone https://github.com/Lagmator22/ovat.git && cd ovat
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate.bat
pip install -e ".[dev]"
pytest -q                    # about 1900 tests, no server needed
pytest -m live               # against a running OVMS (AI PC only)
```

Tests marked `live` need OVMS and tests marked `rag` need bge-small on disk.
Both skip themselves when those are missing, so a fresh clone passes.

Licensed under [Apache 2.0](LICENSE).
