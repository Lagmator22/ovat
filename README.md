 <div align="center">

<img src="docs/assets/ovat-logo.png" width="440px" alt="OpenVINO Agentic Toolkit for AIPC">

<h3 align="center">
Build a tool-calling AI agent on an Intel AI PC from one YAML file and one command.
</h3>

<p align="center">
<a href="https://lagmator22.github.io/ovat-navigate/"><b>Docs site</b></a> •
<a href="#quickstart"><b>Quickstart</b></a> •
<a href="examples/"><b>Examples</b></a> •
<a href="docs/workflow_yaml_reference.md"><b>Reference</b></a> •
<a href="docs/ARCHITECTURE.md"><b>Architecture</b></a> •
<a href="docs/BLOG.md"><b>Walkthrough</b></a> •
<a href="#platform-support"><b>Platforms</b></a>
</p>

[![PyPI](https://img.shields.io/pypi/v/ovat)](https://pypi.org/project/ovat/)
[![Python](https://img.shields.io/pypi/pyversions/ovat)](https://pypi.org/project/ovat/)
[![License](https://img.shields.io/pypi/l/ovat)](LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/Lagmator22/ovat?style=flat)](https://github.com/Lagmator22/ovat/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/Lagmator22/ovat?style=flat)](https://github.com/Lagmator22/ovat/forks)
[![GitHub Issues](https://img.shields.io/github/issues/Lagmator22/ovat)](https://github.com/Lagmator22/ovat/issues)

[![GitHub Repository](https://img.shields.io/badge/GitHub-Open%20Source-181717?logo=github)](https://github.com/Lagmator22/ovat)
[![OpenVINO](https://img.shields.io/badge/Powered%20by-OpenVINO-0071C5)](https://docs.openvino.ai/)
[![Python](https://img.shields.io/badge/Made%20with-Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)

[Project Demo](https://github.com/user-attachments/assets/92b40250-20cc-446a-b8ae-7de8c646dd01)

<sub>The agent TUI on an Intel AI PC: subagents, approvals and an A2A server (1 minute).</sub>

</div>

---

## Overview

OVAT (OpenVINO Agentic Toolkit for AIPC) is a configuration-driven framework for building and running tool-calling AI agents locally on supported hardware.

It combines local model inference, multiple agent execution engines, built-in tools, document retrieval, MCP integrations, multi-agent workflows, human approvals and hardware telemetry into one unified development environment.

Instead of repeatedly implementing the same agent infrastructure, developers can define their workflow in YAML and let OVAT handle the execution.

### Key Highlights

- YAML-based AI agent configuration.
- Local model execution through OpenVINO Model Server.
- CPU, GPU and NPU device support where verified.
- Four supported agent execution engines.
- Built-in tools for files, audio, vision and web workflows.
- Retrieval-Augmented Generation (RAG).
- Model Context Protocol (MCP) integration.
- Agent-to-Agent (A2A) communication.
- Multi-agent delegation and subagents.
- Human-in-the-loop tool approvals.
- Interactive terminal user interface.
- Execution traces and hardware telemetry.
- Developer-friendly CLI and testing infrastructure.

### Quick Installation

```bash
pip install ovat
ovat setup                                    # install the model server, once
ovat init workflow.yml                       # write a starter config
ovat serve workflow.yml                      # start the model server
ovat run workflow.yml --input "what do my notes say about Q3?"
```

The starter config has no document index yet, so until you add a `rag:` section `search_docs` answers with a placeholder. `ovat doctor workflow.yml` says so. [Search your documents](#search-your-documents-rag) shows how to index your notes.

An **agent** is a language model that can call your functions ("tools"): search your files, transcribe a recording, describe an image. OVAT builds that agent from a config file and runs it on your own machine, through [OpenVINO Model Server](https://docs.openvino.ai/2026/model-server/ovms_what_is_openvino_model_server.html) (OVMS). The model runs on your machine and needs no API key. OVAT sends nothing on its own; see [What leaves the machine](#what-leaves-the-machine) for the tools that do, when you add them.

> **New here?** The [OVAT docs site](https://lagmator22.github.io/ovat-navigate/) walks through the project and the codebase step by step.

> **GSoC 2026, OpenVINO project #18.** The full agent runs on Windows and Linux with an Intel CPU, GPU or NPU. macOS works for development and for local chat. See [Platform support](#platform-support).

---

## Why OVAT?

A tool-calling agent against OVMS is about 50 lines of code that every project writes again: build the client, write each tool's JSON schema by hand, call the model, check whether it asked for a tool, run the tool, add the result, loop, cap the number of rounds, keep the history.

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

Moving from a 16 GB GPU machine to an 8 GB CPU laptop is a three-line edit: compare [`examples/workflow.yml`](examples/workflow.yml) with [`examples/minimal.yml`](examples/minimal.yml).

Every field, with its type, default and limits, is in [`docs/workflow_yaml_reference.md`](docs/workflow_yaml_reference.md). That file is generated from the code, so it cannot go out of date. A misspelt key is an error, not something silently ignored.

### What Makes OVAT Different?

| Area | OVAT approach |
| --- | --- |
| Configuration | Declarative YAML workflows |
| Model execution | Local OpenVINO inference |
| Agent execution | Four interchangeable engines |
| Tools | Built-in tools and MCP integrations |
| Knowledge | Local document indexing and retrieval |
| Multi-agent | Workflow, API and A2A subagents |
| Permissions | Configurable approval system |
| Monitoring | Execution traces and telemetry |
| Interface | CLI and interactive TUI |
| Extensibility | Modular workflows and integrations |

---

## How it works

You write `workflow.yml`. OVAT checks it, wires up the model, the tools and document search, and hands them to an **engine**: the loop that talks to the model. The model runs on an OVMS server (Windows, Linux) or, for local chat, inside the OVAT process itself.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/core-flow-dark.svg">
  <img src="docs/assets/diagrams/core-flow-light.svg" alt="One request flowing through OVAT: workflow.yml is checked against a strict schema, the agent factory wires the model, tools and search, one of four engines runs the loop, and the model runs on an OVMS server or locally through openvino_genai, on an Intel CPU, GPU or NPU. The answer comes back with its sources.">
</picture>

The engine runs a simple loop. It sends your question to the model. If the reply asks for a tool, OVAT runs the tool and sends the result back. When a reply asks for nothing, that reply is the answer.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/agent-loop-dark.svg">
  <img src="docs/assets/diagrams/agent-loop-light.svg" alt="The agent loop: the question goes to the model; a reply that asks for a tool makes the tool run as Python on your machine; the result goes back to the model; a reply with no tool call is the answer, shown with its sources. The loop stops after max_iterations rounds.">
</picture>

### The Execution Lifecycle

A typical OVAT workflow follows these stages:

1. **Configuration:** Load and validate the YAML workflow.
2. **Initialization:** Resolve the model, tools, integrations and agent engine.
3. **Inference:** Send the user's request to the configured model.
4. **Tool execution:** Execute requested tools according to their permissions.
5. **Context update:** Return tool results to the model.
6. **Completion:** Produce the final response.
7. **Observability:** Inspect traces, token usage and available telemetry.

---

## One config, four agent frameworks

`agent.type` picks the engine. Nothing else in the file changes: not the tools, not the prompt, not a line of Python.

[Four-engine demonstration](https://github.com/user-attachments/assets/489c42e5-e73b-4807-abbf-a38acfe2df8a)

<sub>One question answered through all four engines, then a run trace and `ovat bench` (3 minutes).</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/engines-dark.svg">
  <img src="docs/assets/diagrams/engines-light.svg" alt="agent.type in workflow.yml selects one of four engines: native (built in), react (LangChain), llamaindex or openai-agents. All four talk to the same OVMS server with the same model, tools and endpoint.">
</picture>

`ovat bench` sends the same question through every engine against the same server and prints the results side by side:

<div align="center">
<img src="docs/assets/screens/bench-tokens-all-four.png" width="800px" alt="ovat bench on examples/rag/workflow.yml on the Intel AI PC: native, react, llamaindex and openai-agents all answer ok, and every engine reports its tokens in and out and its tool calls.">
</div>

Recorded on an Intel AI PC (LunarLake, Arc 140V GPU) serving Qwen3.5-4B-int4-ov. The token dashes in that screenshot are from before the framework engines read OVMS's `usage` field; all four engines fill those columns now. A number OVAT does not know still stays a dash instead of turning into a misleading `0`.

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

### Optional Dependencies

Extras, so you install only what you need:

| Extra | Gives you |
| --- | --- |
| *(none)* | the native engine, all built-in tools, MCP, RAG, telemetry |
| `langchain`, `llamaindex`, `openai-agents` | the matching `agent.type` |
| `tui` | the agent TUI (`ovat`, `ovat tui` or `ovat agent`) and local voice dictation. On Linux, voice needs the system library `libportaudio2` |
| `a2a` | the Agent2Agent server and client (`ovat a2a ...`, `type: a2a`) |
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

It picks the right OVMS download for your OS (and, on Linux, your distro), checks its SHA-256, and unpacks it into `~/.ovat/ovms`. **Nothing is added to `PATH` and no environment variable is needed.** OVAT is tested against **OVMS 2026.4.1**. If you already have an older OVMS, `ovat setup` and `ovat doctor` say so, and `ovat setup --force` replaces it. On macOS, `ovat setup` explains why there is nothing to install and what to use instead.

Why the pin matters: on the same 15 questions through all four engines, OVMS 2026.4.1 answered 56 of 60 correctly and 2026.2.1 answered 42 of 60. The newer server also gave the same answer on every repeat, and its peak memory was 4.9 GB against 17.3 GB. Measured on Windows on a LunarLake AI PC; not yet repeated on Linux.

> **Linux needs a few system packages first.** A minimal image ships with no Python, and OVMS needs `libxml2`:

> ```bash
> sudo apt update && sudo apt install -y python3 python3-venv python3-pip libxml2 curl
> # Ubuntu 22.04 / 24.04
>
> sudo dnf install -y python3 python3-pip libxml2 curl
> # RHEL 9 / Rocky / Alma
> ```

> Ubuntu 26.04 is not supported yet, because there is no OVMS build for it. `ovat setup` warns before downloading.

> **OVMS on Linux also needs Jinja2 in the system Python.** The Linux OVMS uses your system Python, and its archive does not include Jinja2. OVMS's own [bare-metal guide](https://github.com/openvinotoolkit/model_server/blob/v2026.4.1/docs/deploying_server_baremetal.md) says to run this (on RHEL 9 use `pip3.12`):

> ```bash
> pip3 install "Jinja2==3.1.6" "MarkupSafe==3.0.2"
> ```

> Without it, `ovat serve` says OVMS is ready, and then every chat request fails with a 400 "Chat template not loaded correctly". `ovat setup` prints this step, `ovat doctor` checks it, and `ovat serve` warns if `ovms.log` shows the problem. On Ubuntu 24.04 pip can refuse with "externally-managed-environment". Then install into a folder and point `PYTHONPATH` at it before `ovat serve`:

> ```bash
> python3 -m pip install --target "$HOME/.ovat/pylibs" "Jinja2==3.1.6" "MarkupSafe==3.0.2"
> export PYTHONPATH="$HOME/.ovat/pylibs"
> ```

> Windows needs nothing: the Windows OVMS zip carries its own Python with Jinja2 inside. Other Linux distros: not verified.

> **Using a GPU or NPU?** Update the driver first. An old driver usually shows up as the device simply missing from `ovat doctor`, not as an error.

> - [GPU (Windows)](https://www.intel.com/content/www/us/en/download/785597/intel-arc-iris-xe-graphics-windows.html)
> - [NPU (Windows)](https://www.intel.com/content/www/us/en/download/794734/intel-npu-driver-windows.html)
> - [GPU (Linux)](https://docs.openvino.ai/2026/get-started/install-openvino/configurations/configurations-intel-gpu.html)
> - [NPU (Linux)](https://docs.openvino.ai/2026/get-started/install-openvino/configurations/configurations-intel-npu.html)

> On Windows also install the [Visual C++ Redistributable](https://aka.ms/vs/17/release/VC_redist.x64.exe); OVMS will not start without it.

[Installing OVMS by hand](docs/ARCHITECTURE.md#installing-it-by-hand-air-gapped-machines-or-a-build-you-already-have) is documented for machines with no internet access.

---

## Get a model

`ovat serve` downloads the model on its first run. To fetch it yourself (the only option on macOS):

```bash
hf download OpenVINO/Qwen3.5-4B-int4-ov --local-dir models/OpenVINO/Qwen3.5-4B-int4-ov
```

These are already converted to OpenVINO format. Nothing else to do.

| Model | Download | RAM | Use it when |
| --- | --- | --- | --- |
| [`Qwen3.5-4B-int4-ov`](https://huggingface.co/OpenVINO/Qwen3.5-4B-int4-ov) | **3.5 GB** | 4.3 GB steady, **6.5 GB peak** | **Default.** Text, vision and tools in one model |
| [`Qwen3.5-0.8B-int4-ov`](https://huggingface.co/OpenVINO/Qwen3.5-0.8B-int4-ov) | **0.9 GB** | about 2 GB | an 8 GB machine, or a fast first try |
| [`Qwen3-8B-int4-ov`](https://huggingface.co/OpenVINO/Qwen3-8B-int4-ov) | 4.9 GB | about 6 to 7 GB | the strongest text answers; no vision |
| [`whisper-base-int8-ov`](https://huggingface.co/OpenVINO/whisper-base-int8-ov) | 0.08 GB | small | the `transcribe` tool |

Only the Qwen3.5-4B row is **measured**, on an Intel AI PC, read from the OVMS process (the model's memory lives there, not in OVAT). Rows that say "about" are estimates from the model's size. Measure your own with `ovat run --telemetry`. Loading needs 2.2 GB more than running does, and that peak decides whether a model fits, so 8 GB machines should start with the 0.8B model. [Where the memory actually goes](docs/ARCHITECTURE.md#telemetry).

RAG (answering from your own documents) also needs an **embedder**, a small model that turns text into numbers. It is the one model you convert yourself:

```bash
pip install "ovat[convert]"
optimum-cli export openvino --model BAAI/bge-small-en-v1.5 \
    --task feature-extraction models/bge-small-en-v1.5
```

### Model Selection Guide

| Requirement | Suggested model |
| --- | --- |
| General-purpose local agent | Qwen3.5-4B-int4-ov |
| Lower memory consumption | Qwen3.5-0.8B-int4-ov |
| Stronger text-focused responses | Qwen3-8B-int4-ov |
| Audio transcription | whisper-base-int8-ov |
| Document embeddings | BAAI/bge-small-en-v1.5 |

Actual performance depends on available memory, hardware, model configuration and workload.

---

## Quickstart

```bash
ovat setup                                    # 1. install OVMS (once per machine)
ovat init workflow.yml                       # 2. write a starter config
ovat doctor workflow.yml                     # 3. check the machine and the config
ovat run workflow.yml --dry-run              # 4. build the agent, no server needed
ovat serve workflow.yml                      # 5. start OVMS
ovat run workflow.yml -i "summarise my notes" # 6. ask something
ovat serve workflow.yml --stop               # 7. shut it down
```

`ovat doctor` is the fastest way to find out what is wrong. It checks the machine and the config together, and every yellow row says what to do. Here it is on an Intel AI PC, all green:

<div align="center">
<img src="docs/assets/screens/doctor.png" width="720px" alt="ovat doctor on Windows with examples/rag/workflow.yml: twelve checks ok, including OpenVINO devices CPU, GPU and NPU, device routing, OVMS serving, the embeddings model and OVMS reachable">
</div>

**Step 5 takes a while the first time**, because it downloads the model. `serve` shows the elapsed time and only gives up after five minutes with *no progress at all*, so a slow connection is fine. If you skipped step 1, `ovat serve` offers to install OVMS for you.

OVMS listens on this machine only (`127.0.0.1`). To reach it from another machine, run `ovat serve workflow.yml --host 0.0.0.0`, and set `model.ovms_api_key_env` so it asks for a key: without one, anyone on the network can use the model.

On **macOS** there is no OVMS. Use the local path instead. `ovat chat` answers from your indexed documents and needs no server:

```bash
git clone https://github.com/Lagmator22/ovat.git && cd ovat
hf download OpenVINO/Qwen3.5-0.8B-int4-ov --local-dir models/Qwen3.5-0.8B-int4-ov

pip install "ovat[convert]"
optimum-cli export openvino --model BAAI/bge-small-en-v1.5 \
    --task feature-extraction models/bge-small-en-v1.5

ovat index ./examples/rag/docs examples/rag/workflow.yml
ovat chat examples/rag/workflow.yml -i "What is OVAT's memory budget?"
```

`ovat chat` finds a local model by itself (or take one with `--model-path`). It has no answer length cap by default: the answer streams until the model stops, and Ctrl-C stops it early. `--max-tokens N` sets a cap.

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

> The examples are **not** in the pip package; clone the repo to run them. Everything else in this README works from `pip install ovat` alone.

### Additional Application Ideas

OVAT's existing capabilities can be used as building blocks for:

- Personal knowledge assistants.
- Local documentation and research assistants.
- Coding and development agents.
- Audio transcription workflows.
- Image understanding workflows.
- Multi-agent research systems.
- Internal enterprise knowledge retrieval.
- Custom MCP-connected AI workflows.

These are potential applications built using the toolkit, not claims that each is a prebuilt product.

---

## Search your documents (RAG)

RAG means "retrieval-augmented generation": find the right passages in your documents first, then let the model answer from them. `ovat index` does the first half once. Every question then searches that index.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/rag-dark.svg">
  <img src="docs/assets/diagrams/rag-light.svg" alt="RAG in two steps. Index once: files are cut into chunks, turned into 384 numbers each by bge-small, and stored in a sqlite-vec file. Every question: the question is turned into numbers, the closest chunks are found, and the model answers from them and names the source files.">
</picture>

OVAT prints the `sources:` line itself, from what the search returned, rather than hoping the model remembers to cite. If you edit a document after indexing, `ovat run` and `ovat chat` tell you which files changed, so you know to run `ovat index` again.

### RAG Workflow

```text
Documents
    |
    v
Document loading
    |
    v
Text chunking
    |
    v
Embedding generation
    |
    v
Local vector index
    |
    v
Question embedding
    |
    v
Relevant chunk retrieval
    |
    v
Model-generated answer
    |
    v
Source references
```

### RAG Best Practices

- Organize source documents into meaningful folders.
- Use clear and descriptive file names.
- Re-index documents after modifying them.
- Verify the returned source paths.
- Choose an embedding model suitable for your document language.
- Keep the index and source documents synchronized.

---

## Engines, tools and MCP

Pick an engine for one run without editing the file:

```bash
ovat run workflow.yml -i "..." --react              # or --langchain
ovat run workflow.yml -i "..." --llamaindex
ovat run workflow.yml -i "..." --openai-sdk         # or --openai-agents
ovat bench workflow.yml -i "..." --out report.json  # all four, side by side
```

`native` is OVAT's own loop and needs nothing extra. The other three are LangChain, LlamaIndex and the OpenAI Agents SDK, each pointed at your local OVMS. All four record the token counts OVMS sends back, so `ovat bench` and `ovat run --trace` show tokens for every engine.

### Built-in Tools

Twelve tools are built in. Name the ones you want under `tools:`.

| Tool | What it does | Default |
| --- | --- | --- |
| `search_docs` | Searches your indexed documents and returns the source paths | allow |
| `transcribe` | Turns speech in an audio file into text | allow |
| `describe_image` | Describes an image or answers a question about it | allow |
| `read_file` | Reads a file in the project | allow |
| `grep` | Searches the project's files | allow |
| `todo` | Keeps the agent's task list | allow |
| `ask_user` | Asks you a question and waits | allow |
| `write_file` | Creates or replaces a file in the project | ask |
| `edit` | Replaces text in a file | ask |
| `shell` | Runs a command in the project folder | ask |
| `web_fetch` | Fetches a web page. Connects directly and ignores proxy settings | ask |
| `web_search` | Searches the web | ask |

`ask` means you are asked first (once, for the session, or always). With nobody to ask (`ovat run`, `ovat bench`, an A2A server) an `ask` tool does not run. The file tools stay inside the project folder; `shell` runs there but is not fenced in, so read each command before you allow it. "Always allow" is kept in `~/.ovat/permissions.json`, one entry per project, never in the project itself. Remote A2A callers are never offered the coding tools, the web tools or `ask_user`.

Set `agent.project_context: true` and the project's `AGENTS.md` or `OVAT.md` is added to the prompt (capped in size).

Models misspell file names. If a tool is asked for a file that does not exist, it looks nearby for a very similar name, uses that, and says so in its result, so you can always see which file was really used.

### Model Context Protocol (MCP)

Any [MCP](https://modelcontextprotocol.io) server (MCP is a standard way to plug tools into an agent) works as a tool too. Three built-in tools, `search_docs`, `transcribe` and `describe_image`, also run as MCP servers (`python -m ovat.tools.search_docs`), so other agents can use them.

```yaml
tools:
  - name: filesystem
    type: mcp_stdio
    command: ["npx", "-y", "@modelcontextprotocol/server-filesystem", "/docs"]
    env:
      API_TOKEN: ${MY_TOKEN}
```

An MCP server starts with only a few of your environment variables (such as `HOME` and `PATH`), so a stranger's server cannot read every secret in your shell. `env:` passes on the ones it needs.

---

### What leaves the machine

OVAT itself sends nothing. These send what you give them, and only when your workflow names them: `web_fetch`, `web_search`, `api` subagents, A2A peers and MCP servers. Two libraries OVAT uses can also call out on their own:

- **OpenVINO** is set up to send a usage event to Google Analytics when it is imported, unless you opt out. Run `opt_in_out --opt_out` once (the command comes with OpenVINO).
- **FastMCP** checks PyPI for a newer FastMCP when an MCP server starts. OVAT turns this off for its own tool servers.

---

## Which device runs what

OVAT asks OpenVINO which devices this machine has, and suggests where each model should run. `ovat init` writes the agent model's device into `workflow.yml`, and anything you set there wins.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/devices-dark.svg">
  <img src="docs/assets/diagrams/devices-light.svg" alt="Device routing. On an AI PC the agent model and vision go to the GPU, embeddings to the NPU, and speech to text to the CPU. With only a CPU, everything runs on the CPU.">
</picture>

**The NPU can run the agent too, tool calls included**, but it needs a model built for it: a channel-wise INT4 export (the `-int4-cw-ov` models), not the usual `-int4-ov`. [`examples/document-qa-npu.yml`](examples/document-qa-npu.yml) is a measured tool-calling run with `Qwen3-8B-int4-cw-ov` on a LunarLake NPU. The details are in [ARCHITECTURE.md, Devices](docs/ARCHITECTURE.md#devices-and-the-openvino-runtime).

---

## The terminal UI

`pip install "ovat[tui]"`, then run `ovat`, `ovat tui` or `ovat agent`: all three open the same app, a chat-first TUI and a local coding and research agent. The conversation is the whole screen: answers stream in, each tool call is a card (file changes show as diffs), and the bar shows the model, device and live CPU, GPU, NPU and RAM. The built-in tools that write, run a command or leave the machine ask first: once, for the session, or always. MCP servers you start over stdio, and MCP or A2A servers on localhost, are allowed by default; give them `permission: ask` to be asked.

<div align="center">
<img src="docs/assets/screens/agent-tui/hero-agent-start.png" width="860px" alt="The OVAT agent TUI right after start on an Intel AI PC: the banner says OVAT v1.2.0, Qwen3.5-4B-int4-ov on GPU, native engine, 1 tool and 4 subagents. The slash menu is open, and the bar shows live CPU, GPU, NPU and RAM.">
</div>

Workflows can name **subagents**: another OVAT workflow, an agent reached over A2A, or a model behind any OpenAI-compatible API. A remote A2A agent can ask for approval on the machine that serves it. Voice dictation is local: the audio never leaves the machine. [`examples/agent/`](examples/agent/) and [`examples/coding/`](examples/coding/) have the commands.

The TUI is three layers: the terminal client, OVAT's own app server, and `AgentSession`, which runs the engine. Every tool call passes one wrapper, and its events travel back up to the screen:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/agent-tui-dark.svg">
  <img src="docs/assets/diagrams/agent-tui-light.svg" alt="You type in the terminal client. It sends a JSON-RPC request to OVAT's app server, which starts a turn on AgentSession. AgentSession runs the chosen engine on a worker thread; the engine asks the model on OVMS, and every tool call goes through one wrapper that reports events. The events travel back up the same layers and the client draws them.">
</picture>

A subagent is one tool, `delegate(agent, task)`, with three kinds behind it:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/subagents-dark.svg">
  <img src="docs/assets/diagrams/subagents-light.svg" alt="The main agent gets one tool, delegate(agent, task). A subagent is another OVAT workflow in this process, a model behind an OpenAI-compatible API, or an agent reached over A2A. Answers come back framed as information. Progress is reported as events and shown in the /agents table.">
</picture>

Here `/serve` offers the open workflow to other agents over A2A, and the same TUI then asks it a question through the `team_docs` subagent. The answer comes back over A2A, and the bar says `a2a serving`:

<div align="center">
<img src="docs/assets/screens/agent-tui/hero-agent-serve-and-a2a-answer.png" width="860px" alt="The agent TUI after /serve: the A2A server listens on 127.0.0.1 port 9100 and prints its card address, the exposed tool search_docs, and that delegate is not exposed. A question to the team_docs subagent returns a cited answer over A2A, and the bar shows a2a serving.">
</div>

A request over A2A is checked at four doors before any model work starts:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/a2a-flow-dark.svg">
  <img src="docs/assets/diagrams/a2a-flow-light.svg" alt="A caller sends a message. The server checks the host, the body size and the bearer token, then admission limits, then gives each caller and conversation its own agent. A run takes the conversation lock and then the one-model gate, runs only the exposed tools, and the answer comes back as a task update.">
</picture>

`/agents` is the live table of every subagent call, with its kind, status, time and tokens. Press `x` on a row to cancel that one child while the parent carries on:

<div align="center">
<img src="docs/assets/screens/agent-tui/hero-agent-agents-table.png" width="860px" alt="The /agents screen: the A2A server is serving, four configured subagents (researcher as a workflow, team_docs over A2A, cloud and local_api as API subagents), and a table with the team_docs call finished ok in 12.51 seconds with 1663 tokens.">
</div>

Anything that leaves the agent asks first. Every tool call goes through the same permission check, and a subagent that is a model behind an API shows where the task would be sent:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagrams/approval-flow-dark.svg">
  <img src="docs/assets/diagrams/approval-flow-light.svg" alt="The model asks for a tool. One wrapper, events.observed, checks the permission of that tool or subagent. Allow runs it. Ask opens an approval panel with once, session, always and deny when someone is there to answer, and counts as no when nobody is. Deny sends the model a plain sentence.">
</picture>

You choose once, for the session, for this project, or deny:

<div align="center">
<img src="docs/assets/screens/agent-tui/agent-approval-local-api.png" width="800px" alt="The approval panel for the local_api subagent: it warns that the task is sent to http://localhost:8000/v3 and offers Allow once, Allow for the remainder of the session, Always allow this tool in this project, and Deny.">
</div>

- `ovat` loads the folder's `workflow.yml` only once you trust the folder, because loading a workflow starts the tools it lists, and a cloned repository should not get to do that. `ovat init` trusts the folder it writes into. Elsewhere, run `/trust` in the TUI or `ovat agent --trust`, or name the file: `ovat agent workflow.yml`. Trust is kept in `~/.ovat/trusted.json`, never in the project.
- Sessions are saved. `ovat agent --continue` or `--resume <id>` (or `/resume`) brings one back, `Esc Esc` rewinds, `/branch` forks, `/compact` summarizes.
- `Shift+Tab` approves every tool for the session, `!cmd` runs a shell command, `/` lists the commands.
- `/model`, `/thinking` and `/config` change the workflow and save it to `workflow.yml` with your comments kept; `/theme` and `/mcp` switch the look and the MCP servers.
- `/todo` shows the task list. `/agents` is a live table of subagents and peers: press `x` to cancel one child while the parent carries on.
- `/voice` turns dictation on, `Ctrl+R` records and a level bar shows what the microphone hears. It keeps listening until you press `Ctrl+R` again or 10 seconds pass without speech; `Esc` cancels. The model comes from the workflow's `transcribe` tool or `OVAT_WHISPER_MODEL`.

<a id="voice-demo"></a>

[Voice dictation demonstration](https://github.com/user-attachments/assets/c6e91413-3d9b-4a5f-ac4c-acdb3fb3d204)

<sub>Voice dictation: `Ctrl+R` records, local Whisper turns it into text (1 minute).</sub>

You can see what the agent did. `/trace` lists the turns of the last answer, which tool ran in each, how long it took and how many tokens went in and out (here the model called `search_docs` twice, then handed the question to a subagent for 53 seconds). `/status` and `/tools` show the totals and the permission of every tool:

<div align="center">
<img src="docs/assets/screens/agent-tui/agent-trace-and-model-picker.png" width="800px" alt="The /tools table with search_docs and delegate, the /status token totals, and the /trace of the last answer: three turns with the tool calls search_docs and delegate and their times and token counts. The /model picker is open at the bottom.">
</div>

`/config` shows every setting and where it comes from, and saves a change into `workflow.yml` with your comments kept:

<div align="center">
<img src="docs/assets/screens/agent-tui/hero-agent-config-settings.png" width="860px" alt="The /config settings screen: active model, device, engine, enable_thinking and theme, then temperature, max_tokens, request_timeout, max_iterations, the system prompt and the permission of each tool and subagent.">
</div>

The CLI never needs it. `textual` and `pyfiglet` come only with the `[tui]` extra, and a test makes sure a plain install imports neither of them, nor LangChain, LlamaIndex, the Agents SDK or the A2A SDK.

---

## Telemetry

```bash
ovat run workflow.yml -i "..." --trace trace.json
ovat run workflow.yml -i "..." --telemetry live.jsonl
ovat telemetry
ovat telemetry --once
```

Two rules the numbers follow. **Unknown stays unknown**: a missing token count is `null`, never `0`. **A missing source says why**: on a Mac you see "Intel Unified Telemetry does not run on macOS", not a row of zeros. Note that `--trace` measures the *OVAT* process. With OVMS serving, the model lives in the OVMS process, so measure that one instead.

[How telemetry works](docs/ARCHITECTURE.md#telemetry).

In the agent TUI, `/telemetry` opens these live numbers. Here a local model is answering: Intel package power reads 23.5 W, the GPU clock reads 1,950 MHz, the KV cache reads 66.7% of its current allocation, and the NPU is idle because the model runs on the GPU:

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
| GPU / NPU | ❌ CPU only | ✅ verified | ⚠️ not verified |

✅ means it was run on that platform. Linux GPU and NPU are **not verified**: the Linux testing was done in WSL2, which has no access to the GPU or NPU (no `/dev/dri`). The CPU path is proven there; the accelerators are not. They are expected to work with current drivers, but nobody has shown it yet.

OVMS also has no build for Apple Silicon. Its x86 Docker image runs under Rosetta, which is fine for small test models and slow for real ones.

### Compatibility Notes

Platform compatibility depends on the available OVMS build, supported Python version, device drivers and model format.

For the latest verified installation requirements, refer to the [Install](#install) and [Platform support](#platform-support) sections.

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

### Before Reporting an Issue

When reporting a bug, include:

- Operating system and version.
- Python version.
- OVAT version.
- OVMS version, if applicable.
- Model name and configured device.
- Relevant workflow configuration with secrets removed.
- Exact command used.
- Complete error message or relevant logs.
- Steps to reproduce the issue.

This helps make issues reproducible and easier to investigate.

---

## Security & Privacy

OVAT is designed around local model execution and explicit tool permissions.

However, local inference and external tool execution are different things.

### Security Features

- Local model inference through supported execution paths.
- Configurable permissions for built-in tools.
- Approval workflows for sensitive operations.
- Project-scoped file tools.
- Explicit environment-variable forwarding to MCP servers.
- A2A bearer-token authentication.
- A2A admission controls.
- Restricted tool exposure to remote A2A callers.

### Security Recommendations

1. Review workflow YAML files before running them.
2. Only trust repositories and project directories you control.
3. Read shell commands before approving them.
4. Keep credentials in environment variables.
5. Avoid exposing OVMS without authentication.
6. Review MCP servers before connecting them.
7. Understand which subagents and services receive your data.
8. Use appropriate operating-system security controls.

**Important:** Shell execution is not sandboxed. OVAT's permission system helps control tool execution but does not replace operating-system isolation or a complete security boundary.

See [What leaves the machine](#what-leaves-the-machine) for external communication details.

---

## Performance & Benchmarking

OVAT includes benchmarking and telemetry capabilities to help developers inspect agent behavior across supported engines and hardware configurations.

### Benchmarking Commands

```bash
ovat bench workflow.yml -i "Explain the project architecture"
```

Run repeated comparisons:

```bash
ovat bench workflow.yml -i "Explain the project architecture" --repeat 5
```

Generate a report:

```bash
ovat bench workflow.yml -i "Explain the project architecture" --out report.json
```

### Measurement Principles

- Use the same question when comparing engines.
- Keep the model and server configuration consistent.
- Distinguish measured values from estimates.
- Do not treat missing measurements as zero.
- Record hardware and software versions.
- Consider model loading memory separately from runtime memory.
- Repeat measurements when evaluating consistency.

For existing measured results, see [Why the OVMS version pin matters](#install) and the [Telemetry](#telemetry) section.

---

## Frequently Asked Questions

### Does OVAT require an API key?

No API key is required for the documented local model execution path. External API subagents and services may require their own credentials.

### Does OVAT work without an Intel GPU?

Yes. The CPU execution path is supported. GPU and NPU availability depends on hardware, drivers and platform support.

### Can I switch agent frameworks?

Yes. Select a different supported `agent.type` or use the engine flags for an individual run.

### Can OVAT search local documents?

Yes. Configure RAG, index your documents and use the built-in `search_docs` tool.

### Can I use multiple agents?

Yes. OVAT supports workflow, API and A2A subagents through delegation.

### Can I connect external tools?

Yes. OVAT supports MCP servers and other documented integration paths.

### Does OVAT send my documents to external servers?

Local inference and document indexing are designed to run locally. However, external APIs, web tools, MCP servers and A2A peers can receive information depending on your workflow configuration.

### Does OVAT support macOS?

macOS supports development and local chat. The OVMS-based serving commands are not supported there.

### Can I build a coding agent?

Yes. The TUI includes coding and research workflows with file inspection, editing, shell execution and approval controls. See [`examples/coding/`](examples/coding/).

### Where can I find all configuration options?

See [`docs/workflow_yaml_reference.md`](docs/workflow_yaml_reference.md).

---

## Roadmap & Future Development

OVAT is designed to evolve alongside the local AI and agent ecosystem.

Potential areas for continued development include:

- Additional model compatibility.
- Expanded OpenVINO device support.
- More built-in tools.
- Improved agent orchestration.
- Additional MCP integrations.
- Better developer observability.
- Expanded testing across hardware configurations.
- Documentation and developer experience improvements.

This section describes development directions, not a list of completed or committed features. For actual project status, see the [GitHub repository](https://github.com/Lagmator22/ovat).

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
python -m venv .venv && source .venv/bin/activate
# Windows: .venv\Scripts\activate.bat

pip install -e ".[dev]"
pytest -q                    # about 1500 tests, no server needed
pytest -m live               # against a running OVMS (AI PC only)
```

Tests marked `live` need OVMS and tests marked `rag` need bge-small on disk. Both skip themselves when those are missing, so a fresh clone passes.

### Contributing

Contributions are welcome from developers interested in local AI, OpenVINO, agent frameworks and developer tooling.

Useful contribution areas include:

- Bug fixes and reliability improvements.
- New built-in tools.
- Model compatibility.
- Agent engine integrations.
- MCP integrations.
- Documentation improvements.
- Performance optimizations.
- Cross-platform testing.
- TUI improvements.

Before submitting changes:

1. Review the project-specific instructions in `AGENTS.md`.
2. Keep changes modular and maintainable.
3. Add tests for new functionality.
4. Update documentation when behavior changes.
5. Run the relevant test suite.
6. Include reproducible steps for bug fixes.

For bugs and feature requests, use the [GitHub Issues](https://github.com/Lagmator22/ovat/issues) page.

For source contributions, submit a [Pull Request](https://github.com/Lagmator22/ovat/pulls).

---

## Acknowledgements

OVAT builds on the work of the open-source ecosystem.

Special thanks to the communities and projects behind:

- [OpenVINO](https://docs.openvino.ai/)
- [OpenVINO Model Server](https://github.com/openvinotoolkit/model_server)
- [Hugging Face](https://huggingface.co/)
- [LangChain](https://www.langchain.com/)
- [LlamaIndex](https://www.llamaindex.ai/)
- [OpenAI Agents SDK](https://github.com/openai/openai-agents-python)
- [Model Context Protocol](https://modelcontextprotocol.io/)
- [Python](https://www.python.org/)
- [Textual](https://textual.textualize.io/)

Their work makes it possible to build a flexible local AI agent development environment.

---

## License

Licensed under [Apache 2.0](LICENSE).

