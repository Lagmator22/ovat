<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ovat-logo-dark.png">
  <img src="docs/assets/ovat-logo-light.png" width="520px" alt="OpenVINO Agentic Toolkit for AIPC">
</picture>

<h3 align="center">
Build a local AI agent on an Intel AI PC from one YAML file.
</h3>

<p align="center">
 <a href="https://lagmator22.github.io/ovat-navigate/"><b>Docs site</b></a> • <a href="#quickstart"><b>Quickstart</b></a> • <a href="#examples"><b>Examples</b></a> • <a href="docs/workflow_yaml_reference.md"><b>Reference</b></a> • <a href="docs/ARCHITECTURE.md"><b>Architecture</b></a> • <a href="docs/GSOC_2026.md"><b>The story and the tests</b></a>
</p>

[![PyPI](https://img.shields.io/pypi/v/ovat)](https://pypi.org/project/ovat/)
[![Python](https://img.shields.io/pypi/pyversions/ovat)](https://pypi.org/project/ovat/)
[![License](https://img.shields.io/pypi/l/ovat)](LICENSE)

https://github.com/user-attachments/assets/15da336d-67d4-424b-8456-8f33e856f09d

<sub>What OVAT is, in 1:38. More videos: <a href="#agent-demo">it fixes a bug</a>, <a href="#engines-demo">four engines, one question</a>, <a href="#voice-demo">talk instead of type</a>.</sub>

</div>

An **agent** is a language model that can use tools: search your files, listen
to a recording, look at an image, edit code. OVAT builds one from a config file
and runs it on your own machine. No API key, no cloud, no boilerplate.

- **One file.** The model, its device, the tools and the prompt live in `workflow.yml`.
- **Four engines.** OVAT's own loop, LangChain, LlamaIndex or the OpenAI Agents SDK. Switching is one word.
- **Intel CPU, GPU and NPU**, through [OpenVINO Model Server](https://docs.openvino.ai/2026/model-server/ovms_what_is_openvino_model_server.html) (OVMS).
- **It asks first.** Writing files, running commands and going online need your yes.

Made in Google Summer of Code 2026 with the OpenVINO team.

## Quickstart

On Windows or Linux:

```bash
pip install ovat
ovat setup                                            # install the model server, once
ovat init workflow.yml                                # write a starter config
ovat doctor workflow.yml                              # check everything; fix red rows first
ovat serve workflow.yml                               # start the model (first run downloads 3.5 GB)
ovat run workflow.yml -i "what tools do you have?"    # ask
ovat serve workflow.yml --stop                        # stop the model
```

Linux needs a few system packages first, and a GPU or NPU needs a current
driver: see [Install](#install). On a **Mac** there is no OVMS, so use
[local chat](#on-a-mac).

## How it works

OVAT sends your question to the model. If the reply asks for a tool, OVAT runs
the tool and sends the result back. When a reply asks for nothing, that is the
answer.

<p align="center">
<img src="docs/assets/diagrams/agent-loop.svg" width="860px" alt="The agent loop: the question goes to the model; a reply that asks for a tool makes the tool run as Python on your machine; the result goes back to the model; a reply with no tool call is the answer, shown with its sources. The loop stops after max_iterations rounds.">
</p>

This is a whole agent:

```yaml
model:
  name: Qwen3.5-4B-int4-ov
  device: GPU                # CPU, GPU or NPU
tools:
  - name: search_docs
    type: builtin
agent:
  type: native               # or react, llamaindex, openai-agents
  max_iterations: 10
```

A misspelt key is an error, never silently ignored. Every field is in the
[reference](docs/workflow_yaml_reference.md).

## Ask your own documents

`ovat index` reads a folder once. After that the agent searches it, answers, and
names the files it used. With a clone of this repo:

```bash
pip install "ovat[convert]"                           # once: convert the small search model
optimum-cli export openvino --model BAAI/bge-small-en-v1.5 \
    --task feature-extraction models/bge-small-en-v1.5

ovat index ./examples/rag/docs examples/rag/workflow.yml
ovat serve examples/rag/workflow.yml
ovat run examples/rag/workflow.yml -i "What is OVAT's memory budget?"
```

```
According to the OVAT engineering notes, OVAT targets a peak resident set of under 8 GB
for a full agent run on the minimal tier.

sources: examples/rag/docs/ovat-facts.md
```

On the `native` engine OVAT prints the `sources:` line itself, and it warns you
when a file changed after you indexed it. For your own notes, copy the `rag:`
block from [`examples/rag/`](examples/rag/) into your `workflow.yml`. Without
one, `search_docs` returns a placeholder.

<a id="on-a-mac"></a>
**On a Mac**, or anywhere without a server, `ovat chat` answers from the same
index with a model inside OVAT itself. It has no tools.

```bash
hf download OpenVINO/Qwen3.5-0.8B-int4-ov --local-dir models/Qwen3.5-0.8B-int4-ov
ovat chat examples/rag/workflow.yml -i "What is OVAT's memory budget?"
```

## Compare the four engines

<a id="engines-demo"></a>

https://github.com/user-attachments/assets/ff527e76-807e-4569-b1fc-6cf543427a95

<sub>One question through all four engines, then a run trace and `ovat bench` (1:37).</sub>

```bash
pip install "ovat[langchain,llamaindex,openai-agents]"
ovat bench workflow.yml -i "your question"            # all four, side by side
ovat run workflow.yml -i "your question" --langchain  # one engine, one run
```

## The terminal app

`pip install "ovat[tui]"`, then type `ovat` in any project.

<a id="agent-demo"></a>

https://github.com/user-attachments/assets/ef448c3b-4b81-4719-8a7c-e4c3eea2a01f

<sub>The agent finds and fixes a bug, asking before each step (1:27).</sub>

Answers stream in, file changes show as diffs, and the bar shows live CPU, GPU,
NPU and RAM. You can drop pictures and PDFs on the prompt, hand work to
**subagents**, and talk to other agents over A2A (the Agent2Agent protocol).
Every screen is in [The agent TUI](docs/AGENT_TUI.md).

<a id="voice-demo"></a>

https://github.com/user-attachments/assets/e176c125-d074-4a7f-b916-2d10c8a74f0f

<sub>Voice: `Ctrl+R` records, and a local Whisper turns it into text (48 seconds).</sub>

## What it may do on its own

Searching and reading run freely. Writing files, running commands, fetching web
pages and sending work to an agent elsewhere ask first. When nobody is there to
answer, as in `ovat run`, asking means no.

<p align="center">
<img src="docs/assets/diagrams/approval-flow.svg" width="860px" alt="The model asks for a tool. One wrapper, events.observed, checks the permission of that tool or subagent. Allow runs it. Ask opens an approval panel with once, session, always and deny when someone is there to answer, and counts as no when nobody is. Deny sends the model a plain sentence.">
</p>

Two things to know: an approved shell command runs with your full rights, there
is no sandbox. And `ovat` does not load a cloned project's `workflow.yml` until
you run `/trust`, because loading it can start programs.

<details>
<summary><b>The 13 built-in tools, and adding your own with MCP</b></summary>

| Tool | What it does | Default |
| --- | --- | --- |
| `search_docs` | Searches your indexed documents | allow |
| `transcribe` | Turns speech in an audio file into text | allow |
| `describe_image` | Describes an image or answers a question about it | allow |
| `list_files`, `read_file`, `grep` | List, read and search the project's files | allow |
| `todo` | Keeps the agent's task list | allow |
| `ask_user` | Asks you a question and waits | allow |
| `write_file`, `edit` | Create or change a file in the project | ask |
| `shell` | Runs a command in the project folder | ask |
| `web_fetch`, `web_search` | Fetch a page, search the web | ask |

Name the ones you want under `tools:`, and add `permission: allow`, `ask` or
`deny` to change a default. The file tools stay inside the project folder;
`shell` starts there but is not fenced in, so read each command before you allow
it.

Any [MCP](https://modelcontextprotocol.io) server works as a tool too (MCP is a
common plug for tools). Use `mcp_stdio` for one OVAT starts, and `mcp_http` or
`mcp_sse` with a `url:` for one that is already running:

```yaml
tools:
  - name: filesystem
    type: mcp_stdio
    command: ["npx", "-y", "@modelcontextprotocol/server-filesystem", "/docs"]
    env:
      API_TOKEN: ${MY_TOKEN}     # read from your shell
```

A server OVAT starts sees only a few of your environment variables, plus the
ones under `env:`. MCP servers started over stdio or reached on localhost are
allowed by default; set `permission: ask` to be asked. `search_docs`,
`transcribe` and `describe_image` are MCP servers themselves, for example
`python -m ovat.tools.transcribe`.

</details>

<details>
<summary><b>What leaves your machine</b></summary>

OVAT itself sends nothing. `web_fetch`, `web_search`, API subagents, A2A peers
and MCP servers send what you give them, and only when your workflow names them.

One library can call out on its own: OpenVINO is set up to send a usage event
when it is imported. Run `opt_in_out --opt_out` once to turn that off.

</details>

## Install

| | Needs |
| --- | --- |
| **Python** | 3.10 to 3.14 |
| **Full agent** | Windows 11, Ubuntu 22.04 or 24.04, or RHEL 9, on x86-64 |
| **Local chat and development** | the above, or macOS |
| **Memory** | 16 GB is comfortable. 8 GB is enough for chat with the smallest model |
| **Disk** | about 8 GB, or 15 GB with document search |

`ovat setup` picks the right OVMS build, checks its SHA-256 and unpacks it into
`~/.ovat/ovms`. It changes no `PATH`. OVAT is tested with **OVMS 2026.4.1**; if
you have an older one, run `ovat setup --force`.

| Extra | `pip install "ovat[...]"` gives you |
| --- | --- |
| `tui` | the terminal app, voice and PDFs |
| `langchain`, `llamaindex`, `openai-agents` | that engine |
| `a2a` | talking to other agents |
| `pdf` | reading PDFs without the terminal app |
| `convert` | converting Hugging Face models to OpenVINO |
| `all` | everything except `convert` |

<details>
<summary><b>Linux: system packages to install first</b></summary>

```bash
sudo apt update && sudo apt install -y python3 python3-venv python3-pip libxml2 curl   # Ubuntu
sudo dnf install -y python3 python3-pip libxml2 curl                                   # RHEL 9, Rocky, Alma
```

OVMS also needs Jinja2 in the **system** Python (use `pip3.12` on RHEL 9):

```bash
pip3 install "Jinja2==3.1.6" "MarkupSafe==3.0.2"
```

Without it the server starts and then every question fails with a 400 "Chat
template not loaded correctly". If Ubuntu 24.04 refuses with
"externally-managed-environment", install into a folder and point `PYTHONPATH`
at it before `ovat serve`:

```bash
python3 -m pip install --target "$HOME/.ovat/pylibs" "Jinja2==3.1.6" "MarkupSafe==3.0.2"
export PYTHONPATH="$HOME/.ovat/pylibs"
```

Voice needs `libportaudio2`. Ubuntu 26.04 has no OVMS build yet.

</details>

<details>
<summary><b>GPU and NPU drivers, and Windows</b></summary>

An old driver shows up as a missing device in `ovat doctor`, not as an error.

- Windows: [GPU driver](https://www.intel.com/content/www/us/en/download/785597/intel-arc-iris-xe-graphics-windows.html), [NPU driver](https://www.intel.com/content/www/us/en/download/794734/intel-npu-driver-windows.html), and the [Visual C++ Redistributable](https://aka.ms/vs/17/release/VC_redist.x64.exe), which OVMS needs to start
- Linux: [GPU](https://docs.openvino.ai/2026/get-started/install-openvino/configurations/configurations-intel-gpu.html), [NPU](https://docs.openvino.ai/2026/get-started/install-openvino/configurations/configurations-intel-npu.html)

No internet on that machine?
[Install OVMS by hand](docs/ARCHITECTURE.md#installing-it-by-hand-air-gapped-machines-or-a-build-you-already-have).

</details>

## Pick a model

| Model | Download | Memory | A question that searches your files | Use it for |
| --- | --- | --- | --- | --- |
| [`Qwen3.5-4B-int4-ov`](https://huggingface.co/OpenVINO/Qwen3.5-4B-int4-ov) | 3.5 GB | 4.1 GB | 14 s on the GPU, 100 s on the CPU | **The default.** Text, images and tools |
| [`gemma-4-E4B-it-int4-ov`](https://huggingface.co/OpenVINO/gemma-4-E4B-it-int4-ov) | 7.1 GB | 7.4 GB | 7 s | the quickest answers with tools |
| [`Qwen3-8B-int4-ov`](https://huggingface.co/OpenVINO/Qwen3-8B-int4-ov) | 4.9 GB | 5.3 GB | 31 s | longer reasoning, no images |
| [`Qwen3.5-0.8B-int4-ov`](https://huggingface.co/OpenVINO/Qwen3.5-0.8B-int4-ov) | 0.9 GB | 1.5 GB | 5 s, but only 3 of 5 right | chat on 8 GB machines, **not tools** |

Median of five questions on a Core Ultra 7 258V with 32 GB (30 December 2026,
OVMS 2026.4.1). Long conversations need more memory.

The **NPU** can run the agent too, tool calls included, with a model exported for
it (`-int4-cw-ov`): see [`examples/document-qa-npu.yml`](examples/document-qa-npu.yml).

## Examples

| Folder | Shows |
| --- | --- |
| [`examples/rag/`](examples/rag/) | Answers from your own documents, with sources |
| [`examples/audio-multimodal/`](examples/audio-multimodal/) | Transcribe a recording, describe an image |
| [`examples/react/`](examples/react/) | The same agent through LangChain, and all four engines compared |
| [`examples/agent/`](examples/agent/) | The terminal app with subagents and A2A |
| [`examples/coding/`](examples/coding/) | An agent that reads, edits and tests your project |
| [`examples/plano/`](examples/plano/) | OpenTelemetry traces through the plano gateway |

They are not in the pip package, so clone the repo to run them.

## Commands

| Command | What it does |
| --- | --- |
| `ovat setup` | Install OVMS, once per machine |
| `ovat init [path]` | Write a starter `workflow.yml` for this machine |
| `ovat doctor [config]` | Check Python, devices, OVMS and the config |
| `ovat serve <config>` | Start the model server; `--stop` ends it |
| `ovat run <config> -i "..."` | Ask the agent; `--trace FILE` records what it did |
| `ovat chat <config> -i "..."` | Answer from your documents, no server and no tools |
| `ovat index <folder> <config>` | Make a folder searchable |
| `ovat bench <config> -i "..."` | One question through several engines |
| `ovat telemetry` | Live CPU, memory and Intel hardware numbers |
| `ovat models [list\|pull]` | List or download models |
| `ovat` or `ovat agent` | Open the terminal app |
| `ovat a2a serve\|card\|call\|token` | Offer your agent to others, or ask theirs |

The model server listens on this machine only. `ovat serve --host 0.0.0.0` opens
it to the network; set `model.ovms_api_key_env` then, or anyone there can use it.

## Platform support

| | macOS | Windows 11 | Linux |
| --- | --- | --- | --- |
| Local chat, terminal app, `index`, `doctor` | ✅ | ✅ | ✅ |
| Full agent (`setup`, `serve`, `run`, `bench`) | ❌ no OVMS build | ✅ | ✅ |
| GPU | ❌ | ✅ | ✅ tested in WSL2 |
| NPU | ❌ | ✅ | ⚠️ not tested |

The GPU on Linux needs Intel's current
[compute runtime](https://github.com/intel/compute-runtime/releases). Ubuntu
24.04 ships an older one.

## When something is wrong

Run `ovat doctor workflow.yml` first. It finds most problems and says what to do.

| You see | Do this |
| --- | --- |
| It answers, but never calls a tool | Remove `tool_parser`, and OVAT picks the right one |
| `search_docs` returns `[stub]` | Add a `rag:` block and run `ovat index` |
| Every question fails with a 400 on Linux | Install Jinja2: see [Install](#install) |
| "OVMS exited without becoming ready" | Run `ovat setup --force`. On Windows, also install the Visual C++ Redistributable |
| No GPU or NPU in `doctor` | Update the driver: see [Install](#install) |
| `serve` looks stuck | The first run downloads the model; watch `ovms.log` |
| Indexed documents changed | Run `ovat index` on that folder again |
| Voice finds no model | Set the `transcribe` tool's model, or `OVAT_WHISPER_MODEL` |

## Read more

| | |
| --- | --- |
| [Docs site](https://lagmator22.github.io/ovat-navigate/) | A guided tour of the project and the code |
| [Walkthrough](docs/BLOG.md) | What OVAT is and how to use it, step by step |
| [The agent TUI](docs/AGENT_TUI.md) | The terminal app, screen by screen |
| [Workflow reference](docs/workflow_yaml_reference.md) | Every `workflow.yml` field |
| [Architecture](docs/ARCHITECTURE.md) | How it is built |
| [Design decisions](docs/DECISIONS.md) | Why it is built that way, with the measurements |
| [The story and the tests](docs/GSOC_2026.md) | How it was made, what was measured, and how agents fail |
| [Evaluation data](evals/ovms-2026-10/) | The questions, answers and grading script behind the numbers |

## Development

```bash
git clone https://github.com/Lagmator22/ovat.git && cd ovat
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate.bat
pip install -e ".[dev]"
pytest -q                                             # no server needed
```

[`AGENTS.md`](AGENTS.md) has the contributor rules and known traps. Licensed
under [Apache 2.0](LICENSE).
