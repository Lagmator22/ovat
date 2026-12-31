# Build a local AI agent on your Intel laptop with one YAML file

*OVAT, the OpenVINO Agentic Toolkit, turns the boilerplate of a tool-calling
agent into a config file, and runs the whole thing on your own hardware.*

<div align="center">
<img src="assets/ovat-banner.png" width="820px" alt="OpenVINO Agentic Toolkit for AIPC">
</div>

---

## Contents

1. [The problem: every local agent starts with the same plumbing](#1-the-problem-every-local-agent-starts-with-the-same-plumbing)
2. [What OVAT gives you](#2-what-ovat-gives-you)
3. [Why OpenVINO and OVMS](#3-why-openvino-and-ovms)
4. [Install and first run](#4-install-and-first-run)
5. [Example 1: Ask your own documents (RAG)](#5-example-1-ask-your-own-documents-rag)
6. [Example 2: Swap the agent framework in one word](#6-example-2-swap-the-agent-framework-in-one-word)
7. [Example 3: Listen and look (audio + vision)](#7-example-3-listen-and-look-audio--vision)
8. [A terminal UI, if you want one](#8-a-terminal-ui-if-you-want-one)
9. [System requirements](#9-system-requirements)
10. [Where the time and memory actually go](#10-where-the-time-and-memory-actually-go)
11. [Extending OVAT with your own tools](#11-extending-ovat-with-your-own-tools)
12. [What it is not](#12-what-it-is-not)
13. [Try it](#13-try-it)

---

## 1. The problem: every local agent starts with the same plumbing

An "AI agent" is a simple idea: a model that can call your functions. Ask it
about a file, and instead of guessing, it calls `search_docs` and reads the
answer back to you.

Building one that runs on your own machine takes longer than you would expect,
because you end up writing the same pieces by hand: the loop that sends the
conversation to the model and runs the tools it asks for, a JSON schema for
every tool, retries and error handling for when the model or a tool gets it
wrong, and the setup that starts a model server on the right device. Change the
framework, the model or the device, and a good part of that code changes too.

Here is the smallest version of that loop, against a local model server:

```python
import json
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v3", api_key="not-needed")

tools = [{"type": "function", "function": {
    "name": "search_docs",
    "description": "Search the user's local documents",
    "parameters": {"type": "object",
                   "properties": {"query": {"type": "string"}},
                   "required": ["query"]}}}]           # hand-written schema

messages = [{"role": "user", "content": question}]
while True:                                            # the loop, by hand
    r = client.chat.completions.create(
        model="Qwen3.5-4B-int4-ov", messages=messages,
        tools=tools, tool_choice="auto")
    msg = r.choices[0].message
    if not msg.tool_calls:                             # no tool asked for: done
        print(msg.content)
        break
    messages.append(msg)
    for call in msg.tool_calls:                        # dispatch, by hand
        args = json.loads(call.function.arguments)     # may be malformed
        result = run_my_tool(call.function.name, args)
        messages.append({"role": "tool",
                         "tool_call_id": call.id,
                         "content": str(result)})
```

That is a screenful already, and a lot is still missing: an iteration cap so a
confused model cannot loop forever, error handling so a failing tool does not
kill the run, session history if you want a second turn, device selection, and
starting the model server in the first place.

You probably sat down to build something else. That plumbing is the part OVAT
takes over.

**What OVAT changes: one YAML file and one command.** You state what you want
(this model, on this device, with these tools and this system prompt) and OVAT
builds the agent. The framework is one word in that file, and swapping it
changes nothing else. Your tools, your prompt and your Python stay as they are.

---

## 2. What OVAT gives you

OVAT is a pip-installable Python library and CLI. You describe the agent; it
builds it.

```yaml
# workflow.yml
model:
  name: Qwen3.5-4B-int4-ov
  device: GPU
  tool_parser: qwen3coder
  source_model: OpenVINO/Qwen3.5-4B-int4-ov

tools:
  - name: search_docs
    type: builtin

agent:
  type: native
  max_iterations: 10
  system_prompt: >-
    You answer questions about the user's own documents. Always call
    search_docs first, and cite the source path you used.
```

```bash
ovat serve workflow.yml                       # start the model server
ovat run workflow.yml -i "what tools do you have?"
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/core-flow-dark.svg">
  <img src="assets/diagrams/core-flow-light.svg" alt="workflow.yml is checked against a strict schema, the agent factory wires the model, tools and search, one of four engines runs the loop, and the model runs on an OVMS server or locally through openvino_genai, on an Intel CPU, GPU or NPU. The answer comes back with its sources.">
</picture>

That is the whole setup. Without a `rag:` block, `search_docs` runs in stub mode so you can check the wiring first; Section 5 adds real document retrieval. The loop, schemas, history, retries and error messages belong to OVAT. Twelve CLI commands and the `ovat a2a` group (plus running bare `ovat` to open the terminal UI) cover the lifecycle:

| Command | Does |
| --- | --- |
| `ovat setup` | install OpenVINO Model Server for this OS, once |
| `ovat init` | write a starter `workflow.yml` |
| `ovat doctor` | check Python, devices, drivers, OVMS, and your config |
| `ovat serve` / `--stop` | start and stop the model server |
| `ovat run` | ask the agent a question |
| `ovat chat` | local retrieve-then-answer, no server needed |
| `ovat index` | embed a folder of documents |
| `ovat bench` | run one question through every engine, side by side |
| `ovat models` | list and pull models |
| `ovat telemetry` | live CPU / RAM / Intel hardware numbers |
| `ovat` / `ovat agent` | open the full-screen terminal agent UI (`ovat tui` is an alias) |
| `ovat a2a serve` | offer a workflow to other agents over A2A |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/agent-loop-dark.svg">
  <img src="assets/diagrams/agent-loop-light.svg" alt="The question goes to the model; a reply that asks for a tool makes the tool run as Python on your machine; the result goes back to the model; a reply with no tool call is the answer, shown with its sources. The loop stops after max_iterations rounds.">
</picture>

---

## 3. Why OpenVINO and OVMS

OVAT does not do inference. That is
[OpenVINO Model Server](https://docs.openvino.ai/2026/model-server/ovms_what_is_openvino_model_server.html)'s
job, and OVMS is already very good at the hard parts:

- **An OpenAI-compatible `/v3` endpoint**, so any client that speaks OpenAI works
- **Tool-call decoding** in C++, chosen with `--tool_parser`
- **Continuous batching and prefix caching**
- **Real device targeting**: CPU, integrated GPU or NPU, picked with one option

OVMS serves the model, and it can pick a GPU and a tool parser by itself when
you name neither. The agent around it is still yours to build: the loop, the
tools and their schemas, document search, and when to start and stop the
server. OVAT is that layer, the same way `kubectl` wraps the Kubernetes API
rather than replacing it.

OpenVINO is the other half: it runs the model on the CPU, GPU or NPU of an
Intel AI PC. Compressing a model's weights to INT8 or INT4 is one of the ways it
makes a model fit and run faster. Qwen3.5-4B with INT4 weights is a 3.5 GB
download and runs on an integrated GPU.

OVAT detects what you have via `openvino.Core().get_available_devices()` and
suggests a device for each kind of model. This is OVAT's default routing
suggestion, the one `ovat init` and `ovat doctor` show:

| Model type | OVAT suggests | Why |
| --- | --- | --- |
| LLM | GPU if present | works with every export; dynamic shapes, KV cache |
| Embeddings | NPU if present | small, static shape, low power |
| Whisper | CPU | small enough that CPU latency is fine |
| Anything, no accelerator | CPU | always works |

You can override it, and nothing ties an LLM to the GPU, though the NPU needs an
export made for it (see below). In `workflow.yml`, `model.device`
defaults to `CPU`; `ovat init` writes the suggested device instead, and
whatever you set there wins. No device runs tools, either: the device
generates text, and the agent loop reads the tool call out of it and runs the
Python function itself.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/devices-dark.svg">
  <img src="assets/diagrams/devices-light.svg" alt="On an AI PC the agent model and vision go to the GPU, embeddings to the NPU, and speech to text to the CPU. With only a CPU, everything runs on the CPU.">
</picture>

**Where the models come from.** OpenVINO publishes models already converted
and optimised for its CPU, GPU and NPU targets on Hugging Face, in the
[OpenVINO organisation](https://huggingface.co/OpenVINO). Some are tuned for
one device, such as the
[LLMs optimized for NPU](https://huggingface.co/collections/OpenVINO/llms-optimized-for-npu)
collection, and many run well on more than one. For serving an LLM on the NPU
through OVMS, the export OVAT has measured working is the channel-wise
INT4 one (the `-int4-cw-ov` models). In December 2026, on OVMS 2026.4.1,
`Qwen3-8B-int4-cw-ov` ran a tool-calling agent on a LunarLake NPU, while the
stock `Qwen3.5-0.8B-int4-ov` did not load there. NPU support moves quickly,
so check the current OVMS docs for the model you want.

---

## 4. Install and first run

```bash
pip install ovat
ovat setup
```

That is nearly the whole install; the few system packages are listed below.
`ovat setup` works out which operating system you
are on (and on Linux, which distribution), downloads the matching OpenVINO
Model Server archive, checks its SHA-256, and unpacks it into `~/.ovat/ovms`,
a folder OVAT already searches. **Nothing is added to your `PATH` and no
environment variable is needed.** Run it once per machine.

It installs OVMS 2026.4.1, the version OVAT is tested against. We compared two
versions before settling on it, in October 2026: on 15 tool-calling questions
through all four engines on a Windows AI PC (LunarLake), 2026.4.1 answered 56 of
60 correctly against 42 of 60 for 2026.2.1, and its GPU server peaked at 4.9 GB
during those runs instead of 17.3 GB. The comparison has not been repeated on
Linux. If an older OVMS is already installed,
`ovat setup` and `ovat doctor` say so, and `ovat setup --force` replaces it.

**System packages first.** Two things `pip` cannot install for you:

- **Linux**: OVMS uses the system Python and needs Jinja2 there:
  `pip3 install "Jinja2==3.1.6" "MarkupSafe==3.0.2"`. Without it the server
  starts, and then every chat request fails with HTTP 400.
- **Windows**: OVMS needs the Visual C++ Redistributable, and the GPU and NPU
  need current Intel drivers.

The [README](https://github.com/Lagmator22/ovat#install) has the full commands,
including the Ubuntu 24.04 and RHEL 9 variants, and the driver links.

**On a Mac**, OVMS has no build, so there is no server and no tool-calling
agent. `openvino_genai` does run natively, and `ovat chat` answers from your own
indexed documents with it. Develop on the Mac, serve on the AI PC.

> **Why a subcommand and not the wheel?** The archive is 126 to 185 MB, and
> Linux needs three different builds that cannot be chosen when a wheel is
> built. This is the same shape as `playwright install`.

If you would rather unpack it yourself, the README has the manual steps. One
warning if you do: take the **`python_on`** build. The C++-only `python_off`
package cannot do tool calling, and the failure is silent: the agent answers
normally and simply never calls a tool.

Then:

```bash
ovat init workflow.yml       # a starter config, with your device auto-detected
ovat doctor workflow.yml     # confirm Python, devices, drivers, OVMS, config
```

`ovat setup` asks before it downloads; `ovat setup --yes` skips the question.

Run `doctor` before anything else. It prints one row per check and says what to
do about each row that is not green. On a new machine some rows are yellow: the
optional frameworks are not installed, there is no document index, and the
server is not running yet. Yellow is a hint. Only a red row has to be fixed
first. Here it is once the RAG example is set up and its server is running:

<div align="center">
<img src="assets/screens/doctor.png" width="720px" alt="ovat doctor on Windows with examples/rag/workflow.yml: twelve checks ok, including OpenVINO devices CPU, GPU and NPU, device routing, OVMS serving and OVMS reachable">
</div>

That is a real capture on an Intel AI PC. Note the
`OpenVINO devices` and `Device routing` rows.

Then a real run:

```bash
ovat serve workflow.yml      # first time: downloads the model, be patient
ovat run workflow.yml -i "what tools do you have?"
```

The first `serve` pulls a 3.5 GB model. It prints elapsed time as it goes and
only gives up after five minutes of no progress at all. A slow connection is
fine: it waits as long as the download keeps moving.

---

## 5. Example 1: Ask your own documents (RAG)

The most useful thing a local agent does: answer from your files, and tell you
which file it used. Nothing is uploaded anywhere.

```bash
# The embedder, once. It is the one model that needs converting.
pip install "ovat[convert]"
optimum-cli export openvino --model BAAI/bge-small-en-v1.5 \
    --task feature-extraction models/bge-small-en-v1.5

ovat index ./examples/rag/docs examples/rag/workflow.yml
ovat serve examples/rag/workflow.yml
ovat run examples/rag/workflow.yml -i "What is OVAT's memory budget?"
```

The answer looks like this (the wording varies with the model):

```
OVAT targets a peak resident set of under 8 GB for a full agent run on the minimal tier.

sources: examples/rag/docs/ovat-facts.md
```

Look at the `sources:` line. On the `native` engine OVAT prints those paths
**itself**, from what the search returned. The other three engines answer the
same question without that line. You can also ask the model to cite its sources, and most of the
time it will. The time it forgets is usually the time you are showing it to
someone.

The index also remembers when it read each file. Edit a document afterwards
and the next `ovat run` or `ovat chat` names it in a warning, because an old
index answers just as confidently from text that is no longer there.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/rag-dark.svg">
  <img src="assets/diagrams/rag-light.svg" alt="Index once: files are cut into chunks, turned into 384 numbers each by bge-small, and stored in a sqlite-vec file. Every question: the question is turned into numbers, the closest chunks are found, and the model answers from them and names the source files.">
</picture>

The config that does this is fifteen lines:

```yaml
tools:
  - name: search_docs
    type: builtin

rag:
  embeddings:
    provider: genai                 # runs in-process; indexing needs no server
    model: models/bge-small-en-v1.5
    device: CPU
    dim: 384
  retriever:
    provider: sqlite-vec
    db_path: examples/rag/rag_example.db
  chunk:
    size: 512
    overlap: 64                     # so a sentence across a boundary is findable
```

Every value is a swappable string. `provider: ovms` embeds on the server instead
of locally; `db_path` can live anywhere. Full walkthrough:
[`examples/rag/`](https://github.com/Lagmator22/ovat/tree/main/examples/rag).

---

## 6. Example 2: Swap the agent framework in one word

If you already use LangChain or LlamaIndex, you should not have to abandon it to
run locally. OVAT supports four engines behind the same config:

```yaml
agent:
  type: react        # native | react | llamaindex | openai-agents
```

- **`native`**. OVAT's own loop. No extra dependencies, and the only engine
  that records token counts per turn. OVMS returns token usage on every reply,
  and the other three engines record it per run.
- **`react`**. LangChain, `create_agent` + `ChatOpenAI` pointed at OVMS.
- **`llamaindex`**. LlamaIndex `FunctionAgent` + `OpenAILike`.
- **`openai-agents`**. The OpenAI Agents SDK, pointed at the local server.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/engines-dark.svg">
  <img src="assets/diagrams/engines-light.svg" alt="agent.type in workflow.yml selects one of four engines: native (built in), react (LangChain), llamaindex or openai-agents. All four talk to the same OVMS server with the same model, tools and endpoint.">
</picture>

The model, the tools and the prompt stay the same. `ovat bench` compares
them on your own question:

```bash
ovat bench examples/rag/workflow.yml -i "What is OVAT's memory budget?" --out report.json
```

One question, every engine, one server, side by side. This capture is from the
RAG example on an Intel AI PC:

<div align="center">
<img src="assets/screens/bench-tokens-all-four.png" width="820px" alt="ovat bench on examples/rag/workflow.yml on the Intel AI PC: native, react, llamaindex and openai-agents all answer ok, and every engine reports its tokens in and out and its tool calls.">
</div>

You get build time, answer time, peak memory, and token and tool-call counts.
`Peak MB` is OVAT's own process; the model's memory is in the OVMS process. One
question is not a ranking of frameworks. Use `--repeat` and your own questions
for that.

- **An engine that fails still gets a row.** A missing extra should not destroy
  the comparison you were running.
- **A dash means the number is unknown.** `0` would read as "used no tokens",
  and a benchmark built on that is quietly wrong.

You can also override for a single run without touching the file:

```bash
ovat run workflow.yml -i "..." --llamaindex
ovat run workflow.yml -i "..." --langchain      # --react also works
```

Full walkthrough: [`examples/react/`](https://github.com/Lagmator22/ovat/tree/main/examples/react).

---

## 7. Example 3: Listen and look (audio + vision)

Agents are more useful when they are not text-only. Two more built-in tools:

```yaml
tools:
  - name: transcribe        # speech-to-text
    type: builtin
    model: models/whisper-base-int8-ov
  - name: describe_image    # captions and visual Q&A
    type: builtin
    model: models/OpenVINO/Qwen3.5-4B-int4-ov   # the same model!
```

```bash
hf download OpenVINO/whisper-base-int8-ov --local-dir models/whisper-base-int8-ov

# a short clip to try it on (any .wav of yours works too)
curl -L https://storage.openvinotoolkit.org/models_contrib/speech/2021.2/librispeech_s5/how_are_you_doing_today.wav \
    -o examples/audio-multimodal/sample.wav

ovat run examples/audio-multimodal/workflow.yml \
    -i "What is said in examples/audio-multimodal/sample.wav?"
```

The agent decides to call `transcribe`, gets the text, and answers from it. Ask
about an image instead and it calls `describe_image`.

Note the second `model:`: the vision model is the **same folder** as the
agent's model. Qwen3.5 is a *unified* export, text generation and image
understanding in one set of weights, so the whole example costs 3.5 GB plus
80 MB of speech-to-text, rather than adding a separate 5 GB vision model.

Both models are named in the file, so anyone who has them can run the same
workflow.

Full walkthrough: [`examples/audio-multimodal/`](https://github.com/Lagmator22/ovat/tree/main/examples/audio-multimodal).

---

## 8. A terminal UI, if you want one

Everything above is the CLI, and the CLI is the core product. OVAT also ships a
full-screen terminal app: `pip install "ovat[tui]"`, then run `ovat` (or
`ovat agent`). Point it at a workflow and it streams answers and foldable
reasoning on the native engine, shows every tool call as a structured card,
swaps models and engines with `/model` and `/engine`, and pauses for explicit
approval before writing files, running shell commands or sending a task to an
agent on another machine. You can also drag pictures, PDFs or a whole folder onto the prompt.

Security boundaries are kept outside the repository: an untrusted directory's
`./workflow.yml` is never loaded automatically until you approve it with
`/trust` or `--trust` (because loading can start `mcp_stdio` servers), and
"Always allow" rules live in `~/.ovat/permissions.json` rather than inside the
project tree.

<div align="center">
<img src="assets/screens/agent-tui/hero-agent-start.png" width="820px" alt="The OVAT agent TUI right after start on an Intel AI PC: the banner says OVAT v1.6.0, Qwen3.5-4B-int4-ov on GPU, native engine, 1 tool and 3 subagents. A warning says the folder is not trusted yet and names /trust. The slash menu is open, and the bar shows live CPU, GPU, NPU and RAM.">
</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/agent-tui-dark.svg">
  <img src="assets/diagrams/agent-tui-light.svg" alt="You type in the terminal client. It sends a JSON-RPC request to OVAT's app server, which starts a turn on AgentSession. AgentSession runs the chosen engine on a worker thread; the engine asks the model on OVMS, and every tool call goes through one wrapper that reports events. The events travel back up the same layers and the client draws them.">
</picture>

A workflow can also name subagents, other agents it may hand a task to: another OVAT workflow, a model behind
any OpenAI-compatible API, or an agent running somewhere else and reached over
the Agent2Agent protocol (A2A). In the screenshot below, `/serve` offers the
open workflow over A2A, and the same TUI then asks it a question through the
`team_docs` subagent. The answer comes back over A2A, and the bar says
`a2a serving`.

<div align="center">
<img src="assets/screens/agent-tui/hero-agent-serve-and-a2a-answer.png" width="820px" alt="The agent TUI after /serve: the A2A server listens on 127.0.0.1 port 9100 and prints its card address, the exposed tool search_docs, and that delegate is not exposed. A question to the team_docs subagent is answered over A2A, and the bar shows a2a serving.">
</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/subagents-dark.svg">
  <img src="assets/diagrams/subagents-light.svg" alt="The main agent gets one tool, delegate(agent, task). A subagent is another OVAT workflow in this process, a model behind an OpenAI-compatible API, or an agent reached over A2A. Answers come back framed as information. Progress is reported as events and shown in the /agents table.">
</picture>

Two details matter here. The served agent is built with only the tools you
chose to expose, and `delegate` is deliberately not one of them, so a remote
caller cannot make your agent hand its work on to yet another agent.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/a2a-flow-dark.svg">
  <img src="assets/diagrams/a2a-flow-light.svg" alt="A caller sends a message. The server checks the host, the body size and the bearer token, then admission limits, then gives each caller and conversation its own agent. A run takes the conversation lock and then the one-model gate, runs only the exposed tools, and the answer comes back as a task update.">
</picture>

And a call that leaves the agent asks first:

<div align="center">
<img src="assets/screens/agent-tui/agent-approval-local-api.png" width="760px" alt="The approval panel for the local_api subagent: it warns that the task is sent to http://localhost:8000/v3 and offers Allow once, Allow for the remainder of the session, Always allow this tool in this project, and Deny.">
</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/approval-flow-dark.svg">
  <img src="assets/diagrams/approval-flow-light.svg" alt="The model asks for a tool. One wrapper, events.observed, checks the permission of that tool or subagent. Allow runs it. Ask opens an approval panel with once, session, always and deny when someone is there to answer, and counts as no when nobody is. Deny sends the model a plain sentence.">
</picture>

Afterwards you can see exactly what happened. `/trace` lists each turn of the
last answer, the tool that ran in it, how long it took and how many tokens
went in and out. In this run the model handed the question to the `researcher`
subagent, which took 13 of the 26 seconds.

<div align="center">
<img src="assets/screens/agent-tui/agent-trace.png" width="760px" alt="A question handed to the researcher subagent, its answer, and the /trace of it: two turns, the delegate call and their times and token counts.">
</div>

One rule shaped how all of this is built: **the CLI must work with no TUI
installed.** `textual`
and `pyfiglet` live in the `[tui]` extra only, a module-level `import textual`
appears only in the TUI's own files, and a test fails the build if the CLI's
entry point imports it or a command stops working without it. The same rule
keeps LangChain, LlamaIndex and the Agents SDK out of a plain CLI import.

It is an easy rule to break. One top-level import in the wrong module and a base
install crashes on startup, and the normal tests do not notice, because the dev
extra installs everything. So CI has a separate job that does a
bare install and asserts that importing the CLI pulls in none of them.

---

## 9. System requirements

Start from what your machine has, then pick the model that fits it.

| You have | Start with | Expect |
| --- | --- | --- |
| **8 GB RAM** | `Qwen3.5-0.8B-int4-ov` with `ovat chat` | chat over your documents. It **does not call tools reliably**, so do not build the agent on it |
| **16 GB RAM** | `Qwen3.5-4B-int4-ov` (default) | text, vision and tool calling in one model |
| **An Intel GPU** | same, `device: GPU` | much faster: about 14 s for a question that searches your files, against 100 s on the CPU of the same machine |
| **No Intel GPU** | same, `device: CPU` | works, slowly |
| **32 GB RAM** | `gemma-4-E4B-it-int4-ov` | the quickest answers with tools in our runs, measured on a 32 GB machine |
| **macOS** | `ovat chat` | development and local retrieval; no server |

And the models themselves:

| Model | Download | RAM | For |
| --- | --- | --- | --- |
| `Qwen3.5-0.8B-int4-ov` | 0.9 GB | 1.5 GB | chat on 8 GB machines, not tools |
| `Qwen3.5-4B-int4-ov` | 3.5 GB | 4.1 GB, peak 4.5 GB | the default; 16 GB machines |
| `gemma-4-E4B-it-int4-ov` | 7.1 GB | 7.4 GB | quickest with tools; vision too |
| `Qwen3-8B-int4-ov` | 4.9 GB | 5.3 GB, peak 5.9 GB | longer reasoning, slower; no vision |

These were measured on 30 December 2026 with OVAT 1.6.0 and OVMS 2026.4.1, on a
Core Ultra 7 258V with 32 GB of RAM and Windows 11. RAM is the memory of the OVMS
process with the model on the GPU, after five short questions. On the same
machine, five questions that each need a document search took:

| Model | Device | Right | Median time | Range |
| --- | --- | --- | --- | --- |
| Gemma 4 E4B | GPU | 5 of 5 | 7 s | 6 to 8 s |
| Qwen3.5-4B | GPU | 5 of 5 | 14 s | 13 to 27 s |
| Qwen3-8B | GPU | 4 of 5 | 31 s | 25 to 38 s |
| Qwen3-8B, `-int4-cw-ov` | NPU | 4 of 5 | 44 s | 31 to 77 s |
| Qwen3.5-4B | CPU | 5 of 5 | 100 s | 97 to 104 s |
| Qwen3.5-0.8B | GPU | 3 of 5 | 5 s | 3 to 7 s |

Five questions show the size of the differences, not which model is smarter. In
an earlier and wider test in December, 46 checks per model in the agent TUI,
Qwen3-8B passed 46, Qwen3.5-4B passed 45 (the miss was a wrong check) and Gemma 4
E4B passed 43, and all 46 after fixes made since.

**Linux.** The GPU is verified in Ubuntu 24.04 under WSL2 on a Core Ultra 7 258V
(December 2026): a short question that reads one file took 6 seconds, against 24
on the same machine's CPU. It needs Intel's current
[compute runtime](https://github.com/intel/compute-runtime/releases), because
the one Ubuntu 24.04 ships is older than that GPU. A plain Linux install was
not tried, and the NPU on Linux is not verified.

> **The RAM column is for a short answer.** A long generation grows
> the KV cache as it goes, and that is not included above. Measured in August
> 2026 on an AI PC with OVMS 2026.2.1, during a runaway 18-minute request, the KV cache grew 3.6 to 5.8 GB and
> `ovms.exe` reached **10.6 GB** resident. Cap it with `agent.max_iterations`
> and `model.max_tokens` (4096 by default), and leave some room above the
> steady figure.

The peak decides whether a model fits, and on the NPU it is higher: Qwen3-8B
took 10.1 GB while it was being compiled and 6.4 GB afterwards. An 8 GB machine
also has to hold the operating system and a growing conversation, so start there
with the 0.8B model and `ovat chat`.

Switching models is three lines:

```yaml
model:
  name: gemma-4-E4B-it-int4-ov
  source_model: OpenVINO/gemma-4-E4B-it-int4-ov
  tool_parser: gemma4
```

One more field matters more than it looks: `tool_parser`. It tells OVMS how to
decode the model's tool calls, and it depends on the model family: `qwen3coder`
for Qwen3.5, `hermes3` for Qwen3, `gemma4` for Gemma 4. Get it wrong and the model asks
for a tool, the server cannot read the request, and you get a fluent answer that
called nothing. OVAT derives it from the model name when you leave it out, and
warns loudly if a tool call comes back undecoded.

---

## 10. Where the time and memory actually go

Every run can report what it cost:

```bash
ovat run workflow.yml -i "..." --trace trace.json
```

This is a real one, for the RAG question above on an Intel AI PC (some fields
left out):

```json
{
  "engine": "native",
  "model": "Qwen3.5-4B-int4-ov",
  "turns": [
    {"latency_s": 5.867, "finish_reason": "tool_calls",
     "prompt_tokens": 401, "completion_tokens": 103,
     "tool_calls": [{"name": "search_docs", "duration_s": 0.017,
                     "result_chars": 2862,
                     "sources": ["examples/rag/docs/ovat-facts.md"]}]},
    {"latency_s": 6.586, "finish_reason": "stop",
     "prompt_tokens": 1252, "completion_tokens": 115, "tool_calls": []}
  ],
  "totals": {"turns": 2, "latency_s": 12.47, "prompt_tokens": 1653,
             "completion_tokens": 218, "tool_calls": 1,
             "undecoded_tool_call": false, "empty_answer": false,
             "truncated": false, "failed": false}
}
```

Per-turn latency, tokens, which tool ran and for how long, and the sources it
retrieved. `ovat telemetry` adds live CPU, RAM, NPU and KV cache numbers, and
power and GPU clock when Intel's Unified Telemetry tool is installed.

Two rules keep these numbers honest. **Unknown stays unknown**: a server that
reports no token counts gives you `null`, never `0`. And **a missing source says
why**: on macOS the Intel row reads *"Intel
Unified Telemetry does not run on macOS"* rather than showing zeros, because a
missing sensor and an idle one look identical in a graph.

OVAT itself has no OpenTelemetry exporter. If you want per-request
OpenTelemetry spans, the optional [plano](https://github.com/katanemo/plano)
gateway produces them. It runs in front of OVMS, outside OVAT. See
[`examples/plano/`](https://github.com/Lagmator22/ovat/tree/main/examples/plano).

---

## 11. Extending OVAT with your own tools

OVAT comes with thirteen built-in tools. There are three for
documents, audio and images, and ten for working on a project (list, read,
write and edit files, grep, shell, a todo list, asking you a question, fetching a
page and searching the web). OVAT speaks
[MCP](https://modelcontextprotocol.io) as a **client**, so any MCP server becomes
a tool:

```yaml
tools:
  - name: filesystem
    type: mcp_stdio
    command: ["npx", "-y", "@modelcontextprotocol/server-filesystem", "/docs"]
  - name: my_own_tool
    type: mcp_stdio
    command: ["python", "my_tool.py"]
```

OVAT launches the server, asks what tools it advertises, and hands them to the
agent exactly like built-ins. A server that is already running is reached with
`type: mcp_http` or `type: mcp_sse` and a `url:`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/tool-source-dark.svg">
  <img src="assets/diagrams/tool-source-light.svg" alt="A tool is either builtin, with its schema from SCHEMA and a function bound by the factory, or mcp_stdio, where MCPStdioServer launches the server, lists its tools and calls them. Both reach the agent loop in the same shape, so the loop cannot tell them apart.">
</picture>

An MCP server starts with only a few of your environment variables, so a
server you did not write cannot read every secret in your shell. If one needs
more, list them under `env:`, and `${VAR}` is filled in from your shell:

```yaml
  - name: my_api_tool
    type: mcp_stdio
    command: ["python", "my_api_tool.py"]
    env:
      API_TOKEN: ${MY_TOKEN}
```

It works the other way round too. `search_docs`, `transcribe` and
`describe_image` are MCP servers themselves, so
`python -m ovat.tools.transcribe` gives any MCP-aware agent OpenVINO Whisper.

---

## 12. What it is not

So you can tell early whether it fits what you need:

- **Not an inference engine.** OVMS does that. OVAT is the layer above.
- **Not a cloud product.** There is no hosted part and no API key, and OVAT
  itself sends nothing. OpenVINO has its own usage reporting, which
  `opt_in_out --opt_out` turns off.
- **Not a chat UI**, though it ships a terminal one. It is a toolkit for
  *building* things.
- **Not a public service.** It is a local developer tool with no user accounts.
  The optional A2A server, which lets other agents ask yours a question,
  listens on 127.0.0.1 by default, wants a bearer token even there, and exposes
  only the tools you list. It is off until you start it.

---

## 13. Try it

```bash
pip install ovat
ovat setup                   # install the model server, once per machine
ovat init workflow.yml
ovat doctor workflow.yml
```

If `doctor` shows no red row, `ovat serve workflow.yml` and then `ovat run` are
all that is left.

- **Repository**: <https://github.com/Lagmator22/ovat>
- **Interactive docs site**: <https://lagmator22.github.io/ovat-navigate/>, guided tour of the architecture, results and codebase
- **Workflow YAML reference**: [`docs/workflow_yaml_reference.md`](https://github.com/Lagmator22/ovat/blob/main/docs/workflow_yaml_reference.md), generated directly from the Pydantic schema
- **Architecture**: [`docs/ARCHITECTURE.md`](https://github.com/Lagmator22/ovat/blob/main/docs/ARCHITECTURE.md), how the parts fit together
- **Design decisions**: [`docs/DECISIONS.md`](https://github.com/Lagmator22/ovat/blob/main/docs/DECISIONS.md), why each part works the way it does
- **Examples**: [`examples/`](https://github.com/Lagmator22/ovat/tree/main/examples), runnable configs from minimal CPU setups to RAG, audio and vision, the agent TUI with subagents and A2A, and a coding agent
- **OpenVINO Model Server**: <https://docs.openvino.ai/2026/model-server/ovms_what_is_openvino_model_server.html>

OVAT is Apache-2.0 and built as
[Google Summer of Code 2026 project #18](https://github.com/openvinotoolkit/openvino/wiki/Project-ideas-for-2026#18-agentic-toolkit-for-ai-pc-with-openvino)
with the OpenVINO team. Issues and pull requests welcome.
