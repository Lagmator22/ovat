# The agent TUI, screen by screen

`ovat agent` is a terminal app for working with an agent: you type, it
answers, and everything it does is shown on the screen. This page walks
through the screens, using one run on an Intel AI PC (Qwen3.5-4B on the GPU,
OVMS 2026.4.1). The commands to try the same thing are in
[`examples/agent/`](../examples/agent/).

```bash
pip install "ovat[all]"
ovat serve workflow.yml          # the model server, in its own terminal
ovat agent workflow.yml          # the agent TUI
```

## Use it in any project

Keep one workflow as your own default, once:

```bash
ovat agent path/to/workflow.yml --default
```

Then `cd` to any project and type `ovat`. The agent works on the files of that
folder. A `workflow.yml` in the project itself comes first, when you trust the
folder. `examples/coding/workflow.yml` is a good default for code.

## Start

The banner says which model runs on which device, how many tools and
subagents the workflow has, and which engine drives it. The bar at the bottom
shows live CPU, GPU, NPU and RAM, how big the conversation is in tokens (`~`
means an estimate, after `/compact` or `/resume`), and `a2a serving` when this
agent is offered to others. Type `/` to open the command menu.

<p align="center">
<img src="assets/screens/agent-tui/hero-agent-start.png" width="860px" alt="The OVAT agent TUI right after start on an Intel AI PC: the banner says OVAT v1.6.0, Qwen3.5-4B-int4-ov on GPU, native engine, 1 tool and 3 subagents. A warning says the folder is not trusted yet and names /trust. The slash menu is open, and the bar shows live CPU, GPU, NPU and RAM.">
</p>


The yellow lines say that this folder is not trusted yet. Loading a workflow
can start the tools it lists, and a cloned repository should not get to do that
on its own. So `ovat` loads the `workflow.yml` of a folder only after you trust
the folder: run `/trust`, start with `ovat agent --trust`, or name the file
yourself (`ovat agent workflow.yml`). `ovat init` trusts the folder it writes
into. The list is in `~/.ovat/trusted.json`, never in the project.

Behind the screen are three layers, and every tool call passes one wrapper:

<p align="center">
<img src="assets/diagrams/agent-tui.svg" width="860px" alt="You type in the terminal client. It sends a JSON-RPC request to OVAT's app server, which starts a turn on AgentSession. AgentSession runs the chosen engine on a worker thread; the engine asks the model on OVMS, and every tool call goes through one wrapper that reports events. The events travel back up the same layers and the client draws them.">
</p>

`/help` lists every key and every command:

<p align="center">
<img src="assets/screens/agent-tui/agent-help.png" width="860px" alt="The /help output: the keys (Enter, Ctrl+J, Esc, Esc Esc to rewind, Ctrl+O, Ctrl+R for voice, Shift+Tab, Ctrl+C) and every slash command from /agents to /yolo.">
</p>


## Subagents

A workflow can name subagents, and the main agent gets one tool, `delegate`,
to hand a whole task to one of them. You can also send a task straight to one
with `/ask <name> <task>` or `@name`. A subagent is one of three kinds:
another OVAT workflow (here `researcher`), an agent reached over A2A (here
`team_docs`), or a model behind an OpenAI-compatible API (`cloud`,
`local_api`).

<p align="center">
<img src="assets/diagrams/subagents.svg" width="860px" alt="The main agent gets one tool, delegate(agent, task). A subagent is another OVAT workflow in this process, a model behind an OpenAI-compatible API, or an agent reached over A2A. Answers come back framed as information. Progress is reported as events and shown in the /agents table.">
</p>

<p align="center">
<img src="assets/screens/agent-tui/agent-subagent-answers.png" width="860px" alt="Two answers in the agent TUI. The team_docs subagent, reached over A2A, answers that OVAT targets a peak resident set of under 8 GB. The researcher subagent, a workflow, gives the same answer with its source file ovat-facts.md. The list under the prompt shows each subagent and its token count.">
</p>


Each task starts a fresh subagent: it sees the task, not this chat and not
its earlier tasks. The list under the prompt shows them, newest first. Press
`Down` on an empty prompt to move into it, `Enter` to open one read-only and
watch it work, and `s` to stop one. A `type: a2a` tool is listed the same way.

<p align="center">
<img src="assets/screens/agent-tui/agent-researcher-window.png" width="860px" alt="The read-only view of the researcher subagent: its question, the searched files, its cited answer and the note that it is ready for a new instruction. The title line says Viewing Researcher, read-only, Esc to return.">
</p>


`/agents` is the live table of every call: its kind, status, how long it took
and how many tokens it used. `x` cancels one child while the parent carries
on, and `r` refreshes.

<p align="center">
<img src="assets/screens/agent-tui/hero-agent-agents-table.png" width="860px" alt="The /agents screen: the A2A server is serving, four configured subagents, and a table with the team_docs call finished ok in 12.51 seconds with 1663 tokens.">
</p>


## While it works

- What you type while the agent works waits in line. Each prompt gets its own
  turn, in order. `Ctrl+Enter` hands the oldest one to the running answer
  (native engine).
- Slash commands and `!` commands wait in line too, and what you type after
  one runs after it. `/tools`, `/status` and other read-only ones run at once.
- `Esc` stops the answer at once. The prompts still waiting are held until you
  press `Enter`.
- `PageUp` and `PageDown` page the conversation; `Ctrl+Home` and `Ctrl+End` go
  to its top and bottom. When you have scrolled up, a line over the prompt
  leads back down: click it or press `Ctrl+End`.
- `/btw <question>` asks something on the side, even while the agent works. It
  knows the conversation, the agent never sees it, and it is not saved. `/btw`
  alone opens the panel again.
- `Ctrl+F` or `/find <text>` searches the whole conversation, also what is no
  longer on screen. The arrows pick a match and `Enter` jumps to it.
- `Esc Esc` on an empty prompt opens rewind. The left arrow picks an older
  message, `Esc` closes it.

## Sessions and shortcuts

- Conversations are saved. `ovat agent --continue` opens the last one, and
  `--resume <id>` or `/resume` any other. `/branch` makes a copy to try
  something in, and `/compact` summarizes a long one.
- `!cmd` runs a shell command, `/todo` shows the task list, `/theme` changes the
  look and `/mcp` lists the MCP servers.
- Set `agent.project_context: true` and the project's `AGENTS.md` or `OVAT.md`
  is added to the prompt.

## Long tasks

A task on a real project reads many files, and the conversation fills up. OVAT
makes room by itself before that happens. Old tool output goes first, because a
file can be read again. If that is not enough, the model writes a summary of
the older part, and a line in the chat says so. Your request and the newest
steps stay as they are. This works on the `native` engine.

OVAT uses at most 60,000 tokens on its own, which suits a 32 GB machine. If your
model runs on a big server, say how much it can read, and OVAT uses it:

```yaml
model:
  ovms_url: http://your-server:8000/v1   # any OpenAI-compatible server
  context_window: 262144                 # tokens
  max_tokens: 16384                      # one reply; room for a long file
```

A reply that reaches `max_tokens` is not lost. The agent goes on where it
stopped, and a file that is too long for one reply is written in parts.

## Pictures, PDFs and voice

- Drag files or a folder onto the prompt, or type `@` and a name. Pictures,
  PDFs, Jupyter notebooks and text files work, from any folder. OVAT says which
  files it could not read.
- A model with vision (Gemma 4, Qwen3.5) gets the picture itself, on the native
  engine. One without vision is told that it cannot see it, so it does not make
  something up.
- The model looks at the newest 20 pictures. Big photos are made smaller first.
- The text of PDFs and text files goes into the question page by page. There is
  one room for all of them, about 80 000 characters. When they need more, each
  gives its first page, then the pages that share the most words with your
  question, and OVAT says so. The first four pages of a scan go as pictures. To
  search everything, put the files in a folder and run `ovat index`.
- Over SSH a dragged file is on your own computer, not where OVAT runs. OVAT
  says so; copy it over first.
- `/voice`, then `Ctrl+R`, dictates with a local Whisper. It listens until you
  press `Ctrl+R` again or 10 seconds pass without speech; `Esc` cancels. The
  model comes from the workflow's `transcribe` tool or `OVAT_WHISPER_MODEL`; with
  neither, OVAT takes the best Whisper it finds in `models` or `~/models`.
- Voice uses the microphone of the machine OVAT runs on, so over SSH there is none. Run OVAT on your own
  computer and let it use the AI PC's model server instead:
  `ssh -L 8000:127.0.0.1:8000 <your AI PC>`.

## Agent2Agent (A2A)

`/serve` offers the open workflow to other agents over A2A. It starts
`ovat a2a serve` for that workflow in the background, prints the address and
the card URL, and says which tools are exposed. Here `delegate` is not
exposed: a remote caller cannot make your agent hand its work on to a third
one. The token is generated for the project and kept in your own folder, not
in the project. The model server must already be running.

<p align="center">
<img src="assets/diagrams/a2a-flow.svg" width="860px" alt="A caller sends a message. The server checks the host, the body size and the bearer token, then admission limits, then gives each caller and conversation its own agent. A run takes the conversation lock and then the one-model gate, runs only the exposed tools, and the answer comes back as a task update.">
</p>

<p align="center">
<img src="assets/screens/agent-tui/hero-agent-serve-and-a2a-answer.png" width="860px" alt="After /serve the A2A server listens on 127.0.0.1 port 9100, the TUI asks it a question through the team_docs subagent and gets an answer, and the bar shows a2a serving.">
</p>


The same server can run on its own from a second terminal:

<p align="center">
<img src="assets/screens/agent-tui/a2a-serve-cli.png" width="860px" alt="ovat a2a serve examples/rag/workflow.yml --port 9100: the A2A agent rag is listening on 127.0.0.1 port 9100 for this machine only, with its card address, the token note, the engine and model, the exposed tool search_docs and the audit log path.">
</p>


## Approvals

Anything that leaves the agent, writes a file or runs a command asks first.
The panel says what would happen and where the data would go. MCP servers over
stdio, and MCP or A2A servers on localhost, are allowed by default; give them
`permission: ask` to be asked. "Always allow" is kept in
`~/.ovat/permissions.json`, one entry per project. Every tool call takes the
same path:

<p align="center">
<img src="assets/diagrams/approval-flow.svg" width="860px" alt="The model asks for a tool. One wrapper, events.observed, checks the permission of that tool or subagent. Allow runs it. Ask opens an approval panel with once, session, always and deny when someone is there to answer, and counts as no when nobody is. Deny sends the model a plain sentence.">
</p>

<p align="center">
<img src="assets/screens/agent-tui/agent-approval-local-api.png" width="860px" alt="The approval panel for the local_api subagent: it sends the task to http://localhost:8000/v3 and offers Allow once, Allow for the remainder of the session, Always allow this tool in this project, and Deny.">
</p>


After "Allow once" the model behind the API answers:

<p align="center">
<img src="assets/screens/agent-tui/agent-local-api-pong.png" width="860px" alt="@local_api Say PONG: the subagent answers PONG in 20 tokens.">
</p>


A model that thinks by default (Qwen3 and Qwen3.5 behind OVMS) can spend all
of a small token limit on its reasoning. Set `enable_thinking: false` on the
subagent's `api:` block to turn that off for the call.

`Shift+Tab` switches to auto-approve for the session (the prompt line turns
red); press it again to go back.

<p align="center">
<img src="assets/screens/agent-tui/agent-branch-auto-approve.png" width="860px" alt="After /branch, the TUI says the conversation was branched to a new session and how to resume it with ovat agent --resume. The prompt line is red and reads auto-approve.">
</p>


## See what happened

`/tools` lists the tools and their permission, `/status` all tokens used since the start, and
`/trace` the turns of the last answer: how long each took, how many tokens went
in and out, and which tool ran. In this run the model searched the notes twice
and then handed the question to a subagent, which took 53 of the 82 seconds.

<p align="center">
<img src="assets/screens/agent-tui/agent-trace-and-model-picker.png" width="860px" alt="The /tools table with search_docs and delegate, the /status token totals, and the /trace of the last answer, with the /model picker open at the bottom.">
</p>


`/thinking` sets the thinking level for the session:

<p align="center">
<img src="assets/screens/agent-tui/agent-thinking-picker.png" width="860px" alt="The Select Thinking Level picker with Off and High.">
</p>


## Settings

`/config` shows every setting, grouped as popular and advanced, with the
permission of each tool and subagent. Pick a row to edit it. The side panel
says where the value is set (the workflow, or the default), and Ctrl+S saves
the change into `workflow.yml` with your comments kept.

<p align="center">
<img src="assets/screens/agent-tui/hero-agent-config-settings.png" width="860px" alt="The /config settings screen: active model, device, engine, enable_thinking and theme, then temperature, max_tokens, request_timeout, max_iterations, the system prompt and the permission of each tool and subagent.">
</p>


The system prompt opens in a text box. The device is one of CPU, GPU or NPU,
and the engine is one of the four OVAT supports:

<p align="center">
<img src="assets/screens/agent-tui/agent-config-system-prompt.png" width="420px" alt="Editing the system prompt in the settings screen, with the side panel showing where it is set and Ctrl+S to save.">
<img src="assets/screens/agent-tui/agent-config-device.png" width="420px" alt="The device picker in the settings screen: CPU, GPU or NPU, with the workflow value GPU and the default CPU.">
<img src="assets/screens/agent-tui/agent-config-engine.png" width="420px" alt="The engine picker in the settings screen: native, react, llamaindex or openai-agents.">
</p>


## Telemetry

`/telemetry` opens the live numbers: NPU use, KV cache, Intel package power,
CPU and RAM, and the numbers of the last agent answer. Here the model is
answering, so power and CPU load are up:

<p align="center">
<img src="assets/screens/agent-tui/hero-agent-telemetry-load.png" width="860px" alt="The /telemetry screen while a model answers: cards for NPU, KV cache, power 23.5 W, CPU and RAM, and a table with the Intel package and GPU power rows and per-core CPU load.">
</p>


After a run, the same page includes the agent's own numbers: tokens in and
out, turns, tool calls and the latency of the last answer.

<p align="center">
<img src="assets/screens/agent-tui/agent-telemetry-agent.png" width="860px" alt="The /telemetry screen after an answer, with the agent rows: completion tokens, prompt tokens, latency, turns and tool calls, next to the OVMS, NPU and Intel rows.">
</p>


## Health checks

`/doctor` runs the same checks as `ovat doctor` and prints them in the
conversation:

<p align="center">
<img src="assets/screens/agent-tui/agent-doctor.png" width="860px" alt="The /doctor output inside the agent TUI: twelve checks ok, from Python and the framework engines to the OpenVINO devices CPU, GPU and NPU, OVMS serving and OVMS reachable.">
</p>


From a plain terminal, `ovat doctor workflow.yml` shows the same table:

<p align="center">
<img src="assets/screens/agent-tui/cli-doctor.png" width="860px" alt="ovat doctor demo-agent.yml: twelve checks ok and All clear.">
</p>

