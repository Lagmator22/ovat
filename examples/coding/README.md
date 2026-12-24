# Coding agent: work on your own project

`ovat agent` with file, search, shell and web tools. It reads, searches,
edits and tests the code in the folder you start it from. Nothing leaves the
machine unless you allow a web tool.

## What you need

| | |
| --- | --- |
| Model | `OpenVINO/gemma-4-E4B-it-int4-ov`, a 7.1 GB download |
| Memory | about 7 GB for the model server |
| Server | OVMS on Windows or Linux. macOS has no OVMS |
| Install | `pip install "ovat[tui]"` |

On a 32 GB Core Ultra AI PC it ran a failing test suite, found both bugs,
fixed them and ran the tests again in about two minutes. Small models still
miss things: asked to add a method and a test for it, it added the method,
said it had written no test, and stopped. Read the diff before you allow it.

For another model change `model.name`, `model.source_model` and
`model.tool_parser` in `workflow.yml` and keep the rest.

## Run it

Start from the project you want to work on:

```bash
cd path/to/your/project
ovat serve path/to/ovat/examples/coding/workflow.yml     # start OVMS
ovat agent path/to/ovat/examples/coding/workflow.yml     # the agent TUI
```

The first `serve` downloads the model. Watch `ovms.log` if it looks stuck.

## What asks first

| Tool | Default |
| --- | --- |
| `list_files`, `read_file`, `grep`, `todo`, `ask_user` | runs |
| `write_file`, `edit`, `shell`, `web_fetch`, `web_search` | asks you first |

Each question offers once, for the session, or always. "Always" is saved in
`~/.ovat/permissions.json` for this project, not in the project folder. `Shift+Tab`
approves everything for the session. `ovat run` has nobody to ask, so the
tools that ask do not run there.

File tools stay inside the folder you started from. `shell` runs from that
folder but is not fenced in, so read each command before you allow it.

## Things to try

| Type | What happens |
| --- | --- |
| `Find where the config is loaded and explain it` | `grep` and `read_file` run, no questions |
| `Rename the helper foo to bar and run the tests` | an `edit` card with a diff asks first, then `shell` asks |
| `/todo` | the plan the agent is following |
| `Esc Esc` | go back to an earlier message |
| `ovat agent --continue` | pick up the last session in this folder |

`web_search` needs a provider. The comments in `workflow.yml` show how to
turn one on.
