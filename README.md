---

## Project Vision

OVAT (OpenVINO Agentic Toolkit for AIPC) aims to make local AI agent development accessible, practical and production-oriented.

Building an AI agent should not require every developer to repeatedly implement model clients, tool schemas, execution loops, conversation history, permission handling and integrations from scratch.

OVAT provides a unified foundation where developers can define an agent, configure its capabilities and run it locally through a simple YAML-based workflow.

### Our Mission

- **Local-first AI:** Run AI models directly on your own hardware.
- **Simplified development:** Replace repetitive agent boilerplate with declarative configuration.
- **Hardware acceleration:** Leverage Intel CPUs, GPUs and NPUs through OpenVINO.
- **Framework flexibility:** Support multiple agent execution engines through one configuration.
- **Developer control:** Keep tools, permissions, execution and configuration transparent.
- **Extensibility:** Connect external tools, MCP servers and other agents.

The goal is simple: make building local AI agents as straightforward as writing a configuration file.

---

## Core Capabilities

OVAT combines multiple components into a single agent development environment.

| Capability | Description |
| --- | --- |
| YAML-based workflows | Define models, tools, agents and configurations without writing repetitive setup code |
| Local inference | Execute supported models on local hardware |
| Tool calling | Allow models to interact with files, commands and external services through tools |
| Multiple engines | Switch between native, LangChain, LlamaIndex and OpenAI Agents SDK |
| Document intelligence | Search and retrieve information from indexed documents |
| Multimodal support | Work with supported image and audio workflows |
| MCP integration | Connect external Model Context Protocol servers |
| Multi-agent workflows | Delegate tasks to workflow, API and A2A subagents |
| Human approval | Review sensitive tool operations before execution |
| Interactive terminal UI | Monitor conversations, tools, agents and system resources |
| Telemetry | Inspect execution traces, tokens and hardware metrics |
| A2A communication | Expose workflows to compatible external agents |

---

## What Can You Build With OVAT?

OVAT is designed as a foundation for building different kinds of AI-powered applications.

Here are some examples of what developers can build using its existing capabilities.

### 1. Personal Knowledge Assistant

Build an assistant that searches your local documents and answers questions using retrieved information.

Possible applications:
- Personal notes assistant
- Research document assistant
- Technical documentation search
- Internal knowledge retrieval
- Project documentation assistant

### 2. AI Coding Assistant

Create a local coding agent that can inspect project files, search code, manage tasks and assist with development.

Possible applications:
- Codebase exploration
- Bug investigation
- Project documentation
- Code editing with approval
- Test execution
- Development assistance

### 3. Audio and Vision Assistant

Combine supported audio transcription and image understanding capabilities.

Possible applications:
- Audio transcription
- Image descriptions
- Visual document exploration
- Multimodal question answering

### 4. Multi-Agent Research System

Use subagents to distribute work across different workflows and compatible remote agents.

Possible applications:
- Research delegation
- Specialized documentation agents
- Local and remote agent collaboration
- A2A-connected workflows

### 5. Enterprise Knowledge Workflows

Use local document retrieval, configurable tools and approval-based execution to create controlled internal AI workflows.

Possible applications:
- Internal documentation assistant
- Technical support knowledge base
- Local research assistant
- Department-specific information retrieval

---

## Architecture & Engineering Principles

OVAT follows a modular architecture that separates configuration, model execution, tools and user interaction.

Its design is based on several principles.

**1. Configuration-driven development**

The workflow configuration defines the agent's model, execution engine, tools and behavior.

**2. Engine independence**

The same workflow can use different supported execution engines without rewriting its tools and application logic.

**3. Local-first execution**

Model inference is performed locally through the supported OpenVINO execution paths.

**4. Explicit tool permissions**

Tools that modify files, execute commands or access external services can require user approval.

**5. Modular extensibility**

Developers can extend workflows through built-in tools, MCP integrations, subagents and supported APIs.

**6. Observable execution**

Execution traces, tool calls, token usage and available hardware telemetry help developers understand what their agents are doing.

---

## Security & Privacy Model

Local AI execution is useful, but local inference alone does not guarantee that every operation remains local.

OVAT makes the distinction between local processing and external communication explicit.

### Security considerations

- Model inference can run locally.
- Tool permissions can require approval.
- File tools are restricted to the project folder.
- Shell execution is available but is not sandboxed.
- External web requests can send information outside the machine.
- MCP servers receive the environment variables explicitly passed to them.
- Remote A2A callers do not receive access to the local coding and web tools.
- A2A servers support bearer-token authentication and admission controls.
- Network-accessible OVMS deployments should use authentication.

### Recommended practices

1. Review workflow configurations before executing them.
2. Only trust project folders you control.
3. Review shell commands before approving execution.
4. Avoid placing API keys directly inside YAML files.
5. Use environment variables for sensitive credentials.
6. Avoid exposing local model servers without authentication.
7. Review external MCP and A2A integrations before connecting them.

**Important:** OVAT provides permission controls, but it does not claim to be a complete operating-system sandbox. Developers remain responsible for reviewing the tools and commands they authorize.

---

## Developer Experience

OVAT is designed to reduce the amount of repetitive infrastructure code required when building tool-calling agents.

Instead of manually implementing the same components in every project, developers can focus on the actual application.

| Traditional implementation | OVAT approach |
| --- | --- |
| Manually create model clients | Configure the model |
| Write tool schemas | Define tools in YAML |
| Implement the execution loop | Select an engine |
| Manage conversation history | Built-in engine handling |
| Implement approval handling | Configurable permissions |
| Build integrations separately | Built-in tools and MCP |
| Implement agent delegation | Configure subagents |
| Build a monitoring interface | Use telemetry and the TUI |

The objective is not to hide the underlying architecture. It is to make it easier to understand, configure and extend.

---

## Performance & Benchmarking Philosophy

Performance measurements should be reproducible, transparent and hardware-specific.

OVAT provides benchmarking and telemetry commands to help developers understand the behavior of their agent workflows.

### What can be measured?

- Model response behavior
- Input and output token usage
- Tool execution counts
- Execution duration
- CPU utilization
- Memory consumption
- Intel GPU and NPU metrics where supported
- Engine-to-engine comparisons

### Benchmarking principles

- Compare engines using the same questions and model configuration.
- Distinguish measured results from estimated values.
- Report missing measurements as unknown instead of assuming zero.
- Record hardware and software versions.
- Separate model-server memory from the agent process.
- Repeat tests when evaluating consistency.

Run:

```bash
ovat bench workflow.yml -i "Explain the project architecture"
```

For execution traces:

```bash
ovat run workflow.yml -i "Analyze my project" --trace trace.json
```

For live telemetry:

```bash
ovat telemetry
```

---

## Use Cases & Industry Applications

OVAT can serve as a foundation for local AI workflows across different domains.

| Industry | Potential application |
| --- | --- |
| Software development | Local coding and research assistants |
| Education | Study and documentation assistants |
| Healthcare | Internal document retrieval workflows |
| Research | Knowledge discovery and literature organization |
| Enterprise | Internal knowledge assistants |
| IT operations | Technical documentation and troubleshooting assistants |
| Productivity | Personal document and note assistants |
| AI development | Multi-agent experimentation and prototyping |

These are potential application areas, not prebuilt or certified industry solutions. Actual deployments require application-specific development, testing and security reviews.

---

## Frequently Asked Questions

### Does OVAT require an API key?

No API key is required for the local model execution path described in this README. External API subagents and services may require their own credentials.

### Does OVAT work without an internet connection?

OVAT supports local execution and documented manual installation paths. Initial installation and model downloads normally require internet access unless the required dependencies and model files are already available locally.

### Can I use OVAT without an Intel GPU?

Yes. The CPU execution path is supported. GPU and NPU availability depends on the operating system, hardware and drivers.

### Can I change the agent framework?

Yes. Select a different supported value for `agent.type` without rewriting the workflow's tools and prompt.

### Can OVAT search my local documents?

Yes. Configure RAG, create an index and use the built-in `search_docs` tool.

### Can I build multiple agents?

Yes. OVAT supports workflow, API and A2A subagents through its delegation functionality.

### Does OVAT send my documents to the cloud?

OVAT's local inference and document-search paths are designed for local execution. However, external tools, API subagents, MCP servers and A2A integrations can transmit information depending on their configuration.

### Can I extend OVAT?

Yes. You can use built-in tools, MCP servers, subagents and supported framework integrations.

---

## Contributing

Contributions are welcome from developers interested in local AI, OpenVINO, agent frameworks and developer tooling.

Areas where contributions can be valuable:

- New built-in tools
- Model compatibility improvements
- Agent engine integrations
- MCP integrations
- Documentation improvements
- Performance optimizations
- Testing and bug fixes
- Cross-platform compatibility
- TUI improvements

### Development workflow

```bash
git clone https://github.com/Lagmator22/ovat.git
cd ovat

python -m venv .venv
pip install -e ".[dev]"

pytest -q
```

### Contribution guidelines

- Keep changes modular and maintainable.
- Add tests for new functionality.
- Update documentation when behavior changes.
- Preserve compatibility across supported execution paths.
- Include reproducible steps when reporting bugs.
- Clearly document platform-specific limitations.

For project-specific development rules, see `AGENTS.md`.

---

## Acknowledgements

OVAT builds on the work of the open-source ecosystem.

Special thanks to the communities and projects behind:

- OpenVINO
- OpenVINO Model Server
- Hugging Face
- LangChain
- LlamaIndex
- OpenAI Agents SDK
- Model Context Protocol
- Python
- Textual

Their work makes it possible to build a flexible local AI agent development environment.

---

## License

OVAT is distributed under the Apache License 2.0.

You can use, modify and distribute the project under the terms of the license.

See the [LICENSE](LICENSE) file for complete details.

