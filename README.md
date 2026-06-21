<p align="center">
  <img src="assets/.gitkeep" width="0" height="0"/>
  <h1 align="center">⚡ FlashAgent</h1>
  <p align="center">Production-grade Agentic AI Framework — Multi-Agent Orchestration, Tool-Calling, Memory & Planning</p>
</p>

<p align="center">
  <a href="https://github.com/Gaurav14cs17/FlashVision/actions"><img src="https://img.shields.io/github/actions/workflow/status/Gaurav14cs17/FlashVision/ci.yml?style=flat-square&label=CI" alt="CI"></a>
  <a href="https://pypi.org/project/flashagent/"><img src="https://img.shields.io/pypi/v/flashagent?style=flat-square&color=blue" alt="PyPI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" alt="License"></a>
  <a href="https://github.com/Gaurav14cs17/FlashVision/stargazers"><img src="https://img.shields.io/github/stars/Gaurav14cs17/FlashVision?style=flat-square" alt="Stars"></a>
</p>

---

## Overview

**FlashAgent** is a modular, production-ready framework for building AI agents that reason, plan, use tools, and collaborate. Part of the [FlashVision](https://github.com/Gaurav14cs17/FlashVision) ecosystem.

### Key Features

| Feature | Description |
|---------|-------------|
| **Observe-Think-Act Loop** | Core agent loop with structured reasoning |
| **Tool Calling** | Extensible tool system with web search, code execution, vision, file I/O |
| **Memory Systems** | Short-term, long-term (vector), and episodic memory |
| **Planning Strategies** | ReAct, Chain-of-Thought, Tree-of-Thought |
| **Multi-Agent Orchestration** | Crew-based teams, graph workflows, delegation, consensus |
| **LLM Flexibility** | OpenAI, HuggingFace local models, routing & fallback |
| **Pre-built Agents** | Research, Coding, and Vision agents ready to use |
| **Benchmarking** | Built-in evaluation and performance metrics |

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      FlashAgent                          │
├─────────┬──────────┬──────────┬──────────┬─────────────┤
│  Core   │  Tools   │  Memory  │ Planning │Orchestration│
│         │          │          │          │             │
│ Agent   │ Search   │ Short    │ ReAct    │ Crew        │
│ Message │ Code     │ Long     │ CoT      │ Graph       │
│ State   │ File     │ Episodic │ ToT      │ Delegation  │
│ Loop    │ Vision   │ Embed    │          │ Consensus   │
│         │ Calc     │          │          │             │
├─────────┴──────────┴──────────┴──────────┴─────────────┤
│                    LLM Providers                         │
│            OpenAI  │  HuggingFace  │  Router            │
└─────────────────────────────────────────────────────────┘
```

---

## Installation

### From source (recommended for development)

```bash
git clone https://github.com/Gaurav14cs17/FlashVision.git
cd FlashVision/FlashAgent
pip install -e ".[all,dev]"
```

### Quick setup with script

```bash
bash setup_env.sh
```

### Minimal install

```bash
pip install -e .
```

### With optional dependencies

```bash
pip install -e ".[openai]"      # OpenAI support
pip install -e ".[search]"      # Web search
pip install -e ".[vision]"      # Vision/OCR
pip install -e ".[memory]"      # Vector memory (ChromaDB)
pip install -e ".[all]"         # Everything
```

---

## Quick Start

### Single Agent with Tools

```python
import asyncio
from flashagent import Agent, ReActPlanner
from flashagent.llm import OpenAILLM
from flashagent.tools import CalculatorTool, WebSearchTool

async def main():
    agent = Agent(
        name="Assistant",
        llm=OpenAILLM(model="gpt-4o"),
        tools=[CalculatorTool(), WebSearchTool()],
        planner=ReActPlanner(),
        max_iterations=10,
    )
    result = await agent.run("What is 15% of the US GDP?")
    print(result)

asyncio.run(main())
```

### Multi-Agent Crew

```python
from flashagent import Agent, Crew
from flashagent.llm import OpenAILLM

llm = OpenAILLM(model="gpt-4o")

crew = Crew(mode="hierarchical")
crew.add_agent(Agent(name="Manager", llm=llm), role="coordinator")
crew.add_agent(Agent(name="Researcher", llm=llm), role="worker")
crew.add_agent(Agent(name="Writer", llm=llm), role="worker")

result = asyncio.run(crew.run("Write a report on AI trends in 2026"))
```

### CLI Usage

```bash
flashagent version
flashagent check
flashagent run --task "Calculate 42 * 17" --model gpt-4o
flashagent chat --model gpt-4o
flashagent benchmark
```

---

## Documentation

| Page | Description |
|------|-------------|
| [Installation](docs/Installation.md) | Setup guide |
| [Quick Start](docs/Quick-Start.md) | Get running in 5 minutes |
| [Agents](docs/Agents.md) | Agent architecture deep-dive |
| [Tools](docs/Tools.md) | Built-in tools & custom tools |
| [Memory](docs/Memory.md) | Memory systems explained |
| [Multi-Agent](docs/Multi-Agent.md) | Orchestration patterns |
| [FAQ](docs/FAQ.md) | Common questions |

---

## Project Structure

```
FlashAgent/
├── flashagent/          # Core package
│   ├── core/            # Agent, Message, State, Loop
│   ├── llm/             # LLM providers (OpenAI, HF, Router)
│   ├── tools/           # Tool implementations
│   ├── memory/          # Memory systems
│   ├── planning/        # Planning strategies
│   ├── orchestration/   # Multi-agent coordination
│   ├── solutions/       # Pre-built agent solutions
│   ├── analytics/       # Benchmarking & metrics
│   └── utils/           # Utilities
├── configs/             # YAML configurations
├── examples/            # Usage examples
├── tests/               # Test suite
└── docs/                # Documentation
```

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines. We welcome contributions!

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## Citation

```bibtex
@software{flashagent2026,
  title={FlashAgent: Production-grade Agentic AI Framework},
  author={Gaurav14cs17},
  year={2026},
  url={https://github.com/Gaurav14cs17/FlashVision/tree/main/FlashAgent}
}
```
