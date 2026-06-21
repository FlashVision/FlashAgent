# FlashAgent Documentation

Welcome to the FlashAgent documentation. FlashAgent is a production-grade framework for building AI agents with multi-agent orchestration, tool-calling, memory, and planning capabilities.

## What is FlashAgent?

FlashAgent provides the building blocks for creating intelligent AI agents that can:

- **Reason** about complex tasks using planning strategies (ReAct, CoT, ToT)
- **Act** on the world through extensible tools (search, code execution, vision)
- **Remember** past interactions and experiences (short-term, long-term, episodic)
- **Collaborate** with other agents in multi-agent teams (crews, graphs, delegation)

## Getting Started

1. [Installation](Installation.md) — Set up your environment
2. [Quick Start](Quick-Start.md) — Build your first agent in 5 minutes
3. [Agents](Agents.md) — Understand agent architecture
4. [Tools](Tools.md) — Learn about available tools
5. [Memory](Memory.md) — Configure memory systems
6. [Multi-Agent](Multi-Agent.md) — Orchestrate agent teams

## Design Principles

- **Modular**: Each component (LLM, tools, memory, planning) is independently swappable
- **Production-ready**: Type-safe, tested, and battle-hardened
- **Extensible**: Easy to add custom tools, planners, and orchestration patterns
- **Observable**: Built-in metrics, callbacks, and benchmarking
- **LLM-agnostic**: Works with OpenAI, HuggingFace, or any OpenAI-compatible API

## Part of FlashVision

FlashAgent is part of the [FlashVision](https://github.com/Gaurav14cs17/FlashVision) ecosystem, which includes modules for detection, segmentation, VLMs, diffusion, and more.
