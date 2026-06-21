# Changelog

All notable changes to FlashAgent will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-06-21

### Added

- Core Agent class with observe-think-act execution loop
- Message and Conversation types for structured communication
- Agent state management with lifecycle tracking
- LLM providers: OpenAI, HuggingFace, Router with fallback
- Tools: Calculator, Web Search, Code Executor, File I/O, Vision
- Memory systems: Short-term (buffer), Long-term (vector), Episodic
- Planning strategies: ReAct, Chain-of-Thought, Tree-of-Thought
- Multi-agent orchestration: Crew, Graph workflows, Delegation, Consensus
- Pre-built solutions: ResearchAgent, CodingAgent, VisionAgent
- Benchmarking framework with performance metrics
- CLI with version, check, run, chat, benchmark commands
- Registry system for component management
- Comprehensive test suite
- Docker support
- CI/CD with GitHub Actions
- Full documentation

### Architecture

- Modular design with swappable components
- Pydantic-based configuration and data models
- Async-first architecture for concurrent operations
- Extensible tool and planner interfaces
