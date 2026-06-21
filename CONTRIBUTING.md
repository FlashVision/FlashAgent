# Contributing to FlashAgent

Thank you for your interest in contributing to FlashAgent! This guide will help you get started.

## Development Setup

1. Fork and clone the repository
2. Install development dependencies:
   ```bash
   pip install -e ".[all,dev]"
   pre-commit install
   ```

## Code Standards

- **Python 3.10+** with type annotations
- **Ruff** for linting and formatting
- **MyPy** for type checking
- **Pytest** for testing

## Pull Request Process

1. Create a feature branch from `main`
2. Write tests for new functionality
3. Ensure all tests pass: `pytest tests/`
4. Run linting: `ruff check flashagent/`
5. Submit a PR with a clear description

## Adding New Tools

1. Create a new file in `flashagent/tools/`
2. Extend `BaseTool` with `name`, `description`, `parameters`, and `execute()`
3. Register in `flashagent/tools/__init__.py`
4. Add tests in `tests/test_tools.py`

## Adding New Planners

1. Create a new file in `flashagent/planning/`
2. Extend `BasePlanner` with `plan()` and `replan()` methods
3. Register in the planning module `__init__.py`

## Commit Messages

Use conventional commits:
- `feat:` New features
- `fix:` Bug fixes
- `docs:` Documentation changes
- `test:` Test additions
- `refactor:` Code restructuring

## Code of Conduct

Be respectful, constructive, and inclusive. We're all here to build great software.
