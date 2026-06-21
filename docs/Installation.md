# Installation

## Requirements

- Python 3.10 or higher
- pip or conda package manager

## Quick Install

### From source (recommended)

```bash
git clone https://github.com/Gaurav14cs17/FlashVision.git
cd FlashVision/FlashAgent
pip install -e ".[all,dev]"
```

### Using the setup script

```bash
bash setup_env.sh
```

This will create a conda environment (or venv), install all dependencies, and set up pre-commit hooks.

## Optional Dependencies

FlashAgent uses optional dependencies to keep the base install lightweight:

| Extra | Packages | Use Case |
|-------|----------|----------|
| `openai` | openai | OpenAI API access |
| `search` | duckduckgo-search | Web search tool |
| `vision` | Pillow, opencv-python | Image processing |
| `memory` | chromadb, sentence-transformers | Vector memory |
| `all` | All of the above | Full installation |
| `dev` | pytest, ruff, mypy, pre-commit | Development |

Install specific extras:

```bash
pip install -e ".[openai,search]"
```

## Environment Variables

Set your API keys:

```bash
export OPENAI_API_KEY="sk-..."
```

## Verify Installation

```bash
flashagent check
```

This will verify all dependencies are correctly installed.

## Docker

```bash
cd docker
docker compose up --build
```

See `docker/` directory for containerized deployment.
