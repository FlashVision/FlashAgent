"""FlashAgent CLI — command-line interface for agent operations."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path


def get_version() -> str:
    """Get the package version."""
    return "1.0.0"


def cmd_version(args: argparse.Namespace) -> None:
    """Print version information."""
    print(f"FlashAgent v{get_version()}")
    print("Production-grade Agentic AI Framework")
    print("https://github.com/Gaurav14cs17/FlashVision")


def cmd_settings(args: argparse.Namespace) -> None:
    """Display current settings and configuration."""
    from flashagent.registry import Registry
    Registry._register_defaults()

    print("=" * 50)
    print("  FlashAgent Settings")
    print("=" * 50)
    components = Registry.list_all()
    for category, items in components.items():
        print(f"\n  {category.replace('_', ' ').title()}:")
        for item in items:
            print(f"    - {item}")
    print()


def cmd_check(args: argparse.Namespace) -> None:
    """Check system dependencies and configuration."""
    print("FlashAgent System Check")
    print("-" * 40)

    checks = [
        ("Python >= 3.10", _check_python()),
        ("PyYAML", _check_import("yaml")),
        ("Pydantic", _check_import("pydantic")),
        ("httpx", _check_import("httpx")),
        ("torch", _check_import("torch")),
        ("transformers", _check_import("transformers")),
        ("numpy", _check_import("numpy")),
        ("openai (optional)", _check_import("openai")),
        ("duckduckgo-search (optional)", _check_import("duckduckgo_search")),
        ("chromadb (optional)", _check_import("chromadb")),
    ]

    all_ok = True
    for name, ok in checks:
        status = "OK" if ok else "MISSING"
        icon = "+" if ok else "-"
        print(f"  [{icon}] {name}: {status}")
        if not ok and "optional" not in name:
            all_ok = False

    print("-" * 40)
    if all_ok:
        print("All core dependencies satisfied.")
    else:
        print("Some core dependencies are missing. Run: pip install -e '.[all]'")


def cmd_run(args: argparse.Namespace) -> None:
    """Run an agent with a task from config or inline."""
    from flashagent.cfg.config import load_config
    from flashagent.core.agent import Agent
    from flashagent.llm.openai_llm import OpenAILLM
    from flashagent.registry import Registry

    Registry._register_defaults()

    if args.config:
        config = load_config(args.config)
        print(f"Loaded config: {args.config}")
    else:
        config = None

    task = args.task
    if not task:
        print("Error: --task is required.")
        sys.exit(1)

    llm = OpenAILLM(model=args.model or "gpt-4o")
    agent = Agent(name="CLI-Agent", llm=llm, max_iterations=args.max_steps or 10)

    print(f"Running agent on: {task}")
    print("-" * 40)
    result = asyncio.run(agent.run(task))
    print(f"\nResult:\n{result}")


def cmd_chat(args: argparse.Namespace) -> None:
    """Start an interactive chat session with an agent."""
    from flashagent.core.agent import Agent
    from flashagent.llm.openai_llm import OpenAILLM

    print("FlashAgent Interactive Chat")
    print("Type 'quit' or 'exit' to end the session.")
    print("-" * 40)

    llm = OpenAILLM(model=args.model or "gpt-4o")
    agent = Agent(name="Chat-Agent", llm=llm)

    while True:
        try:
            user_input = input("\nYou: ").strip()
            if user_input.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break
            if not user_input:
                continue

            response = asyncio.run(agent.chat(user_input))
            print(f"\nAgent: {response}")
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")


def cmd_benchmark(args: argparse.Namespace) -> None:
    """Run the benchmark suite."""
    from flashagent.analytics.benchmark import Benchmark
    from flashagent.core.agent import Agent
    from flashagent.tools.calculator import CalculatorTool

    print("FlashAgent Benchmark Suite")
    print("=" * 50)

    agent = Agent(name="Benchmark-Agent", tools=[CalculatorTool()])
    bench = Benchmark()
    bench.add_default_tasks()

    print(f"Running {len(bench.tasks)} tasks...")
    print("-" * 50)

    report = asyncio.run(bench.run(agent))

    print(f"\nResults:")
    print(f"  Total tasks:    {report.total_tasks}")
    print(f"  Completed:      {report.completed}")
    print(f"  Correct:        {report.correct}")
    print(f"  Accuracy:       {report.accuracy:.1%}")
    print(f"  Avg latency:    {report.avg_latency_ms:.0f}ms")
    print(f"\nBy category:")
    for cat, stats in report.by_category.items():
        print(f"  {cat}: {stats.get('correct', 0)}/{stats.get('total', 0)}")


def _check_python() -> bool:
    return sys.version_info >= (3, 10)


def _check_import(module: str) -> bool:
    try:
        __import__(module)
        return True
    except ImportError:
        return False


def main() -> None:
    """FlashAgent CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="flashagent",
        description="FlashAgent — Production-grade Agentic AI Framework",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # version
    subparsers.add_parser("version", help="Show version information")

    # settings
    subparsers.add_parser("settings", help="Show current settings")

    # check
    subparsers.add_parser("check", help="Check system dependencies")

    # run
    run_parser = subparsers.add_parser("run", help="Run an agent on a task")
    run_parser.add_argument("--task", "-t", type=str, help="Task to execute")
    run_parser.add_argument("--config", "-c", type=str, help="Config YAML file")
    run_parser.add_argument("--model", "-m", type=str, default="gpt-4o", help="LLM model")
    run_parser.add_argument("--max-steps", type=int, default=10, help="Max iterations")

    # chat
    chat_parser = subparsers.add_parser("chat", help="Interactive chat session")
    chat_parser.add_argument("--model", "-m", type=str, default="gpt-4o", help="LLM model")

    # benchmark
    subparsers.add_parser("benchmark", help="Run benchmark suite")

    args = parser.parse_args()

    commands = {
        "version": cmd_version,
        "settings": cmd_settings,
        "check": cmd_check,
        "run": cmd_run,
        "chat": cmd_chat,
        "benchmark": cmd_benchmark,
    }

    if args.command in commands:
        commands[args.command](args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
