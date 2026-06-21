"""Example: Benchmark agents to measure performance."""

import asyncio

from flashagent import Agent, Benchmark
from flashagent.llm import OpenAILLM
from flashagent.tools import CalculatorTool, WebSearchTool
from flashagent.analytics.metrics import AgentMetrics


async def main():
    # Set up agents to benchmark
    llm = OpenAILLM(model="gpt-4o", temperature=0.3)

    agent_basic = Agent(
        name="BasicAgent",
        llm=llm,
        tools=[CalculatorTool()],
        max_iterations=5,
    )

    agent_full = Agent(
        name="FullAgent",
        llm=llm,
        tools=[CalculatorTool(), WebSearchTool()],
        max_iterations=10,
    )

    # Run benchmark
    print("=" * 60)
    print("  FlashAgent Benchmark Suite")
    print("=" * 60)

    bench = Benchmark(name="Agent Comparison")
    bench.add_default_tasks()

    # Add custom tasks
    bench.add_task("custom_1", "What is 2^10?", "math", "1024")
    bench.add_task("custom_2", "Solve: 3x + 7 = 22. What is x?", "math", "5")

    # Benchmark basic agent
    print(f"\nBenchmarking: {agent_basic.name}")
    print("-" * 40)
    report_basic = await bench.run(agent_basic)
    _print_report(report_basic)

    # Benchmark full agent
    print(f"\nBenchmarking: {agent_full.name}")
    print("-" * 40)
    report_full = await bench.run(agent_full)
    _print_report(report_full)

    # Comparison
    print("\n" + "=" * 60)
    print("  Comparison")
    print("=" * 60)
    print(f"  {'Metric':<20} {'BasicAgent':<15} {'FullAgent':<15}")
    print(f"  {'Accuracy':<20} {report_basic.accuracy:<15.1%} {report_full.accuracy:<15.1%}")
    print(f"  {'Avg Latency':<20} {report_basic.avg_latency_ms:<15.0f} {report_full.avg_latency_ms:<15.0f}")


def _print_report(report):
    print(f"  Tasks:    {report.total_tasks}")
    print(f"  Correct:  {report.correct}/{report.completed}")
    print(f"  Accuracy: {report.accuracy:.1%}")
    print(f"  Latency:  {report.avg_latency_ms:.0f}ms avg")
    if report.by_category:
        print(f"  Categories:")
        for cat, stats in report.by_category.items():
            print(f"    {cat}: {stats.get('correct', 0)}/{stats.get('total', 0)}")


if __name__ == "__main__":
    asyncio.run(main())
