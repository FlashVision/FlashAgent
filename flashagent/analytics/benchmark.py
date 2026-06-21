"""Agent benchmarking framework for evaluating performance."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class BenchmarkTask(BaseModel):
    """A single benchmark task."""

    id: str
    category: str
    question: str
    expected_answer: str = ""
    difficulty: str = "medium"
    metadata: dict[str, Any] = Field(default_factory=dict)


class BenchmarkResult(BaseModel):
    """Result from running a single benchmark task."""

    task_id: str
    agent_name: str
    output: str
    correct: bool = False
    latency_ms: float = 0.0
    num_steps: int = 0
    num_tool_calls: int = 0
    error: str = ""


class BenchmarkReport(BaseModel):
    """Aggregate benchmark report."""

    name: str
    total_tasks: int
    completed: int = 0
    correct: int = 0
    accuracy: float = 0.0
    avg_latency_ms: float = 0.0
    avg_steps: float = 0.0
    results: list[BenchmarkResult] = Field(default_factory=list)
    by_category: dict[str, dict[str, Any]] = Field(default_factory=dict)


class Benchmark:
    """Benchmark suite for evaluating agent performance.

    Measures:
      - Task completion rate
      - Accuracy (if ground truth available)
      - Latency / time-to-completion
      - Efficiency (steps taken)
      - Tool usage patterns
    """

    def __init__(self, name: str = "FlashAgent Benchmark"):
        self.name = name
        self.tasks: list[BenchmarkTask] = []
        self.results: list[BenchmarkResult] = []

    def add_task(self, task_id: str, question: str, category: str = "general",
                 expected_answer: str = "", difficulty: str = "medium") -> None:
        """Add a benchmark task."""
        self.tasks.append(BenchmarkTask(
            id=task_id, category=category, question=question,
            expected_answer=expected_answer, difficulty=difficulty,
        ))

    def add_default_tasks(self) -> None:
        """Load default benchmark tasks."""
        defaults = [
            ("math_1", "What is 15 * 23 + 7?", "math", "352"),
            ("math_2", "What is the square root of 144?", "math", "12"),
            ("search_1", "What is the capital of France?", "knowledge", "Paris"),
            ("search_2", "Who wrote Romeo and Juliet?", "knowledge", "William Shakespeare"),
            ("reasoning_1", "If all cats are animals and some animals are pets, can we conclude all cats are pets?", "reasoning", "No"),
            ("code_1", "Write a Python function that reverses a string.", "coding", ""),
        ]
        for task_id, question, category, expected in defaults:
            self.add_task(task_id, question, category, expected)

    async def run(self, agent: Any, tasks: list[BenchmarkTask] | None = None) -> BenchmarkReport:
        """Run benchmark against an agent."""
        target_tasks = tasks or self.tasks
        if not target_tasks:
            self.add_default_tasks()
            target_tasks = self.tasks

        results = []
        for task in target_tasks:
            result = await self._run_single(agent, task)
            results.append(result)
            logger.info(f"[Benchmark] {task.id}: {'PASS' if result.correct else 'FAIL'} ({result.latency_ms:.0f}ms)")

        self.results = results
        return self._generate_report(results)

    async def _run_single(self, agent: Any, task: BenchmarkTask) -> BenchmarkResult:
        """Run a single benchmark task."""
        start = time.time()
        try:
            output = await agent.run(task.question)
            latency = (time.time() - start) * 1000

            correct = self._check_answer(output, task.expected_answer) if task.expected_answer else True

            return BenchmarkResult(
                task_id=task.id,
                agent_name=agent.name,
                output=output,
                correct=correct,
                latency_ms=latency,
            )
        except Exception as e:
            return BenchmarkResult(
                task_id=task.id,
                agent_name=agent.name,
                output="",
                correct=False,
                latency_ms=(time.time() - start) * 1000,
                error=str(e),
            )

    def _check_answer(self, output: str, expected: str) -> bool:
        """Check if the output contains the expected answer."""
        return expected.lower().strip() in output.lower()

    def _generate_report(self, results: list[BenchmarkResult]) -> BenchmarkReport:
        """Generate aggregate benchmark report."""
        total = len(results)
        completed = sum(1 for r in results if not r.error)
        correct = sum(1 for r in results if r.correct)
        latencies = [r.latency_ms for r in results if not r.error]

        by_category: dict[str, dict[str, Any]] = {}
        for task, result in zip(self.tasks, results):
            cat = task.category
            if cat not in by_category:
                by_category[cat] = {"total": 0, "correct": 0}
            by_category[cat]["total"] += 1
            if result.correct:
                by_category[cat]["correct"] += 1

        for cat in by_category:
            t = by_category[cat]["total"]
            c = by_category[cat]["correct"]
            by_category[cat]["accuracy"] = c / t if t > 0 else 0.0

        return BenchmarkReport(
            name=self.name,
            total_tasks=total,
            completed=completed,
            correct=correct,
            accuracy=correct / total if total > 0 else 0.0,
            avg_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
            results=results,
            by_category=by_category,
        )
