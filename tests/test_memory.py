"""Tests for the memory module."""

import pytest
import asyncio

from flashagent.memory.short_term import ShortTermMemory
from flashagent.memory.long_term import LongTermMemory
from flashagent.memory.episodic import EpisodicMemory, Episode


class TestShortTermMemory:
    def test_add_and_retrieve(self):
        mem = ShortTermMemory(max_messages=10)
        mem.add("First message")
        mem.add("Second message")
        assert mem.size == 2

    def test_max_capacity(self):
        mem = ShortTermMemory(max_messages=3)
        for i in range(5):
            mem.add(f"Message {i}")
        assert mem.size == 3

    def test_get_recent(self):
        mem = ShortTermMemory()
        mem.add("old")
        mem.add("new")
        recent = mem.get_recent(1)
        assert len(recent) == 1
        assert recent[0]["content"] == "new"

    def test_search(self):
        mem = ShortTermMemory()
        mem.add("Python is great for AI")
        mem.add("JavaScript for web dev")
        mem.add("Python machine learning")

        results = mem.search("Python AI")
        assert len(results) > 0
        assert "Python" in results[0]["content"]

    def test_clear(self):
        mem = ShortTermMemory()
        mem.add("test")
        mem.clear()
        assert mem.size == 0

    def test_context_string(self):
        mem = ShortTermMemory()
        mem.add("Hello", role="user")
        mem.add("Hi there", role="assistant")
        ctx = mem.get_context_string()
        assert "Hello" in ctx


class TestLongTermMemory:
    def test_add_and_search(self):
        mem = LongTermMemory(backend="numpy")
        mem.add("Machine learning is a subset of AI")
        mem.add("Deep learning uses neural networks")
        mem.add("Cats are fluffy animals")

        results = mem.search("artificial intelligence", top_k=2)
        assert len(results) <= 2

    def test_clear(self):
        mem = LongTermMemory(backend="numpy")
        mem.add("test entry")
        assert mem.size == 1
        mem.clear()
        assert mem.size == 0


class TestEpisodicMemory:
    def test_episode_lifecycle(self):
        mem = EpisodicMemory(max_episodes=10)

        ep = mem.start_episode("Research AI trends")
        assert ep.task == "Research AI trends"

        mem.add_step("Thinking...", "web_search", "Found results")
        mem.add_step("Analyzing...", "summarize", "Summary ready")

        completed = mem.end_episode("AI is advancing rapidly", success=True)
        assert completed is not None
        assert completed.success
        assert completed.num_steps == 2

    def test_search_episodes(self):
        mem = EpisodicMemory()
        mem.start_episode("Write Python code")
        mem.end_episode("Code written", success=True)

        mem.start_episode("Search for recipes")
        mem.end_episode("Found recipes", success=True)

        results = mem.search("Python programming")
        assert len(results) > 0

    def test_max_episodes(self):
        mem = EpisodicMemory(max_episodes=3)
        for i in range(5):
            mem.start_episode(f"Task {i}")
            mem.end_episode(f"Done {i}")
        assert mem.size == 3

    def test_summary(self):
        mem = EpisodicMemory()
        mem.start_episode("Task 1")
        mem.end_episode("Done", success=True)
        mem.start_episode("Task 2")
        mem.end_episode("Failed", success=False)

        summary = mem.get_summary()
        assert summary["total_episodes"] == 2
        assert summary["successful"] == 1
        assert summary["success_rate"] == 0.5
