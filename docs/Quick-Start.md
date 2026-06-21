# Quick Start

Get a working agent in under 5 minutes.

## 1. Install

```bash
pip install -e ".[openai]"
export OPENAI_API_KEY="sk-..."
```

## 2. Your First Agent

```python
import asyncio
from flashagent import Agent
from flashagent.llm import OpenAILLM
from flashagent.tools import CalculatorTool

async def main():
    agent = Agent(
        name="MyAgent",
        llm=OpenAILLM(model="gpt-4o"),
        tools=[CalculatorTool()],
    )
    result = await agent.run("What is 42 * 17 + 3?")
    print(result)

asyncio.run(main())
```

## 3. Add Web Search

```python
from flashagent.tools import WebSearchTool

agent = Agent(
    name="Researcher",
    llm=OpenAILLM(model="gpt-4o"),
    tools=[CalculatorTool(), WebSearchTool()],
    max_iterations=10,
)
result = await agent.run("What is the current price of Bitcoin?")
```

## 4. Use Memory

```python
from flashagent.memory import ShortTermMemory

agent = Agent(
    name="MemoryAgent",
    llm=OpenAILLM(model="gpt-4o"),
    memory=ShortTermMemory(max_messages=50),
)
```

## 5. Multi-Agent Crew

```python
from flashagent import Crew

crew = Crew(mode="sequential")
crew.add_agent(researcher)
crew.add_agent(analyst)
result = await crew.run("Analyze the AI market in 2026")
```

## 6. CLI

```bash
flashagent run --task "Explain quantum computing" --model gpt-4o
flashagent chat
```

## Next Steps

- [Agents](Agents.md) — Deep dive into agent architecture
- [Tools](Tools.md) — All available tools
- [Multi-Agent](Multi-Agent.md) — Orchestration patterns
