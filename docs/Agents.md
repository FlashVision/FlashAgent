# Agents

## Core Agent Architecture

Every FlashAgent follows the **Observe-Think-Act** cycle:

```
┌─────────┐     ┌─────────┐     ┌─────────┐
│ OBSERVE │ ──> │  THINK  │ ──> │   ACT   │
│         │ <── │         │ <── │         │
└─────────┘     └─────────┘     └─────────┘
```

1. **Observe**: Gather context from tools, memory, and environment
2. **Think**: LLM reasons about the task and selects an action
3. **Act**: Execute a tool or provide a final answer

## Agent Class

```python
from flashagent import Agent

agent = Agent(
    name="MyAgent",
    description="A helpful assistant",
    system_prompt="You are a helpful AI assistant.",
    llm=llm,
    tools=[...],
    memory=memory,
    planner=planner,
    max_iterations=20,
    verbose=True,
)
```

### Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `name` | str | Agent identifier |
| `description` | str | What the agent does |
| `system_prompt` | str | System instructions |
| `llm` | BaseLLM | Language model to use |
| `tools` | list[BaseTool] | Available tools |
| `memory` | Memory | Memory backend |
| `planner` | BasePlanner | Planning strategy |
| `max_iterations` | int | Max reasoning steps |
| `verbose` | bool | Enable logging |

## Pre-built Agents

### ResearchAgent

Specialized for web research and fact-finding:

```python
from flashagent import ResearchAgent

agent = ResearchAgent(llm=llm)
result = await agent.research("Latest developments in fusion energy", depth="deep")
```

### CodingAgent

Code generation, debugging, and review:

```python
from flashagent import CodingAgent

agent = CodingAgent(llm=llm)
code = await agent.generate_code("Binary search tree implementation")
review = await agent.review_code(some_code)
```

### VisionAgent

Image analysis and visual understanding:

```python
from flashagent import VisionAgent

agent = VisionAgent(llm=llm)
description = await agent.describe_image("photo.jpg")
text = await agent.extract_text("document.png")
```

## Custom Agents

Extend the base Agent class for specialized behavior:

```python
from flashagent import Agent

class MyCustomAgent(Agent):
    name = "CustomAgent"
    system_prompt = "You specialize in..."

    async def custom_method(self, input_data):
        return await self.run(f"Process: {input_data}")
```

## Agent State

Track agent execution state:

```python
agent.state.status        # idle, thinking, acting, completed, error
agent.state.current_step  # Current step number
agent.state.steps         # History of all steps
agent.state.elapsed_seconds
```
