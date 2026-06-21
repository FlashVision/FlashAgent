# Multi-Agent Orchestration

FlashAgent supports multiple patterns for multi-agent collaboration.

## Crew (Team-based)

A crew is a team of agents working together on a task.

### Sequential Execution

Agents work in order, each building on the previous output:

```python
from flashagent import Agent, Crew

crew = Crew(mode="sequential")
crew.add_agent(researcher, role="worker")
crew.add_agent(writer, role="worker")
crew.add_agent(editor, role="worker")

result = await crew.run("Write an article about quantum computing")
```

### Parallel Execution

All agents work simultaneously on the same task:

```python
crew = Crew(mode="parallel")
crew.add_agent(agent_a)
crew.add_agent(agent_b)
crew.add_agent(agent_c)

result = await crew.run("Analyze this dataset from 3 perspectives")
```

### Hierarchical Execution

A coordinator delegates to specialist workers:

```python
crew = Crew(mode="hierarchical")
crew.add_agent(coordinator, role="coordinator")
crew.add_agent(researcher, role="worker")
crew.add_agent(analyst, role="worker")

result = await crew.run("Research and analyze the EV market")
```

## Graph Workflows

Define complex workflows as directed graphs:

```python
from flashagent.orchestration import AgentGraph

graph = AgentGraph(name="research_pipeline")
graph.add_node("search", agent=researcher)
graph.add_node("analyze", agent=analyst)
graph.add_node("report", agent=writer)

graph.add_edge("search", "analyze")
graph.add_edge("analyze", "report")
graph.set_entry("search")

result = await graph.run("Investigate climate change solutions")
```

### Conditional Branching

```python
graph.add_edge("classify", "technical_writer", condition="contains:technical")
graph.add_edge("classify", "general_writer", condition="contains:general")
```

## Delegation

Agents can delegate subtasks to other agents:

```python
from flashagent.orchestration import DelegationManager

delegation = DelegationManager(max_depth=3)
delegation.register_agent("researcher", researcher)
delegation.register_agent("coder", coder)

result = await delegation.delegate(
    from_agent="manager",
    to_agent="researcher",
    subtask="Find recent papers on transformer efficiency",
)
```

## Consensus

Multiple agents vote on the best answer:

```python
from flashagent.orchestration import ConsensusManager

consensus = ConsensusManager(method="majority_vote")
result = await consensus.reach_consensus(
    task="What is the best programming language for AI in 2026?",
    agents=[agent_a, agent_b, agent_c],
)

print(result.final_answer)
print(f"Agreement: {result.agreement_score:.0%}")
```

### Voting Methods

| Method | Description |
|--------|-------------|
| `majority_vote` | Most common answer wins |
| `weighted_vote` | Confidence-weighted selection |
| `best_of_n` | Highest quality response (by length heuristic) |

## Patterns & Best Practices

1. **Research tasks**: Sequential (search → analyze → synthesize)
2. **Creative tasks**: Parallel + consensus for diverse perspectives
3. **Complex projects**: Hierarchical with specialist workers
4. **Validation**: Parallel with consensus for fact-checking
