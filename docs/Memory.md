# Memory

FlashAgent provides three memory systems for different temporal scales.

## Short-Term Memory

Conversation buffer with sliding window. Ideal for maintaining context within a session.

```python
from flashagent.memory import ShortTermMemory

memory = ShortTermMemory(max_messages=50)
memory.add("User asked about Python", role="observation")
memory.add("Found tutorial on decorators", role="tool_result")

# Retrieve recent context
recent = memory.get_recent(10)
context = memory.get_context_string(max_tokens=2000)

# Search within buffer
results = memory.search("Python decorators")
```

## Long-Term Memory

Vector store for persistent semantic retrieval. Survives across sessions.

```python
from flashagent.memory import LongTermMemory

memory = LongTermMemory(
    collection_name="my_agent",
    backend="chromadb",       # or "numpy" for in-memory
    persist_dir="./data/memory",
)

# Store information
memory.add("FlashAgent supports multi-agent orchestration")
memory.add("ReAct combines reasoning with acting")

# Semantic search
results = memory.search("how do agents collaborate?", top_k=5)
for r in results:
    print(r["content"], r.get("score", ""))
```

### Backends

| Backend | Persistence | Performance | Requirements |
|---------|-------------|-------------|--------------|
| numpy | In-memory only | Fast (small scale) | None |
| chromadb | Disk persistent | Fast (any scale) | `pip install flashagent[memory]` |

## Episodic Memory

Records complete task episodes for experience-based reasoning.

```python
from flashagent.memory import EpisodicMemory

memory = EpisodicMemory(max_episodes=100)

# Record an episode
memory.start_episode("Research AI trends")
memory.add_step("Search web", "web_search", "Found 5 articles")
memory.add_step("Analyze data", "summarize", "Key trends identified")
memory.end_episode("AI growing 30% annually", success=True)

# Learn from past episodes
similar = memory.search("AI market research")
patterns = memory.get_successful_patterns()
summary = memory.get_summary()
```

## Embedding Models

Configure the embedding model for semantic memory:

```python
from flashagent.memory.embeddings import EmbeddingModel

# Local embeddings (sentence-transformers)
embeddings = EmbeddingModel(
    model_name="all-MiniLM-L6-v2",
    backend="sentence_transformers",
)

# OpenAI embeddings
embeddings = EmbeddingModel(
    model_name="text-embedding-3-small",
    backend="openai",
)

# Use with long-term memory
memory = LongTermMemory(embedding_model=embeddings)
```

## Best Practices

1. **Short-term**: Use for active conversation context (default for all agents)
2. **Long-term**: Enable for agents that need to recall information across sessions
3. **Episodic**: Enable for agents that should learn from past task executions
4. **Embedding model**: Use sentence-transformers for local, OpenAI for best quality
