# FAQ

## General

### What LLMs does FlashAgent support?

FlashAgent works with:
- **OpenAI**: GPT-4o, GPT-4o-mini, o1, o3 (via `OpenAILLM`)
- **HuggingFace**: Any causal LM (Llama, Mistral, Qwen, etc.) (via `HuggingFaceLLM`)
- **OpenAI-compatible APIs**: vLLM, Ollama, Together, Groq (via `OpenAILLM` with custom `base_url`)

### How is this different from LangChain/CrewAI?

FlashAgent is designed to be:
- Lighter weight (minimal dependencies)
- More explicit (less magic, more control)
- Part of the FlashVision ecosystem (integrates with vision, VLM modules)
- Production-focused (benchmarks, metrics, type safety)

### Can I use local models?

Yes! Use `HuggingFaceLLM` for local inference:

```python
from flashagent.llm import HuggingFaceLLM

llm = HuggingFaceLLM(model="meta-llama/Llama-3-8B-Instruct", quantization="4bit")
```

## Tools

### How do I create a custom tool?

```python
from flashagent import Tool

my_tool = Tool(
    name="my_tool",
    description="What it does",
    func=my_function,
    parameters={...},
)
```

### Are tool calls sandboxed?

The `CodeExecutorTool` uses subprocess isolation with timeouts. For production, consider running in Docker containers.

## Memory

### When should I use long-term memory?

Use long-term memory when:
- The agent needs to recall information across sessions
- You want semantic search over past interactions
- Building a knowledge base over time

### What embedding models are supported?

- sentence-transformers (local, free)
- OpenAI text-embedding-3-small/large (API, paid)
- Any model that produces vector embeddings

## Multi-Agent

### How many agents can work together?

There's no hard limit. Practically, 3-7 agents in a crew work well. More agents increase token costs.

### Can agents communicate directly?

In hierarchical mode, communication flows through the coordinator. In graph mode, agents pass results along edges. Direct peer-to-peer is achieved via the delegation system.

## Troubleshooting

### "openai package required" error

Install the OpenAI extra: `pip install flashagent[openai]`

### Agent loops without finishing

Increase `max_iterations` or improve your system prompt to include clear stopping conditions.

### High token costs

- Use `gpt-4o-mini` for simpler tasks
- Reduce `max_iterations`
- Use short-term memory truncation to limit context
- Use the Router with a cheap model as primary and expensive as fallback
