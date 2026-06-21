"""Example: Single agent with tools and ReAct planning."""

import asyncio

from flashagent import Agent, ReActPlanner, Tool
from flashagent.llm import OpenAILLM
from flashagent.tools import CalculatorTool, WebSearchTool
from flashagent.memory import ShortTermMemory


async def main():
    # Initialize LLM
    llm = OpenAILLM(model="gpt-4o", temperature=0.7)

    # Set up tools
    tools = [
        CalculatorTool(),
        WebSearchTool(max_results=3),
    ]

    # Create agent with ReAct planning
    agent = Agent(
        name="ResearchAssistant",
        description="A helpful research assistant",
        system_prompt=(
            "You are a research assistant. Use tools to find information "
            "and perform calculations. Always verify your answers."
        ),
        llm=llm,
        tools=tools,
        memory=ShortTermMemory(max_messages=30),
        planner=ReActPlanner(llm=llm),
        max_iterations=10,
        verbose=True,
    )

    # Run a task
    result = await agent.run(
        "What is the population of Tokyo? Calculate what percentage "
        "of the world population (8 billion) that represents."
    )
    print(f"\nFinal Answer:\n{result}")


if __name__ == "__main__":
    asyncio.run(main())
