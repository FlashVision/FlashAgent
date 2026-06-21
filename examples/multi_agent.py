"""Example: Multi-agent crew with delegation and consensus."""

import asyncio

from flashagent import Agent, Crew, ReActPlanner
from flashagent.llm import OpenAILLM
from flashagent.tools import WebSearchTool, CalculatorTool
from flashagent.orchestration import DelegationManager, ConsensusManager


async def main():
    # Shared LLM
    llm = OpenAILLM(model="gpt-4o", temperature=0.5)

    # Create specialized agents
    researcher = Agent(
        name="Researcher",
        description="Expert at finding and analyzing information from the web",
        system_prompt="You research topics thoroughly using web search.",
        llm=llm,
        tools=[WebSearchTool()],
        max_iterations=8,
    )

    analyst = Agent(
        name="Analyst",
        description="Expert at data analysis and calculations",
        system_prompt="You analyze data and perform calculations.",
        llm=llm,
        tools=[CalculatorTool()],
        max_iterations=8,
    )

    coordinator = Agent(
        name="Coordinator",
        description="Coordinates team efforts and synthesizes results",
        system_prompt="You coordinate a team of specialists and synthesize their findings.",
        llm=llm,
        max_iterations=5,
    )

    # Option 1: Sequential Crew
    print("=" * 50)
    print("Sequential Crew Execution")
    print("=" * 50)

    crew = Crew(mode="sequential", verbose=True)
    crew.add_agent(researcher, role="worker")
    crew.add_agent(analyst, role="worker")

    result = await crew.run("What is the GDP growth rate of India in 2024?")
    print(f"\nResult: {result.final_output[:200]}")

    # Option 2: Hierarchical Crew with Delegation
    print("\n" + "=" * 50)
    print("Hierarchical Crew Execution")
    print("=" * 50)

    h_crew = Crew(mode="hierarchical", verbose=True)
    h_crew.add_agent(coordinator, role="coordinator")
    h_crew.add_agent(researcher, role="worker")
    h_crew.add_agent(analyst, role="worker")

    result = await h_crew.run("Compare the tech industry growth in US vs China")
    print(f"\nResult: {result.final_output[:300]}")

    # Option 3: Consensus voting
    print("\n" + "=" * 50)
    print("Consensus Voting")
    print("=" * 50)

    consensus = ConsensusManager(method="majority_vote")
    agents = [researcher, analyst, coordinator]
    consensus_result = await consensus.reach_consensus(
        "Is quantum computing ready for commercial use in 2026?",
        agents=agents,
    )
    print(f"\nConsensus: {consensus_result.final_answer[:200]}")
    print(f"Agreement: {consensus_result.agreement_score:.0%}")


if __name__ == "__main__":
    asyncio.run(main())
