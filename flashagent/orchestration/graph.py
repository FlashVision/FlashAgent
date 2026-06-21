"""Graph-based agent workflow orchestration."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class GraphNode(BaseModel):
    """A node in the agent workflow graph."""

    id: str
    name: str
    agent: Any = None
    func: Any = None
    edges: list[str] = Field(default_factory=list)
    condition: Any = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = {"arbitrary_types_allowed": True}


class GraphEdge(BaseModel):
    """An edge connecting two nodes with optional conditions."""

    source: str
    target: str
    condition: str | None = None


class AgentGraph:
    """Graph-based workflow for complex agent orchestration.

    Defines a DAG (directed acyclic graph) of agent nodes.
    Each node can be an agent, a function, or a conditional router.
    Supports conditional branching, parallel execution, and loops.
    """

    def __init__(self, name: str = "agent_graph"):
        self.name = name
        self.nodes: dict[str, GraphNode] = {}
        self.edges: list[GraphEdge] = []
        self.entry_node: str | None = None
        self._results: dict[str, Any] = {}

    def add_node(self, node_id: str, name: str = "", agent: Any = None,
                 func: Callable | None = None) -> GraphNode:
        """Add a node to the graph."""
        node = GraphNode(id=node_id, name=name or node_id, agent=agent, func=func)
        self.nodes[node_id] = node
        if self.entry_node is None:
            self.entry_node = node_id
        return node

    def add_edge(self, source: str, target: str, condition: str | None = None) -> None:
        """Add a directed edge between nodes."""
        if source not in self.nodes:
            raise ValueError(f"Source node '{source}' not found.")
        if target not in self.nodes:
            raise ValueError(f"Target node '{target}' not found.")

        self.edges.append(GraphEdge(source=source, target=target, condition=condition))
        self.nodes[source].edges.append(target)

    def set_entry(self, node_id: str) -> None:
        """Set the entry point of the graph."""
        if node_id not in self.nodes:
            raise ValueError(f"Node '{node_id}' not found.")
        self.entry_node = node_id

    async def run(self, task: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute the graph from the entry node."""
        if not self.entry_node:
            raise RuntimeError("No entry node set.")

        self._results = {"input": task, "context": context or {}}
        await self._execute_node(self.entry_node, task)
        return self._results

    async def _execute_node(self, node_id: str, input_data: str) -> str:
        """Execute a single node and follow edges."""
        node = self.nodes[node_id]
        logger.info(f"[Graph] Executing node: {node.name}")

        if node.agent:
            result = await node.agent.run(input_data)
        elif node.func:
            if asyncio.iscoroutinefunction(node.func):
                result = await node.func(input_data, self._results)
            else:
                result = node.func(input_data, self._results)
            result = str(result)
        else:
            result = input_data

        self._results[node_id] = result

        # Follow edges
        next_nodes = self._get_next_nodes(node_id, result)

        if len(next_nodes) == 1:
            await self._execute_node(next_nodes[0], result)
        elif len(next_nodes) > 1:
            tasks = [self._execute_node(n, result) for n in next_nodes]
            await asyncio.gather(*tasks)

        return result

    def _get_next_nodes(self, node_id: str, result: str) -> list[str]:
        """Determine next nodes based on edges and conditions."""
        next_nodes = []
        for edge in self.edges:
            if edge.source == node_id:
                if edge.condition is None:
                    next_nodes.append(edge.target)
                elif self._evaluate_condition(edge.condition, result):
                    next_nodes.append(edge.target)
        return next_nodes

    def _evaluate_condition(self, condition: str, result: str) -> bool:
        """Simple condition evaluation."""
        if condition == "always":
            return True
        if condition.startswith("contains:"):
            keyword = condition[9:].strip()
            return keyword.lower() in result.lower()
        if condition == "success":
            return "error" not in result.lower()
        if condition == "failure":
            return "error" in result.lower()
        return True

    def visualize(self) -> str:
        """Generate a text representation of the graph."""
        lines = [f"Graph: {self.name}", f"Entry: {self.entry_node}", "Nodes:"]
        for node_id, node in self.nodes.items():
            marker = " (entry)" if node_id == self.entry_node else ""
            lines.append(f"  [{node_id}] {node.name}{marker}")
        lines.append("Edges:")
        for edge in self.edges:
            cond = f" if {edge.condition}" if edge.condition else ""
            lines.append(f"  {edge.source} -> {edge.target}{cond}")
        return "\n".join(lines)
