import asyncio
import logging
import time
from typing import List

import networkx as nx

from .config import Config


class LLMHierarchicalRetriever:
    """LLM-guided hierarchical traversal for retrieval."""

    def __init__(self, graph: nx.Graph, llm_interface, max_parallel_paths=None):
        self.graph = graph
        self.llm = llm_interface
        self.max_parallel_paths = (
            max_parallel_paths if max_parallel_paths is not None else Config.RETRIEVAL["max_parallel_paths"]
        )

    async def retrieve(self, query: str, query_type: str = "global", top_k: int = None) -> List[str]:
        logger = logging.getLogger("experiment")
        start_time = time.time()

        logger.info("Starting LLM hierarchical traversal")
        top_k = top_k or Config.RETRIEVAL["top_k_default"]

        level_nodes = {}
        for node, data in self.graph.nodes(data=True):
            level_nodes.setdefault(data.get("level", 0), []).append((node, data))

        if not level_nodes:
            return []

        max_level = max(level_nodes.keys())
        expanded_results = set()
        chain = []
        current_level = max_level

        while current_level >= 0:
            available_nodes = level_nodes.get(current_level, [])
            if not available_nodes:
                break

            if chain:
                previous_node = chain[-1]
                available_nodes = [
                    (n, d)
                    for n, d in available_nodes
                    if self.graph.has_edge(previous_node, n)
                    and self.graph.edges[previous_node, n].get("relationship") == "part_of"
                ]

            if not available_nodes:
                break

            nodes_for_selection = []
            for node, data in available_nodes:
                nodes_for_selection.append(
                    {
                        "id": node,
                        "summary": data.get("summary", "No summary"),
                        "level": current_level,
                        "type": data.get("type", "unknown"),
                        "name": data.get("name", node),
                    }
                )

            selected_node = await self.llm.select_best_node(
                query=query,
                nodes=nodes_for_selection,
                context=await self.llm.generate_hierarchical_context(nodes_for_selection),
            )

            if selected_node:
                chain.append(selected_node)
                node_data = self.graph.nodes[selected_node]
                expanded_results.add(selected_node)

                if node_data.get("type") == "object":
                    break
            else:
                break

            current_level -= 1

        if chain:
            final_node = chain[-1]
            final_node_type = self.graph.nodes[final_node].get("type")
            if final_node_type != "object":
                for neighbor in self.graph.neighbors(final_node):
                    if self.graph.nodes[neighbor].get("type") == "object":
                        chain.append(neighbor)
                        expanded_results.add(neighbor)
                        break

        total_time = time.time() - start_time
        logger.info(f"LLM hierarchical retrieval done in {total_time:.2f}s")
        return list(expanded_results)[:top_k]
