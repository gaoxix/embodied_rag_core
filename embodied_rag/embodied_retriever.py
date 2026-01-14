import logging
import time
import re
import numpy as np
from scipy.spatial.distance import cosine
from .llm import LLMInterface
from .config import Config


class RetrievalMethod:
    SEMANTIC = "semantic"
    LLM_HIERARCHICAL = "llm_hierarchical"


class EmbodiedRetriever:
    def __init__(self, graph, embedding_func, retrieval_method=RetrievalMethod.SEMANTIC):
        self.graph = graph
        self.embedding_func = embedding_func
        self.llm = LLMInterface()
        self.top_k_default = Config.RETRIEVAL["top_k_default"]
        self.semantic_threshold = Config.RETRIEVAL["semantic_similarity_threshold"]
        self.max_hierarchical_level = Config.RETRIEVAL["max_hierarchical_level"]
        self.retrieval_method = retrieval_method
        self.top_k_nodes = []

        if retrieval_method == RetrievalMethod.LLM_HIERARCHICAL:
            from .use_llm_selection import LLMHierarchicalRetriever

            self.llm_retriever = LLMHierarchicalRetriever(self.graph, self.llm)

    async def retrieve(self, query, query_type="global", top_k=None):
        """Main retrieval method with support for different retrieval strategies."""
        logger = logging.getLogger("retrieval")
        start_time = time.time()
        logger.info("=== Retrieval ===")
        logger.info("method=%s query_type=%s query=%s", self.retrieval_method, query_type, query)

        try:
            if self.retrieval_method == RetrievalMethod.SEMANTIC:
                results = await self._semantic_based_retrieval(query, query_type, top_k)
            else:
                results = await self._llm_based_retrieval(query, query_type)

            total_time = time.time() - start_time
            logger.info("retrieved=%d time=%.2fs", len(results), total_time)
            return results
        except Exception:
            logger.exception("retrieval failed")
            return []

    async def _semantic_based_retrieval(self, query, query_type="global", top_k=None):
        """Semantic retrieval with hierarchical and spatial boosts."""
        logger = logging.getLogger("retrieval")
        top_k = top_k or self.top_k_default
        query_embedding = await self.embedding_func([query])

        initial_nodes, initial_scores = await self._semantic_retrieval(query_embedding, top_k * 2)

        hierarchical_scores = self._apply_hierarchical_boost(initial_nodes, initial_scores, query_embedding)
        boosted_scores = self._apply_spatial_boost(initial_nodes, hierarchical_scores)
        normalized_final = self._normalize_scores(boosted_scores)

        sorted_indices = np.argsort(normalized_final)[-top_k:][::-1]
        self.top_k_nodes = [initial_nodes[i] for i in sorted_indices]

        logger.info("top_k_nodes=%s", self.top_k_nodes)
        return self.top_k_nodes

    async def _llm_based_retrieval(self, query, query_type):
        """LLM-guided hierarchical retrieval method."""
        logger = logging.getLogger("retrieval")
        results = await self.llm_retriever.retrieve(query)

        if query_type != "global":
            expanded_nodes = set(results)
            leaf_nodes = [
                node
                for node in results
                if not any(
                    self.graph.nodes[n].get("level", 0) < self.graph.nodes[node].get("level", 0)
                    for n in self.graph.neighbors(node)
                )
            ]

            for node in leaf_nodes:
                spatial_neighbors = self._get_spatial_neighbors(node)
                expanded_nodes.update(spatial_neighbors)
            return list(expanded_nodes)

        logger.info("llm_hierarchical nodes=%s", results)
        return results

    def _get_spatial_neighbors(self, node):
        """Get nodes with spatial relationships to the given node."""
        neighbors = []
        for neighbor, edge_data in self.graph[node].items():
            if edge_data.get("relationship") not in ["part_of"]:
                neighbors.append(neighbor)
        return neighbors

    async def _semantic_retrieval(self, query_embedding, top_k):
        """Get semantically similar nodes with their scores."""
        logger = logging.getLogger("retrieval")
        node_similarities = []

        for node, data in self.graph.nodes(data=True):
            if "embedding" in data and data.get("type") not in ["drone", "structural"]:
                similarity = 1 - cosine(query_embedding[0], data["embedding"])
                node_similarities.append((node, similarity))

        node_similarities.sort(key=lambda x: x[1], reverse=True)

        top_nodes = []
        top_scores = []
        for node, sim in node_similarities[:top_k]:
            if sim > self.semantic_threshold:
                logger.info("node=%s sim=%.3f", node, sim)
                top_nodes.append(node)
                top_scores.append(sim)

        return top_nodes, top_scores

    async def generate_response(self, query, retrieved_nodes, query_type):
        """Generate response using context from retrieved nodes."""
        logger = logging.getLogger("retrieval")
        context = self._build_context(retrieved_nodes[: self.top_k_default])
        logger.info("context prepared")
        return await self.llm.generate_navigation_response(query, context, query_type)

    def extract_target_object(self, response):
        """Extract the target object from the LLM response."""
        match = re.search(r"<<(.+?)>>", response)
        if match:
            return match.group(1)
        return None

    def _get_hierarchical_chain(self, node):
        """Get the full hierarchical chain from node to top-level area."""
        chain = []
        current = node
        visited = set()

        while current and current not in visited:
            visited.add(current)
            chain.append(current)

            parent = None
            max_level = self.graph.nodes[current].get("level", 0)

            for neighbor in self.graph.neighbors(current):
                edge = self.graph[current][neighbor]
                neighbor_level = self.graph.nodes[neighbor].get("level", 0)

                if edge.get("relationship") == "part_of" and neighbor_level > max_level:
                    parent = neighbor
                    max_level = neighbor_level

            if not parent:
                break

            current = parent
            if len(chain) > self.max_hierarchical_level:
                break

        return chain

    def _build_context(self, nodes):
        """Build rich context for retrieved nodes."""
        context = []
        context.append("=== Hierarchical Structure ===")

        hierarchy = {}
        for node in self.top_k_nodes:
            chain = self._get_hierarchical_chain(node)
            for area in chain:
                level = self.graph.nodes[area].get("level", 0)
                if level > 0:
                    hierarchy.setdefault(level, set()).add(area)

        for level in sorted(hierarchy.keys(), reverse=True):
            context.append(f"\nLevel {level}:")
            indent = "   " * level
            for area in sorted(hierarchy[level]):
                data = self.graph.nodes[area]
                area_name = data.get("name", area)
                context.append(f"{indent}{area_name}")
                if "summary" in data:
                    context.append(f"{indent}Summary: {data['summary']}")

                contained = [
                    self.graph.nodes[n].get("name", n)
                    for n in self.graph.neighbors(area)
                    if n in self.top_k_nodes
                ]
                if contained:
                    context.append(f"{indent}Contains: {', '.join(contained)}")

        context.append("\n=== Object Information ===")
        for node in self.top_k_nodes:
            data = self.graph.nodes[node]
            obj_name = data.get("name", node)
            context.append(f"\nObject: {obj_name}")

            chain = self._get_hierarchical_chain(node)
            if len(chain) > 1:
                path = " → ".join(reversed([self.graph.nodes[n].get("name", n) for n in chain]))
                context.append(f"Located in: {path}")

            if "position" in data:
                pos = data["position"]
                if isinstance(pos, dict):
                    context.append(
                        f"Position: [x:{pos['x']:.2f}, y:{pos['y']:.2f}, z:{pos['z']:.2f}]"
                    )
                elif isinstance(pos, (list, tuple)):
                    context.append(f"Position: [{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]")

            spatial_relations = []
            for neighbor, edge_data in self.graph[node].items():
                if edge_data.get("relationship") not in ["part_of", "contains"]:
                    neighbor_name = self.graph.nodes[neighbor].get("name", neighbor)
                    distance = edge_data.get("distance", "unknown")
                    direction = edge_data.get("direction", "")
                    rel_str = f"{neighbor_name} is {direction}"
                    if isinstance(distance, (int, float)):
                        rel_str += f" ({distance:.1f}m away)"
                    spatial_relations.append(rel_str)

            if spatial_relations:
                context.append("Spatial relationships:")
                for rel in spatial_relations:
                    context.append(f"- {rel}")

        return "\n".join(context)

    def _apply_hierarchical_boost(self, nodes, similarities, query_embedding):
        """Boost scores based on hierarchical relationships."""
        boosted_scores = similarities.copy()

        for i, node in enumerate(nodes):
            chain = self._get_hierarchical_chain(node)
            for area in chain:
                area_data = self.graph.nodes[area]
                if "summary" in area_data and "embedding" in area_data:
                    area_similarity = 1 - cosine(query_embedding[0], area_data["embedding"])
                    if area_similarity > self.semantic_threshold:
                        boost_factor = 1.2
                        boosted_scores[i] *= boost_factor

        return boosted_scores

    def _apply_spatial_boost(self, nodes, similarities):
        """Boost scores based on spatial relationships."""
        boosted_scores = similarities.copy()

        for i, node in enumerate(nodes):
            neighbors = self._get_spatial_neighbors(node)
            neighbor_scores = []

            for neighbor in neighbors:
                if neighbor in nodes:
                    neighbor_idx = nodes.index(neighbor)
                    neighbor_scores.append(similarities[neighbor_idx])

            if neighbor_scores:
                avg_neighbor_score = sum(neighbor_scores) / len(neighbor_scores)
                boost_factor = 1 + (avg_neighbor_score * 0.2)
                boosted_scores[i] *= boost_factor

        return boosted_scores

    def _normalize_scores(self, scores):
        """Normalize scores to [0,1] range."""
        scores = np.array(scores)
        min_score = scores.min()
        max_score = scores.max()
        if max_score == min_score:
            return np.ones_like(scores)
        return (scores - min_score) / (max_score - min_score)
