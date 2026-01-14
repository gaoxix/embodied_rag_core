import asyncio
import json
import logging
import os
import time
from typing import Optional

import networkx as nx
import numpy as np
from openai import AsyncOpenAI

from .embodied_retriever import EmbodiedRetriever, RetrievalMethod
from .config import Config


def load_env_file(env_path=".env"):
    """Lightweight .env loader to avoid extra dependencies."""
    if os.path.exists(env_path):
        with open(env_path, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ[key.strip()] = value.strip()


# Load environment once on import
load_env_file()
load_env_file(".env")


class EmbodiedRAG:
    """Core class for loading graphs, building embeddings, and answering queries."""

    _cached_graph = None
    _cached_graph_path = None
    _cached_embeddings = {}

    def __init__(self, working_dir: str, retrieval_method: str = RetrievalMethod.SEMANTIC):
        self.working_dir = working_dir
        self.logger = logging.getLogger("retrieval")
        self.cache_file = os.path.join(working_dir, "llm_response_cache.json")

        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL") or None
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)

        self.retrieval_method = retrieval_method
        self.retriever: Optional[EmbodiedRetriever] = None
        self.graph = None
        self._load_cache()

    def _load_cache(self):
        """Load cached LLM responses if they exist."""
        try:
            with open(self.cache_file, "r") as f:
                self.llm_cache = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            self.llm_cache = {}
            os.makedirs(self.working_dir, exist_ok=True)

    async def embedding_func(self, texts):
        """Generate embeddings using OpenAI (or compatible) API."""
        embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002")

        response = await self.client.embeddings.create(model=embedding_model, input=texts)
        return [np.array(embedding.embedding) for embedding in response.data]

    async def load_graph_to_rag(self, enhanced_graph_file: str):
        """Load a graph file, ensure embeddings exist, and initialize retriever."""
        start_time = time.time()
        if not os.path.exists(enhanced_graph_file):
            raise FileNotFoundError(f"Graph file not found: {enhanced_graph_file}")

        if EmbodiedRAG._cached_graph is not None and EmbodiedRAG._cached_graph_path == enhanced_graph_file:
            self.graph = EmbodiedRAG._cached_graph
            return self.graph

        try:
            self.graph = nx.read_gml(enhanced_graph_file)
            await self._ensure_embeddings(self.graph, enhanced_graph_file)

            EmbodiedRAG._cached_graph = self.graph
            EmbodiedRAG._cached_graph_path = enhanced_graph_file

            self._initialize_retriever()
            self.logger.info("graph loaded in %.2fs", time.time() - start_time)
            return self.graph
        except Exception:
            self.logger.exception("failed to load graph")
            return None

    def _initialize_retriever(self):
        """Initialize the appropriate retriever based on method."""
        self.retriever = EmbodiedRetriever(self.graph, self.embedding_func, retrieval_method=self.retrieval_method)

    async def _ensure_embeddings(self, graph, graph_file):
        """Ensure all nodes have embeddings and cache them as numpy arrays."""
        if graph_file in EmbodiedRAG._cached_embeddings:
            for node, embedding in EmbodiedRAG._cached_embeddings[graph_file].items():
                if node in graph.nodes:
                    graph.nodes[node]["embedding"] = embedding
            return

        needs_embeddings = any("embedding" not in data for _, data in graph.nodes(data=True))
        if needs_embeddings:
            await self._generate_node_embeddings(graph)
            nx.write_gml(graph, graph_file)

        if not hasattr(graph, "_embeddings_converted"):
            self._convert_embeddings_to_numpy(graph)
            graph._embeddings_converted = True
            EmbodiedRAG._cached_embeddings[graph_file] = {
                node: data["embedding"] for node, data in graph.nodes(data=True) if "embedding" in data
            }

    async def _generate_node_embeddings(self, graph):
        """Generate embeddings for nodes in parallel batches."""
        logger = logging.getLogger("retrieval")
        nodes_needing_embeddings = [(node, data) for node, data in graph.nodes(data=True) if "embedding" not in data]

        logger.info("generating embeddings for %d nodes", len(nodes_needing_embeddings))
        batch_size = 100

        async def process_batch(batch):
            texts = [self._get_node_text(node, data) for node, data in batch]
            embeddings = await self.embedding_func(texts)
            return list(zip([node for node, _ in batch], embeddings))

        for i in range(0, len(nodes_needing_embeddings), batch_size):
            batch = nodes_needing_embeddings[i : i + batch_size]
            results = await process_batch(batch)
            for node, embedding in results:
                graph.nodes[node]["embedding"] = embedding.tolist()

    def _convert_embeddings_to_numpy(self, graph):
        """Convert stored embeddings to numpy arrays."""
        for node in graph.nodes():
            if "embedding" in graph.nodes[node] and not isinstance(graph.nodes[node]["embedding"], np.ndarray):
                graph.nodes[node]["embedding"] = np.array(graph.nodes[node]["embedding"])

    def _get_node_text(self, node, data):
        """Generate text representation of a node."""
        return f"{data.get('label', node)} {data.get('summary', '')}"

    async def query(self, query_text, query_type="explicit"):
        """Process queries and return the LLM response and retrieved nodes."""
        if not self.retriever:
            raise RuntimeError("Retriever is not initialized. Load a graph first.")

        retrieved_nodes = await self.retriever.retrieve(query_text, query_type=query_type)
        response = await self.retriever.generate_response(query_text, retrieved_nodes, query_type)
        return response, retrieved_nodes


async def demo():
    """Small helper for manual debugging."""
    rag = EmbodiedRAG(working_dir=Config.PATHS["cache_dir"])
    graph_path = Config.PATHS["default_graph"]
    await rag.load_graph_to_rag(graph_path)
    print(await rag.query("Where can I eat lunch?", query_type="implicit"))


if __name__ == "__main__":
    asyncio.run(demo())
