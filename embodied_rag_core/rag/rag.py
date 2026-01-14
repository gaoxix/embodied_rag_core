import asyncio
import json
import logging
import os
import time
from itertools import islice
from pathlib import Path

import networkx as nx
import numpy as np
from datetime import datetime
from openai import AsyncOpenAI
from tqdm import tqdm

from .config import Config
from .retriever import EmbodiedRetriever, RetrievalMethod
from .spatial_relationship_extractor import SpatialRelationshipExtractor


def load_env_file(env_path=".env"):
    """Load environment variables from a .env file if present."""
    if os.path.exists(env_path):
        with open(env_path, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ[key.strip()] = value.strip()


load_env_file()

logger = logging.getLogger(__name__)


class EmbodiedRAG:
    """Core class for loading graphs, building embeddings, and running retrieval/QA."""

    _cached_graph = None
    _cached_graph_path = None
    _cached_embeddings = {}

    def __init__(self, working_dir: str, retrieval_method: str = RetrievalMethod.SEMANTIC):
        self.working_dir = working_dir
        self.logger = logging.getLogger("experiment")
        self.cache_file = os.path.join(working_dir, "llm_response_cache.json")

        api_key = os.getenv("OPENAI_API_KEY", "your-api-key-here")
        base_url = os.getenv("OPENAI_BASE_URL")
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)

        from .llm import LLMInterface

        self.llm = LLMInterface()
        self.relationship_extractor = SpatialRelationshipExtractor(self.llm)
        self.retriever = None
        self.retrieval_method = retrieval_method
        self.graph = None
        self._load_cache()

    def _load_cache(self):
        try:
            with open(self.cache_file, "r") as f:
                self.llm_cache = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            self.llm_cache = {}
            os.makedirs(self.working_dir, exist_ok=True)

    async def embedding_func(self, texts):
        embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002")
        response = await self.client.embeddings.create(model=embedding_model, input=texts)
        return [np.array(embedding.embedding) for embedding in response.data]

    async def load_graph_to_rag(self, enhanced_graph_file: str):
        start_time = time.time()
        enhanced_graph_file = str(Path(enhanced_graph_file))

        if not os.path.exists(enhanced_graph_file):
            raise FileNotFoundError(f"Graph file not found: {enhanced_graph_file}")

        if EmbodiedRAG._cached_graph is not None and EmbodiedRAG._cached_graph_path == enhanced_graph_file:
            self.graph = EmbodiedRAG._cached_graph
            return self.graph

        self.graph = nx.read_gml(enhanced_graph_file)
        await self._ensure_embeddings(self.graph, enhanced_graph_file)

        EmbodiedRAG._cached_graph = self.graph
        EmbodiedRAG._cached_graph_path = enhanced_graph_file

        self._initialize_retriever()
        elapsed = time.time() - start_time
        self.logger.info(f"Graph loaded and embeddings ready in {elapsed:.2f}s")
        return self.graph

    def _initialize_retriever(self):
        self.retriever = EmbodiedRetriever(self.graph, self.embedding_func, retrieval_method=self.retrieval_method)

    async def _ensure_embeddings(self, graph, graph_file):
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
        nodes_needing_embeddings = [(node, data) for node, data in graph.nodes(data=True) if "embedding" not in data]
        batch_size = 100
        self.logger.info(f"Generating embeddings for {len(nodes_needing_embeddings)} nodes...")

        async def process_batch(batch):
            texts = [self._get_node_text(node, data) for node, data in batch]
            embeddings = await self.embedding_func(texts)
            return list(zip([node for node, _ in batch], embeddings))

        with tqdm(total=len(nodes_needing_embeddings), desc="Generating embeddings", unit="node") as pbar:
            for i in range(0, len(nodes_needing_embeddings), batch_size):
                batch = nodes_needing_embeddings[i : i + batch_size]
                results = await process_batch(batch)
                for node, embedding in results:
                    graph.nodes[node]["embedding"] = embedding.tolist()
                pbar.update(len(batch))

    def _convert_embeddings_to_numpy(self, graph):
        for node in graph.nodes():
            if "embedding" in graph.nodes[node]:
                if not isinstance(graph.nodes[node]["embedding"], np.ndarray):
                    graph.nodes[node]["embedding"] = np.array(graph.nodes[node]["embedding"])

    def _get_node_text(self, node, data):
        return f"{data.get('label', node)} {data.get('summary', '')}"

    async def query(self, query_text, query_type="explicit"):
        self.logger.info(f"New Query: '{query_text}' ({query_type})")
        retrieved_nodes = await self.retriever.retrieve(query_text, query_type=query_type)
        response = await self.retriever.generate_response(query_text, retrieved_nodes, query_type)
        return response, retrieved_nodes
