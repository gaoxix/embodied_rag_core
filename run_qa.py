"""
Simple CLI for retrieval + QA without any navigation/simulation dependencies.

Examples:
  python run_qa.py --graph semantic_graphs/enhanced_semantic_graph_example.gml --method semantic --query-type implicit --query "Where can I sit and work?"
"""

import argparse
import asyncio
import logging
from pathlib import Path

from embodied_rag import EmbodiedRAG, RetrievalMethod, Config


async def main():
    parser = argparse.ArgumentParser(description="Embodied RAG QA runner (no navigation).")
    parser.add_argument(
        "--graph",
        type=str,
        default=Config.PATHS["default_graph"],
        help="Path to enhanced semantic graph (.gml) with embeddings.",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=list(Config.RETRIEVAL_METHODS.keys()),
        default=RetrievalMethod.SEMANTIC,
        help="Retrieval method to use.",
    )
    parser.add_argument(
        "--query-type",
        type=str,
        choices=list(Config.QUERIES.keys()),
        default="implicit",
        help="Type of question to ask.",
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Question to run against the graph. Defaults to the example in Config.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    graph_path = Path(args.graph)
    if not graph_path.exists():
        raise FileNotFoundError(f"Graph not found: {graph_path}")

    question = args.query or Config.QUERIES[args.query_type]["default"]
    rag = EmbodiedRAG(working_dir=Config.PATHS["cache_dir"], retrieval_method=args.method)
    await rag.load_graph_to_rag(str(graph_path))

    response, retrieved_nodes = await rag.query(question, query_type=args.query_type)

    print("\n=== Retrieval ===")
    print(f"Method: {args.method}")
    print(f"Query:  {question}")
    print(f"Graph:  {graph_path}")
    print(f"Nodes:  {', '.join(retrieved_nodes)}")
    print("\n=== Response ===")
    print(response)


if __name__ == "__main__":
    asyncio.run(main())
