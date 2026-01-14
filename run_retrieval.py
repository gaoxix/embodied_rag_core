import argparse
import asyncio
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from rag import EmbodiedRAG, RetrievalMethod
from rag.config import Config


def setup_logging(method_name, query_type):
    os.makedirs(Config.PATHS["experiment_logs_dir"], exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"{Config.PATHS['experiment_logs_dir']}/{method_name}_{query_type}_{timestamp}.log"

    logger = logging.getLogger("experiment")
    logger.handlers = []
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    file_handler = logging.FileHandler(log_filename)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


async def interactive_session(embodied_rag, query_type, logger):
    print("\nInteractive Mode Started!")
    print(f"Query Type: {query_type}")
    print("\nAvailable example queries:")
    for example in Config.QUERIES[query_type]["examples"]:
        print(f"- {example}")
    print("\nType 'exit' to end the session")

    while True:
        query = input("\nEnter your query: ").strip()
        if query.lower() == "exit":
            break

        query_start_time = datetime.now()
        logger.info("\n=== New Query ===")
        logger.info(f"Query: '{query}'")

        response, retrieved = await embodied_rag.query(query, query_type=query_type)

        logger.info("\nRetrieved Nodes:")
        for node in retrieved:
            logger.info(f"- {node}")

        logger.info("\nGenerated Response:")
        logger.info(response)

        total_time = (datetime.now() - query_start_time).total_seconds()
        logger.info(f"Total Query Time: {total_time:.2f} seconds")


async def main():
    parser = argparse.ArgumentParser(description="Offline Embodied RAG retrieval")
    parser.add_argument("--method", type=str, required=True, choices=list(Config.RETRIEVAL_METHODS.keys()))
    parser.add_argument("--query-type", type=str, required=True, choices=list(Config.QUERIES.keys()))
    parser.add_argument("--graph", type=str, default=None, help="Path to enhanced semantic graph (.gml)")
    parser.add_argument("--working-dir", type=str, default="cache", help="Directory to store caches")
    parser.add_argument("--query", type=str, default=None, help="Optional single-shot query (non-interactive)")
    args = parser.parse_args()

    logger = setup_logging(args.method, args.query_type)

    method_map = {
        "semantic": RetrievalMethod.SEMANTIC,
        "llm_hierarchical": RetrievalMethod.LLM_HIERARCHICAL,
    }
    rag = EmbodiedRAG(working_dir=args.working_dir, retrieval_method=method_map[args.method])

    project_root = Path(__file__).resolve().parent
    semantic_graphs_dir = project_root / Config.PATHS["semantic_graphs_dir"]
    graph_path = Path(args.graph) if args.graph else None

    if graph_path is None:
        graph_files = list(semantic_graphs_dir.glob("*.gml"))
        if not graph_files:
            raise FileNotFoundError(f"No .gml files found in {semantic_graphs_dir}")
        graph_path = max(graph_files, key=lambda x: x.stat().st_mtime)
        logger.info(f"Found latest graph: {graph_path.name}")
    else:
        graph_path = Path(graph_path)
        logger.info(f"Using graph: {graph_path}")

    await rag.load_graph_to_rag(str(graph_path))

    if args.query:
        response, retrieved = await rag.query(args.query, query_type=args.query_type)
        print("\nRetrieved nodes:")
        for node in retrieved:
            print(f"- {node}")
        print("\nAnswer:")
        print(response)
    else:
        await interactive_session(rag, args.query_type, logger)


if __name__ == "__main__":
    asyncio.run(main())
