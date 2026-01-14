"""Central configuration for lightweight Embodied RAG."""


class Config:
    # Path configurations
    PATHS = {
        "semantic_graphs_dir": "semantic_graphs",
        "experiment_logs_dir": "logs",
    }

    # Retrieval parameters
    RETRIEVAL = {
        "semantic_similarity_threshold": 0.6,
        "top_k_default": 5,
        "max_hierarchical_level": 3,
        "max_parallel_paths": 3,
    }

    RETRIEVAL_METHODS = {
        "semantic": "Semantic-based retrieval",
        "llm_hierarchical": "LLM-guided hierarchical retrieval",
    }

    # LLM parameters
    LLM = {
        "model": "gpt-4o-mini",
        "temperature": 0.7,
        "max_tokens": 500,
        "vllm_settings": {
            "enabled": False,
            "model": "meta-llama/Llama-3.2-3B-Instruct",
            "api_key": "test-vllm",
            "api_base": "http://localhost:8000",
        },
    }

    # Graph parameters
    GRAPH = {
        "edge_types": {
            "spatial": ["north", "south", "east", "west", "above", "below"],
            "hierarchical": ["part_of"],
        }
    }

    # Cardinal directions
    CARDINAL_DIRECTIONS = {
        "north": (0, 1),   # +y
        "south": (0, -1),  # -y
        "east": (1, 0),    # +x
        "west": (-1, 0),   # -x
    }

    # Query configuration
    QUERIES = {
        "implicit": {
            "default": "Where can I eat my lunch?",
            "examples": [
                "I need a place to work",
                "Where can I relax?",
                "I'm looking for a place to have a meeting",
            ],
        },
        "explicit": {
            "default": "Find the dining table",
            "examples": [
                "Find the coffee table",
                "Locate the bookshelf",
                "Find the nearest chair",
            ],
        },
        "global": {
            "default": "What are the main types of furniture in this environment?",
            "examples": [
                "Describe the layout of this space",
                "What are the different functional areas?",
                "Give me an overview of this environment",
            ],
        },
    }

    # Spatial relationship parameters (used during semantic forest building)
    SPATIAL = {
        "cluster_distance_threshold": 5.0,
        "proximity_threshold": 3.0,
        "spatial_threshold": 3.0,
        "vertical_threshold": 1.0,
        "level_multiplier": 3.0,
    }
