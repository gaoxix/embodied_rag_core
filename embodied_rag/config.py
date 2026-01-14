class Config:
    """Configuration values for indexing, retrieval, and QA."""

    PATHS = {
        "semantic_graphs_dir": "semantic_graphs",
        "default_graph": "semantic_graphs/enhanced_graph_example.gml",
        "cache_dir": "cache",
    }

    SPATIAL = {
        "cluster_distance_threshold": 5.0,
        "proximity_threshold": 3.0,
        "spatial_threshold": 3.0,
        "vertical_threshold": 1.0,
        "level_multiplier": 3.0,
    }

    RETRIEVAL = {
        "semantic_similarity_threshold": 0.6,
        "top_k_default": 5,
        "max_hierarchical_level": 3,
        "max_parallel_paths": 3,
    }

    LLM = {
        "model": "gpt-4o-mini",
        "temperature": 0.7,
        "max_tokens": 500,
    }

    GRAPH = {
        "drone_node_distance": 3.0,
        "edge_types": {
            "spatial": ["north", "south", "east", "west", "above", "below"],
            "hierarchical": ["part_of"],
        },
    }

    CARDINAL_DIRECTIONS = {
        "north": (0, 1),
        "south": (0, -1),
        "east": (1, 0),
        "west": (-1, 0),
    }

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
                "Locate the coffee table",
                "Find the nearest chair",
                "Show me where the bookshelf is",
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

    RETRIEVAL_METHODS = {
        "semantic": "Semantic-based retrieval",
        "llm_hierarchical": "LLM-guided hierarchical retrieval",
    }
