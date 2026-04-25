import os
from pathlib import Path
from typing import Dict, Any


class Config:
    """Configuration management for ERP Ticket Classifier."""

    DEFAULT_CONFIG: Dict[str, Any] = {
        "modules": ["FI", "MM", "SD", "HR"],
        "module_label_map": {
            "FI": "Finance",
            "MM": "Materials Management",
            "SD": "Sales and Distribution",
            "HR": "Human Resources"
        },
        "embedding_model": "all-MiniLM-L6-v2",
        "classifier_model": "facebook/bart-large-mnli",
        "retriever_k": 3,
        "max_query_length": 10000,
        "data_dir": "data",
        "models_dir": "models",
        "faiss_index_path": "models/faiss_index.bin",
        "metadata_path": "models/metadata.pkl",
        "tickets_data_path": "data/tickets.json",
        "log_level": "INFO"
    }

    @staticmethod
    def load(config_path: str = "config.json") -> Dict[str, Any]:
        """Load configuration from file, fallback to defaults."""
        config = Config.DEFAULT_CONFIG.copy()

        # Override with environment variables
        for key in config.keys():
            env_key = f"ERP_{key.upper()}"
            env_value = os.getenv(env_key)
            if env_value is not None:
                # Convert string values to appropriate types
                if key in ["retriever_k", "max_query_length"]:
                    config[key] = int(env_value)
                elif key in ["modules"]:
                    config[key] = env_value.split(",")
                else:
                    config[key] = env_value

        # Try to load from config file
        config_file = Path(config_path)
        if config_file.exists():
            try:
                import json
                with open(config_file, 'r') as f:
                    file_config = json.load(f)
                config.update(file_config)
            except Exception:
                # If config file is invalid, use defaults
                pass

        return config

    @staticmethod
    def get_paths(config: Dict[str, Any]) -> Dict[str, Path]:
        """Get Path objects for file paths."""
        return {
            "data_dir": Path(config["data_dir"]),
            "models_dir": Path(config["models_dir"]),
            "faiss_index": Path(config["faiss_index_path"]),
            "metadata": Path(config["metadata_path"]),
            "tickets_data": Path(config["tickets_data_path"])
        }


# Global config instance
config = Config.load()
paths = Config.get_paths(config)