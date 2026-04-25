import json
import pickle
import faiss
import numpy as np
import logging
from pathlib import Path

# Import config from app
import sys
sys.path.append(str(Path(__file__).parent.parent))
from app.config import config, paths
from app.embedder import Embedder

logger = logging.getLogger(__name__)


def build_index():
    """Build FAISS index from training data."""
    logger.info("Starting index build process...")

    # Ensure data file exists
    if not paths["tickets_data"].exists():
        raise FileNotFoundError(f"Training data not found at {paths['tickets_data']}. Run generate_data.py first.")

    # Load training data
    try:
        with open(paths["tickets_data"], 'r', encoding='utf-8') as f:
            data = json.load(f)
        logger.info(f"Loaded {len(data)} training samples")
    except Exception as e:
        raise RuntimeError(f"Failed to load training data: {e}")

    if not data:
        raise ValueError("Training data is empty")

    # Initialize embedder
    try:
        embedder = Embedder()
    except Exception as e:
        raise RuntimeError(f"Failed to initialize embedder: {e}")

    # Generate embeddings
    try:
        texts = [d["text"] for d in data]
        embeddings = embedder.encode_batch(texts)
        logger.info(f"Generated embeddings for {len(texts)} texts")
    except Exception as e:
        raise RuntimeError(f"Failed to generate embeddings: {e}")

    # Validate embeddings
    if len(embeddings) == 0:
        raise ValueError("No embeddings generated")

    dimension = len(embeddings[0])
    logger.info(f"Embedding dimension: {dimension}")

    # Create FAISS index
    try:
        index = faiss.IndexFlatL2(dimension)
        index.add(np.array(embeddings, dtype=np.float32))
        logger.info(f"Built FAISS index with {len(embeddings)} vectors")
    except Exception as e:
        raise RuntimeError(f"Failed to build FAISS index: {e}")

    # Ensure models directory exists
    paths["models_dir"].mkdir(parents=True, exist_ok=True)

    # Save index
    try:
        faiss.write_index(index, str(paths["faiss_index"]))
        logger.info(f"Saved FAISS index to {paths['faiss_index']}")
    except Exception as e:
        raise RuntimeError(f"Failed to save FAISS index: {e}")

    # Save metadata
    try:
        with open(paths["metadata"], "wb") as f:
            pickle.dump(data, f)
        logger.info(f"Saved metadata to {paths['metadata']}")
    except Exception as e:
        raise RuntimeError(f"Failed to save metadata: {e}")

    print(f"✅ Index built successfully with {len(data)} documents")


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    try:
        build_index()
    except Exception as e:
        logger.error(f"Index build failed: {e}")
        print(f"❌ Index build failed: {e}")
        exit(1)