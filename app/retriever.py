import faiss
import pickle
import numpy as np
import logging
from typing import List, Dict, Any, Union
from pathlib import Path

from .config import paths

logger = logging.getLogger(__name__)


class Retriever:
    """Retrieves similar documents using FAISS index and metadata.

    Attributes:
        index: FAISS index for vector search
        data: List of document metadata
    """

    def __init__(self, index_path: Union[str, Path] = None, metadata_path: Union[str, Path] = None):
        """Initialize retriever with FAISS index and metadata.

        Args:
            index_path: Path to FAISS index file
            metadata_path: Path to metadata pickle file

        Raises:
            FileNotFoundError: If index or metadata files don't exist
            RuntimeError: If files cannot be loaded
        """
        index_path = Path(index_path) if index_path else paths["faiss_index"]
        metadata_path = Path(metadata_path) if metadata_path else paths["metadata"]

        try:
            self.index = faiss.read_index(str(index_path))
            logger.info(f"Loaded FAISS index from {index_path}")
        except FileNotFoundError:
            raise FileNotFoundError(f"FAISS index not found at {index_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load FAISS index: {e}")

        try:
            with open(metadata_path, "rb") as f:
                self.data = pickle.load(f)
            logger.info(f"Loaded metadata from {metadata_path}")
        except FileNotFoundError:
            raise FileNotFoundError(f"Metadata file not found at {metadata_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load metadata: {e}")

        if len(self.data) == 0:
            logger.warning("Metadata contains no documents")

    def search(self, query_vec: Union[np.ndarray, List[float]], k: int = 3) -> List[Dict[str, Any]]:
        """Search for similar documents using vector similarity.

        Args:
            query_vec: Query embedding vector
            k: Number of results to return

        Returns:
            List of similar documents with metadata

        Raises:
            ValueError: If query_vec is invalid or k is negative
        """
        if not isinstance(query_vec, (np.ndarray, list)):
            raise ValueError("query_vec must be numpy array or list")

        if k <= 0:
            raise ValueError("k must be positive")

        # Ensure query_vec is 2D for FAISS
        query_vec = np.array([query_vec], dtype=np.float32)

        # Limit k to available documents
        k = min(k, len(self.data))
        if k == 0:
            return []

        try:
            distances, indices = self.index.search(query_vec, k)
        except Exception as e:
            logger.error(f"FAISS search failed: {e}")
            raise RuntimeError(f"Vector search failed: {e}")

        results = []
        seen = set()
        for i in indices[0]:
            idx = int(i)
            if 0 <= idx < len(self.data):
                doc = self.data[idx]
                key = (doc.get("module"), doc.get("text"))
                if key not in seen:
                    seen.add(key)
                    results.append(doc)

        logger.debug(f"Retrieved {len(results)} unique documents for query")
        return results