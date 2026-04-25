import streamlit as st
from sentence_transformers import SentenceTransformer
import logging
from typing import List, Union
import numpy as np

from .config import config

logger = logging.getLogger(__name__)


@st.cache_resource
def _load_embedding_model(model_name: str):
    """Load and cache the sentence transformer model."""
    try:
        model = SentenceTransformer(model_name)
        logger.info(f"Loaded embedding model: {model_name}")
        return model
    except Exception as e:
        logger.error(f"Failed to load embedding model {model_name}: {e}")
        raise RuntimeError(f"Could not load embedding model: {e}")


class Embedder:
    """Generates embeddings for text using sentence transformers.

    Attributes:
        model: SentenceTransformer model for encoding text
    """

    def __init__(self, model_name: str = None):
        """Initialize the embedder with pre-trained model.

        Args:
            model_name: Name of the SentenceTransformer model to use
        """
        self.model_name = model_name or config["embedding_model"]
        self.model = _load_embedding_model(self.model_name)

    def encode(self, text: str) -> np.ndarray:
        """Generate embedding vector for input text.

        Args:
            text: Text to encode

        Returns:
            Numpy array embedding vector

        Raises:
            ValueError: If text is empty or invalid
            RuntimeError: If encoding fails
        """
        if not text or not isinstance(text, str):
            raise ValueError("Text must be a non-empty string")

        text = text.strip()
        if not text:
            raise ValueError("Text cannot be empty or whitespace only")

        if len(text) > config["max_query_length"]:
            raise ValueError(f"Text exceeds maximum length of {config['max_query_length']} characters")

        try:
            embedding = self.model.encode(text)
            logger.debug(f"Generated embedding for text of length {len(text)}")
            return embedding
        except Exception as e:
            logger.error(f"Embedding failed for text: {text[:100]}...: {e}")
            raise RuntimeError(f"Failed to generate embedding: {e}")

    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a batch of texts.

        Args:
            texts: List of texts to encode

        Returns:
            Numpy array of embedding vectors

        Raises:
            ValueError: If texts is empty or contains invalid items
        """
        if not texts:
            raise ValueError("Texts list cannot be empty")

        for i, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Text at index {i} must be a non-empty string")

        try:
            embeddings = self.model.encode(texts)
            logger.debug(f"Generated embeddings for {len(texts)} texts")
            return embeddings
        except Exception as e:
            logger.error(f"Batch embedding failed: {e}")
            raise RuntimeError(f"Failed to generate batch embeddings: {e}")