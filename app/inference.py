from app.embedder import Embedder
from app.classifier import TicketClassifier
from app.retriever import Retriever
import logging
from typing import Dict, Any, List

from .config import config

logger = logging.getLogger(__name__)


class TicketResolver:
    """Resolves ERP tickets by classifying and retrieving similar solutions.

    Attributes:
        embedder: Text embedder for vector generation
        classifier: Module classifier
        retriever: Document retriever for similar tickets
    """

    def __init__(self):
        """Initialize the ticket resolver with all components."""
        try:
            self.embedder = Embedder()
            self.classifier = TicketClassifier()
            self.retriever = Retriever()
            logger.info("TicketResolver initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize TicketResolver: {e}")
            raise RuntimeError(f"Could not initialize ticket resolver: {e}")

    def resolve(self, query: str) -> Dict[str, Any]:
        """Resolve an ERP ticket by classifying and finding similar issues.

        Args:
            query: ERP ticket description

        Returns:
            Dict containing module, confidence, and similar issues

        Raises:
            ValueError: If query is invalid
            RuntimeError: If resolution fails
        """
        if not query or not isinstance(query, str):
            raise ValueError("Query must be a non-empty string")

        query = query.strip()
        if not query:
            raise ValueError("Query cannot be empty or whitespace only")

        if len(query) > config["max_query_length"]:
            raise ValueError(f"Query exceeds maximum length of {config['max_query_length']} characters")

        try:
            logger.info(f"Resolving ticket: {query[:100]}...")

            # Classify the ticket
            classification = self.classifier.predict(query)
            logger.debug(f"Classification: {classification}")

            # Generate embedding
            embedding = self.embedder.encode(query)

            # Retrieve similar tickets
            similar_issues = self.retriever.search(embedding, config["retriever_k"])
            logger.debug(f"Retrieved {len(similar_issues)} similar issues")

            result = {
                "module": classification["module"],
                "confidence": classification["score"],
                "similar_issues": similar_issues
            }

            logger.info(f"Successfully resolved ticket as {classification['module']}")
            return result

        except ValueError:
            # Re-raise validation errors
            raise
        except Exception as e:
            logger.error(f"Failed to resolve ticket '{query[:100]}...': {e}")
            raise RuntimeError(f"Ticket resolution failed: {e}")