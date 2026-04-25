import streamlit as st
from transformers import pipeline
import logging
from typing import Dict, Any, List

from .config import config

logger = logging.getLogger(__name__)


@st.cache_resource
def _load_classifier_model_v2(model_name: str, _cache_version: int = 2):
    """Load and cache the zero-shot classification model."""
    try:
        classifier = pipeline("zero-shot-classification", model=model_name)
        logger.info(f"Loaded classifier model: {model_name}")
        return classifier
    except Exception as e:
        logger.error(f"Failed to load classifier model {model_name}: {e}")
        raise RuntimeError(f"Could not load classification model: {e}")


class TicketClassifier:
    """Classifies ERP tickets into predefined modules using zero-shot classification.

    Attributes:
        classifier: HuggingFace classification pipeline
        labels: List of module labels to classify into
        module_label_map: Mapping of module abbreviations to descriptive labels
    """

    def __init__(self, model_name: str = None, labels: List[str] = None):
        """Initialize the classifier with pre-trained model.

        Args:
            model_name: Name of the HuggingFace model to use
            labels: List of classification labels (modules)
        """
        self.model_name = model_name or config["classifier_model"]
        self.labels = labels or config["modules"]
        self.module_label_map = config.get("module_label_map", {})
        self.classifier = _load_classifier_model_v2(self.model_name, _cache_version=2)

    def _get_candidate_labels(self) -> List[str]:
        """Map module abbreviations to descriptive labels for zero-shot classification."""
        if self.module_label_map:
            return [self.module_label_map.get(module, module) for module in self.labels]
        return self.labels

    def _map_label_to_module(self, label: str) -> str:
        """Map a descriptive label back to its module abbreviation."""
        reverse_map = {value: key for key, value in self.module_label_map.items()}
        return reverse_map.get(label, label)

    def predict(self, text: str) -> Dict[str, Any]:
        """Predict module and confidence for given ticket text.

        Args:
            text: ERP ticket description

        Returns:
            Dict with 'module' and 'score' keys

        Raises:
            ValueError: If text is empty or invalid
            RuntimeError: If classification fails
        """
        if not text or not isinstance(text, str):
            raise ValueError("Text must be a non-empty string")

        text = text.strip()
        if not text:
            raise ValueError("Text cannot be empty or whitespace only")

        if len(text) > config["max_query_length"]:
            raise ValueError(f"Text exceeds maximum length of {config['max_query_length']} characters")

        try:
            candidate_labels = self._get_candidate_labels()
            result = self.classifier(
                text,
                candidate_labels,
                hypothesis_template="This ticket is about {}."
            )
            module = self._map_label_to_module(result["labels"][0])
            prediction = {
                "module": module,
                "score": float(result["scores"][0])
            }
            logger.debug(f"Classified '{text[:50]}...' as {prediction['module']} with score {prediction['score']:.3f}")
            return prediction
        except Exception as e:
            logger.error(f"Classification failed for text: {text[:100]}...: {e}")
            raise RuntimeError(f"Failed to classify ticket: {e}")