import pytest
import sys
from pathlib import Path

# Add app to path
sys.path.insert(0, str(Path(__file__).parent))

from app.classifier import TicketClassifier
from app.embedder import Embedder
from app.retriever import Retriever
from app.inference import TicketResolver


class TestClassifier:
    """Test cases for TicketClassifier."""

    @pytest.fixture
    def classifier(self):
        """Create classifier instance for testing."""
        return TicketClassifier()

    def test_classifier_init(self, classifier):
        """Test classifier initialization."""
        assert classifier.labels == ["FI", "MM", "SD", "HR"]
        assert hasattr(classifier, 'classifier')
        assert classifier._get_candidate_labels() == ["Finance", "Materials Management", "Sales and Distribution", "Human Resources"]
        assert classifier._map_label_to_module("Human Resources") == "HR"

    def test_classifier_predict_valid(self, classifier):
        """Test valid prediction."""
        result = classifier.predict("Invoice failed to post")
        assert "module" in result
        assert "score" in result
        assert isinstance(result["score"], float)
        assert 0 <= result["score"] <= 1
        assert result["module"] in ["FI", "MM", "SD", "HR"]

    def test_classifier_predict_empty_text(self, classifier):
        """Test prediction with empty text."""
        with pytest.raises(ValueError, match="must be a non-empty string"):
            classifier.predict("")

    def test_classifier_predict_whitespace(self, classifier):
        """Test prediction with whitespace only."""
        with pytest.raises(ValueError, match="cannot be empty or whitespace"):
            classifier.predict("   ")

    def test_classifier_predict_none(self, classifier):
        """Test prediction with None."""
        with pytest.raises(ValueError, match="must be a non-empty string"):
            classifier.predict(None)

    def test_classifier_predict_long_text(self, classifier):
        """Test prediction with very long text."""
        long_text = "word " * 2001  # Exceeds maximum length limit
        with pytest.raises(ValueError, match="exceeds maximum length"):
            classifier.predict(long_text)


class TestEmbedder:
    """Test cases for Embedder."""

    @pytest.fixture
    def embedder(self):
        """Create embedder instance for testing."""
        return Embedder()

    def test_embedder_init(self, embedder):
        """Test embedder initialization."""
        assert hasattr(embedder, 'model')

    def test_embedder_encode_valid(self, embedder):
        """Test valid encoding."""
        embedding = embedder.encode("Test ticket description")
        assert isinstance(embedding, list) or hasattr(embedding, 'shape')
        assert len(embedding) > 0

    def test_embedder_encode_empty(self, embedder):
        """Test encoding empty text."""
        with pytest.raises(ValueError, match="must be a non-empty string"):
            embedder.encode("")

    def test_embedder_encode_batch_valid(self, embedder):
        """Test batch encoding."""
        texts = ["Ticket 1", "Ticket 2", "Ticket 3"]
        embeddings = embedder.encode_batch(texts)
        assert len(embeddings) == 3

    def test_embedder_encode_batch_empty(self, embedder):
        """Test batch encoding with empty list."""
        with pytest.raises(ValueError, match="cannot be empty"):
            embedder.encode_batch([])


class TestRetriever:
    """Test cases for Retriever."""

    @pytest.fixture
    def retriever(self):
        """Create retriever instance for testing."""
        # This will fail if index doesn't exist, which is expected in tests
        try:
            return Retriever()
        except FileNotFoundError:
            pytest.skip("FAISS index not found - run setup scripts first")

    def test_retriever_search_valid(self, retriever):
        """Test valid search."""
        # Create a dummy embedding (this will fail if model not loaded)
        import numpy as np
        dummy_embedding = np.random.rand(384).astype(np.float32)  # all-MiniLM-L6-v2 dimension

        results = retriever.search(dummy_embedding, k=2)
        assert isinstance(results, list)
        assert len(results) <= 2

    def test_retriever_search_invalid_vector(self, retriever):
        """Test search with invalid vector."""
        with pytest.raises(ValueError, match="must be numpy array or list"):
            retriever.search("not a vector")

    def test_retriever_search_negative_k(self, retriever):
        """Test search with negative k."""
        import numpy as np
        dummy_embedding = np.random.rand(384).astype(np.float32)
        with pytest.raises(ValueError, match="must be positive"):
            retriever.search(dummy_embedding, k=-1)


class TestTicketResolver:
    """Test cases for TicketResolver."""

    @pytest.fixture
    def resolver(self):
        """Create resolver instance for testing."""
        try:
            return TicketResolver()
        except Exception:
            pytest.skip("Components not properly initialized")

    def test_resolver_init(self, resolver):
        """Test resolver initialization."""
        assert hasattr(resolver, 'embedder')
        assert hasattr(resolver, 'classifier')
        assert hasattr(resolver, 'retriever')

    def test_resolver_resolve_valid(self, resolver):
        """Test valid resolution."""
        result = resolver.resolve("Invoice posting failed")
        assert "module" in result
        assert "confidence" in result
        assert "similar_issues" in result
        assert result["module"] in ["FI", "MM", "SD", "HR"]
        assert isinstance(result["confidence"], float)
        assert isinstance(result["similar_issues"], list)

    def test_resolver_resolve_empty_query(self, resolver):
        """Test resolution with empty query."""
        with pytest.raises(ValueError, match="must be a non-empty string"):
            resolver.resolve("")

    def test_resolver_resolve_none_query(self, resolver):
        """Test resolution with None query."""
        with pytest.raises(ValueError, match="must be a non-empty string"):
            resolver.resolve(None)