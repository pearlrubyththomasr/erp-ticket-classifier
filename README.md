# Intelligent ERP Ticket Classifier & Resolver

## Overview

An AI-powered ticket classification and resolution system for ERP systems using Retrieval-Augmented Generation (RAG). The system automatically classifies ERP tickets into modules (FI, MM, SD, HR) and suggests similar resolved tickets as solutions.

## Features

- **Automatic Module Classification**: Uses zero-shot classification to categorize tickets into FI (Financial), MM (Materials Management), SD (Sales & Distribution), and HR (Human Resources)
- **Semantic Search**: FAISS-powered vector similarity search for finding similar historical tickets
- **Resolution Suggestions**: Retrieves and displays similar resolved tickets to help with problem-solving
- **Streamlit Web Interface**: User-friendly web application for ticket submission and analysis
- **Configurable Architecture**: Environment-based configuration for easy deployment

## Tech Stack

- **Python 3.8+**
- **FAISS**: Vector similarity search
- **Sentence Transformers**: Text embedding generation
- **Hugging Face Transformers**: Zero-shot classification
- **Streamlit**: Web interface
- **scikit-learn**: Evaluation metrics

## Quick Start

### 1. Clone and Install Dependencies

```bash
git clone <repository-url>
cd erp-ticket-classifier
pip install -r requirements.txt
```

### 2. Generate Training Data

```bash
python scripts/generate_data.py
```

This creates `data/tickets.json` with 800+ sample ERP tickets across all modules.

### 3. Build the Search Index

```bash
python scripts/build_index.py
```

This generates FAISS index (`models/faiss_index.bin`) and metadata (`models/metadata.pkl`) for fast similarity search.

### 4. Run the Application

```bash
streamlit run app/main.py
```

Open your browser to `http://localhost:8501` to access the web interface.

## Usage

1. Enter an ERP issue description in the text area
2. Click "Resolve Ticket"
3. View the predicted module and confidence score
4. Review suggested similar solutions from the knowledge base

### Example Input

```
Invoice failed to post to general ledger. Error: Account 100000 does not exist in company code 1000.
```

### Expected Output

- **Module**: FI (Financial)
- **Confidence**: 0.92
- **Solutions**: List of similar resolved tickets

## Configuration

The application uses a configuration system that can be customized via:

### Environment Variables

```bash
export ERP_MODULES="FI,MM,SD,HR"
export ERP_EMBEDDING_MODEL="all-MiniLM-L6-v2"
export ERP_RETRIEVER_K="5"
export ERP_MAX_QUERY_LENGTH="5000"
```

### Configuration File

Create `config.json`:

```json
{
  "modules": ["FI", "MM", "SD", "HR"],
  "embedding_model": "all-MiniLM-L6-v2",
  "retriever_k": 3,
  "max_query_length": 10000
}
```

## Project Structure

```
erp-ticket-classifier/
├── app/
│   ├── __init__.py
│   ├── main.py              # Streamlit application
│   ├── inference.py         # Main resolver logic
│   ├── classifier.py        # Zero-shot classification
│   ├── embedder.py          # Text embeddings
│   ├── retriever.py         # FAISS search
│   └── config.py            # Configuration management
├── scripts/
│   ├── generate_data.py     # Create training data
│   └── build_index.py       # Build FAISS index
├── evaluation/
│   └── metrics.py           # Evaluation utilities
├── tests/
│   └── test_app.py          # Unit tests
├── data/
│   └── tickets.json         # Training data (generated)
├── models/                  # Model files (generated)
├── config.json              # Configuration file
├── requirements.txt         # Python dependencies
├── .gitignore              # Git ignore rules
└── README.md               # This file
```

## API Reference

### TicketResolver

Main class for ticket resolution.

```python
from app.inference import TicketResolver

resolver = TicketResolver()
result = resolver.resolve("Invoice posting failed")

# Returns:
{
    "module": "FI",
    "confidence": 0.92,
    "solutions": [
        {"text": "Similar resolved ticket...", "module": "FI"},
        # ... more solutions
    ]
}
```

### Individual Components

```python
from app.classifier import TicketClassifier
from app.embedder import Embedder
from app.retriever import Retriever

classifier = TicketClassifier()
embedder = Embedder()
retriever = Retriever()

# Classify
result = classifier.predict("Issue description")
# {"module": "FI", "score": 0.89}

# Embed
vector = embedder.encode("Issue description")
# numpy array of embeddings

# Search
similar = retriever.search(vector, k=3)
# List of similar documents
```

## Testing

Run the test suite:

```bash
pytest tests/
```

Run with coverage:

```bash
pytest --cov=app tests/
```

## Evaluation

Evaluate model performance:

```python
from evaluation.metrics import evaluate

# Example predictions
y_true = ["FI", "MM", "SD", "HR"]
y_pred = ["FI", "MM", "SD", "FI"]

metrics = evaluate(y_true, y_pred)
print(metrics["report"])
```

## Troubleshooting

### Common Issues

1. **FAISS Index Error**: Run `python scripts/generate_data.py` and `python scripts/build_index.py`
2. **Model Download Issues**: Check internet connection and Hugging Face access
3. **Memory Errors**: Reduce batch sizes in `build_index.py` or use smaller models
4. **Streamlit Not Starting**: Ensure port 8501 is available

### Logs

Check application logs in the terminal for detailed error messages. Logging level can be configured via `LOG_LEVEL` environment variable.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

[Add your license here]

## Support

For issues and questions, please create an issue in the repository.
streamlit run app/main.py

Architecture
Classification → HuggingFace
Embedding → Sentence Transformers
Retrieval → FAISS
