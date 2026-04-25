import json
import sys
sys.path.append('.')

# Check data file
try:
    with open('data/tickets.json', 'r') as f:
        data = json.load(f)
    print(f"Knowledge base has {len(data)} entries")
    print("Sample entries:")
    for i, entry in enumerate(data[:3]):
        print(f"  {i+1}. {entry['module']}: {entry['text'][:50]}...")
except Exception as e:
    print(f"Error reading data: {e}")

# Check retriever
try:
    from app.retriever import Retriever
    r = Retriever()
    print("Retriever initialized successfully")
    print(f"Index has {len(r.data)} documents")
except Exception as e:
    print(f"Retriever error: {e}")