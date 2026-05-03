"""
ingest_ecommerce.py
-------------------
One-time ingestion script for Pakistan E-Commerce dataset.

Run:
    cd backend
    python ingest_ecommerce.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag_engine.config_loader import load_config
load_config("config/ecommerce.yaml")

from ingestion.excel_chunk_reader import load_and_chunk_excel
from rag_engine.embedding_pipeline import EmbeddingPipeline
from rag_engine.config_loader import get_collection_name, get_dataset_file

file_path       = get_dataset_file()
collection_name = get_collection_name()
        
print(f"Loading dataset: {file_path}")
chunks = load_and_chunk_excel(file_path, batch_size=5000)

pipeline = EmbeddingPipeline(collection_name)

print("Removing previous collection entries if any...")
try:
    pipeline.client.delete_collection(collection_name)
    pipeline = EmbeddingPipeline(collection_name)
except Exception:
    pass

pipeline.ingest(chunks)
print(f"\nDone. Collection '{collection_name}' ready.")

# Quick verification
sample = pipeline.collection.get(limit=1, include=["metadatas"])
if sample["metadatas"]:
    print("Sample metadata:", sample["metadatas"][0])