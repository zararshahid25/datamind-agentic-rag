"""
embedding_pipeline.py
---------------------
Reads structured text chunks (produced by excel_chunk_reader.py) and stores
them in a persistent ChromaDB vector database using SentenceTransformer
embeddings.

Usage
-----
    from embedding_pipeline import EmbeddingPipeline
    from excel_chunk_reader import load_and_chunk_excel

    chunks = load_and_chunk_excel("data.xlsx", batch_size=5000)

    pipeline = EmbeddingPipeline("company1_realestate")
    pipeline.ingest(chunks)
"""

import hashlib
import json
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EMBEDDING_MODEL  = "all-MiniLM-L6-v2"   # 384-dim, fast, high quality
VECTOR_DB_DIR    = r"C:\Users\HP\Desktop\agentic-rag-platform\vector_db"
DEFAULT_BATCH    = 128                   # chunks per embedding + upsert call


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_doc_id(text: str, row_index: int) -> str:
    """
    Generate a stable, unique document ID from the row index and a short
    content hash.  Using both avoids collisions if row indices are reused
    across different ingestion runs with changed content.
    """
    content_hash = hashlib.md5(text.encode("utf-8")).hexdigest()[:8]
    return f"row_{row_index}_{content_hash}"


def _sanitize_metadata(metadata: dict) -> dict:
    """
    ChromaDB metadata values must be str, int, float, or bool.
    Convert anything else (lists, dicts, None …) to its JSON string form.
    """
    sanitized = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)):
            sanitized[key] = value
        elif value is None:
            sanitized[key] = ""
        else:
            sanitized[key] = json.dumps(value, ensure_ascii=False)
    return sanitized


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class EmbeddingPipeline:
    """
    Encapsulates embedding generation and ChromaDB ingestion for one dataset
    collection.

    Parameters
    ----------
    collection_name : Unique name for this dataset's Chroma collection.
    batch_size      : Number of chunks embedded and upserted per iteration.
    persist_dir     : Folder where ChromaDB stores data on disk.
    """

    def __init__(
        self,
        collection_name: str,
        batch_size: int = DEFAULT_BATCH,
        persist_dir: str = VECTOR_DB_DIR,
    ) -> None:
        self.collection_name = collection_name
        self.batch_size      = batch_size
        self.persist_dir     = Path(persist_dir)

        # Ensure the storage folder exists before Chroma tries to use it
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        # --- Embedding model (downloaded once, cached locally) ---
        print(f"[EmbeddingPipeline] Loading model '{EMBEDDING_MODEL}' …")
        self.model = SentenceTransformer(EMBEDDING_MODEL)

        # --- Persistent ChromaDB client ---
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )

        # get_or_create_collection is idempotent: safe to call on every run.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            # cosine similarity is the natural fit for sentence embeddings
            metadata={"hnsw:space": "cosine"},
        )
        print(
            f"[EmbeddingPipeline] Collection '{collection_name}' ready "
            f"({self.collection.count():,} existing docs)."
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ingest(self, chunks: list[dict]) -> None:
        """
        Embed and store all chunks into the Chroma collection.

        Parameters
        ----------
        chunks : List of {"text": str, "metadata": dict} dicts as produced
                 by excel_chunk_reader.load_and_chunk_excel().
        """
        total = len(chunks)
        if total == 0:
            print("[EmbeddingPipeline] No chunks to ingest.")
            return

        # Remove any previously ingested entries for this source file so
        # re-uploading the same dataset doesn't create duplicates.
        print("Cleaning previous dataset entries...")
        self.collection.delete(where={"source_file": chunks[0]["metadata"]["source_file"]})

        print(
            f"[EmbeddingPipeline] Starting ingestion: {total:,} chunks, "
            f"batch_size={self.batch_size}"
        )

        num_batches   = (total + self.batch_size - 1) // self.batch_size
        total_stored  = 0

        for batch_idx in range(num_batches):
            start = batch_idx * self.batch_size
            end   = min(start + self.batch_size, total)
            batch = chunks[start:end]

            # --- Extract fields ---
            texts     = [c["text"]     for c in batch]
            metadatas = [_sanitize_metadata(c.get("metadata", {})) for c in batch]
            ids       = [
                _make_doc_id(c["text"], c.get("metadata", {}).get("row_index", start + i))
                for i, c in enumerate(batch)
            ]

            # --- Generate embeddings (returns numpy array, shape: [n, 384]) ---
            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )

            # --- Upsert into Chroma (insert or overwrite by ID) ---
            self.collection.upsert(
                ids        = ids,
                embeddings = embeddings.tolist(),   # Chroma expects plain lists
                documents  = texts,
                metadatas  = metadatas,
            )

            total_stored += len(batch)
            pct = total_stored / total * 100
            print(
                f"  Batch {batch_idx + 1:>3}/{num_batches}  |  "
                f"rows {start:>6}–{end - 1:<6}  |  "
                f"{total_stored:>6,}/{total:,} stored  ({pct:.1f}%)"
            )

        final_count = self.collection.count()
        print(
            f"\n[EmbeddingPipeline] Ingestion complete. "
            f"Collection '{self.collection_name}' now holds {final_count:,} documents."
        )

    def query(self, query_text: str, n_results: int = 5, where: dict | None = None) -> list[dict]:
        """
        Embed a query string and return the top-N most similar chunks.
        Supports optional metadata filtering.

        Parameters
        ----------
        query_text : Natural-language search query.
        n_results  : Number of results to return.
        where      : Optional ChromaDB metadata filter, e.g.
                     {"city": "Austin"} or {"price": {"$lte": 300000}}.

        Returns
        -------
        List of dicts with keys: id, document, metadata, distance.
        """
        query_embedding = self.model.encode(
            [query_text], convert_to_numpy=True
        ).tolist()

        total_docs = self.collection.count()
        if total_docs == 0:
            return []

        query_params = {
            "query_embeddings": query_embedding,
            "n_results":        min(n_results, total_docs),
            "include":          ["documents", "metadatas", "distances"],
        }

        # ChromaDB requires multiple filters to be wrapped in $and
        if where:
            if len(where) > 1:
                query_params["where"] = {"$and": [{k: v} for k, v in where.items()]}
            else:
                query_params["where"] = where

        results = self.collection.query(**query_params)

        # Flatten the nested Chroma response into a clean list
        hits = []
        for doc, meta, dist, doc_id in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
            results["ids"][0],
        ):
            hits.append({
                "id":       doc_id,
                "document": doc,
                "metadata": meta,
                "distance": round(dist, 6),
            })

        return hits


# ---------------------------------------------------------------------------
# Demo – runs when the script is executed directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Synthetic chunks that mirror the output of excel_chunk_reader.py
    sample_chunks = [
        {
            "text": f"Broker: Realty Co {i} | Status: Active | Price: {200_000 + i * 1000} "
                    f"| Bedrooms: {(i % 5) + 1} | City: Austin | State: TX",
            "metadata": {"row_index": i, "source_file": "sample.xlsx", "sheet": 0, "batch": 0},
        }
        for i in range(350)   # 350 synthetic rows → 3 batches of 128
    ]

    COLLECTION = "demo_realestate"
    pipeline   = EmbeddingPipeline(COLLECTION, batch_size=128)
    pipeline.ingest(sample_chunks)

    # Run a sample similarity search
    print("\n--- Sample query ---")
    hits = pipeline.query("affordable house in Austin with 3 bedrooms", n_results=3)
    for rank, hit in enumerate(hits, 1):
        print(f"{rank}. [{hit['distance']:.4f}]  {hit['document'][:90]}")