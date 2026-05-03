"""
search_engine.py
----------------
Unified search interface that combines query parsing and vector search.

Usage
-----
    from rag_engine.search_engine import SearchEngine

    engine = SearchEngine("company1_realestate")
    results = engine.search("3 bedroom house in Chicago under 500000")

    for r in results:
        print(r["document"])
        print(r["metadata"])
        print(r["score"])
"""

try:
    from .embedding_pipeline import EmbeddingPipeline
    from .query_parser import extract_filters
except ImportError:
    from rag_engine.embedding_pipeline import EmbeddingPipeline
    from rag_engine.query_parser import extract_filters


class SearchEngine:
    """
    High-level search interface for the RAG pipeline.

    Combines:
      - Natural language filter extraction (query_parser)
      - Semantic vector search with metadata filtering (embedding_pipeline)

    Parameters
    ----------
    collection_name : ChromaDB collection to search against.
    n_results       : Default number of results to return.
    """

    def __init__(self, collection_name: str, n_results: int = 5) -> None:
        self.collection_name = collection_name
        self.default_n_results = n_results
        self.pipeline = EmbeddingPipeline(collection_name)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(self, query: str, n_results: int = None) -> list[dict]:
        """
        Run a natural language search against the vector database.

        Parameters
        ----------
        query     : User's natural language query string.
        n_results : Number of results to return (overrides instance default).

        Returns
        -------
        List of dicts with keys: document, metadata, distance, score.
        Falls back to unfiltered search if filters return no results.
        Returns an empty list if no results found or query is invalid.
        """
        # --- Validate input ---
        if not query or not query.strip():
            print("[SearchEngine] Empty query received — skipping search.")
            return []

        n = n_results or self.default_n_results

        # --- Extract structured filters from the query ---
        filters = extract_filters(query)

        # Normalize string filters to avoid casing mismatches e.g. "chicago" vs "Chicago"
        # Normalize string filters — use title case for city/category names
        # but preserve original casing for short codes like cs.LG, quant-ph
        if filters:
            for k, v in filters.items():
                if isinstance(v, str):
                    stripped = v.strip()
                    # Short codes (cs.LG, quant-ph) — preserve original case
                    if len(stripped) <= 10 and any(c in stripped for c in ['.', '-']):
                        filters[k] = stripped
                    else:
                        filters[k] = stripped.title()

        print(f"[SearchEngine] Query   : {query}")
        print(f"[SearchEngine] Filters : {filters if filters else 'none'}")

        # --- Run vector search with optional metadata filters ---
        try:
            raw_results = self.pipeline.query(
                query_text=query,
                n_results=n,
                where=filters if filters else None,
            )
        except Exception as e:
            print(f"[SearchEngine] Search error: {e}")
            return []

        # --- Fallback: if filters killed results, retry without filters ---
        if not raw_results and filters:
            print("[SearchEngine] No filtered results — retrying without filters...")
            try:
                raw_results = self.pipeline.query(
                    query_text=query,
                    n_results=n,
                    where=None,
                )
            except Exception as e:
                print(f"[SearchEngine] Fallback search error: {e}")
                return []

        # --- Handle empty results after fallback ---
        if not raw_results:
            print(f"[SearchEngine] No results found for query: '{query}'")
            return []

        # --- Format and return results ---
        results = [
            {
                "document": r["document"],
                "metadata": r["metadata"],
                "distance": r["distance"],
                "score":    round(1 - r["distance"], 6),  # higher = better match
            }
            for r in raw_results
        ]

        results.sort(key=lambda x: x["score"], reverse=True)
        print(f"[SearchEngine] Results : {len(results)} found\n")
        return results


# ---------------------------------------------------------------------------
# Demo — runs when the script is executed directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    engine = SearchEngine("company1_realestate")

    queries = [
        "3 bedroom house in Chicago under 500000",
        "2 bath home in Atlanta",
        "affordable house in Dallas under 200000",
        "",                    # edge case: empty query
        "house on the moon",   # edge case: no filters/results → fallback fires
    ]

    for q in queries:
        print("=" * 60)
        results = engine.search(q, n_results=3)
        for r in results:
            print(f"  [score={r['score']:.4f}] {r['document'][:100]}")
            print(f"  City: {r['metadata'].get('city')} | "
                  f"Price: {r['metadata'].get('price')} | "
                  f"Beds: {r['metadata'].get('bed')} | "
                  f"Baths: {r['metadata'].get('bath')}")
