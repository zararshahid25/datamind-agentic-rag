try:
    from .rag_engine.embedding_pipeline import EmbeddingPipeline
except ImportError:
    from rag_engine.embedding_pipeline import EmbeddingPipeline

pipeline = EmbeddingPipeline("company1_realestate")

# 1. Check a sample of raw metadata to see exact values stored
print("=== Sample of 5 stored docs ===")
sample = pipeline.collection.get(limit=5, include=["metadatas"])
for m in sample["metadatas"]:
    print(m)

# 2. Check if ANY Seattle docs exist (single filter, no $and)
print("\n=== Docs with city = Seattle ===")
try:
    res = pipeline.collection.get(
        where={"city": "Seattle"},
        limit=5,
        include=["metadatas"]
    )
    print("Count:", len(res["metadatas"]))
    for m in res["metadatas"]:
        print(m)
except Exception as e:
    print("Error:", e)

# 3. Check exact city values in the dataset
print("\n=== All unique cities in first 200 docs ===")
sample2 = pipeline.collection.get(limit=200, include=["metadatas"])
cities = set(m.get("city", "") for m in sample2["metadatas"])
print(sorted(cities))
