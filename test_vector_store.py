from pathlib import Path

import chromadb

from compare_embeddings import call_ollama


store_path = Path(__file__).resolve().parent / "chroma_data"
client = chromadb.PersistentClient(path=str(store_path))
collection = client.get_or_create_collection(
    name="practice_passages",
    embedding_function=None,
)

record_id = "recovery-guide-page-1"
existing = collection.get(ids=[record_id])

if existing["ids"]:
    print("Loaded the existing record from disk.")
else:
    passage = "You may retry the pipeline up to two times."
    result = call_ollama(
        "embed",
        {"model": "all-minilm:22m", "input": passage},
    )

    collection.add(
        ids=[record_id],
        documents=[passage],
        embeddings=result["embeddings"],
        metadatas=[{"filename": "sales_pipeline_guide.pdf", "page": 1}],
    )
    print("Created and saved a new record.")

record = collection.get(
    ids=[record_id],
    include=["documents", "metadatas"],
)
source = record["metadatas"][0]

print(record["documents"][0])
print(f"Source: {source['filename']}, page {source['page']}")