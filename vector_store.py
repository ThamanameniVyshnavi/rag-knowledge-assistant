from hashlib import sha256
from pathlib import Path

import chromadb

from compare_embeddings import call_ollama


MODEL = "all-minilm:22m"
STORE_PATH = Path(__file__).resolve().parent / "chroma_data"


def retrieve_page(pdf_bytes, pages, question):
    """Find the most relevant page in the uploaded PDF."""
    file_hash = sha256(pdf_bytes).hexdigest()
    client = chromadb.PersistentClient(path=str(STORE_PATH))

    collection = client.get_or_create_collection(
        name=f"minilm_pages_{file_hash[:48]}",
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )
    if collection.count() == len(pages):
        print("Chroma: reusing saved page embeddings.", flush=True)

    if collection.count() != len(pages):
        result = call_ollama(
            "embed",
            {"model": MODEL, "input": [text for _, text in pages]},
        )

        collection.upsert(
            ids=[f"page-{number}" for number, _ in pages],
            documents=[text for _, text in pages],
            embeddings=result["embeddings"],
            metadatas=[{"page": number} for number, _ in pages],
        )

    question_result = call_ollama(
        "embed",
        {"model": MODEL, "input": question},
    )

    matches = collection.query(
        query_embeddings=question_result["embeddings"],
        n_results=1,
        include=["documents", "metadatas"],
    )

    page_number = matches["metadatas"][0][0]["page"]
    passage = matches["documents"][0][0]
    return page_number, passage