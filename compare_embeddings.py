import json
from math import dist
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from pypdf import PdfReader


def call_ollama(endpoint, payload):
    """Send a request to local Ollama and return its response."""
    request = Request(
        f"http://127.0.0.1:11434/api/{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=120) as response:
        return json.load(response)


def cosine_similarity(first, second):
    """Calculate how closely two embedding vectors point in the same direction."""
    dot_product = sum(a * b for a, b in zip(first, second))
    zero_vector = [0] * len(first)
    return dot_product / (dist(first, zero_vector) * dist(second, zero_vector))


def main():
    question = "How many reruns are allowed?"
    pdf_path = Path(__file__).with_name("sales_pipeline_guide.pdf")

    if not pdf_path.is_file():
        print(f"Could not find {pdf_path.name}. Put it beside this script.")
        return

    # Read each PDF page and keep its original page number.
    passages = []
    for page_number, page in enumerate(PdfReader(pdf_path).pages, start=1):
        text = page.extract_text().strip()
        if text:
            passages.append((page_number, text))

    if not passages:
        print(f"No text could be extracted from {pdf_path.name}.")
        return

    # Embed the question first, then the text from each page.
    embedding_inputs = [question] + [text for _, text in passages]

    try:
        result = call_ollama(
            "embed",
            {"model": "all-minilm:22m", "input": embedding_inputs},
        )
        question_vector, *passage_vectors = result["embeddings"]

        # Rank the passages and keep the best match with its page number.
        scored_passages = []
        for (page_number, text), vector in zip(passages, passage_vectors):
            score = cosine_similarity(question_vector, vector)
            scored_passages.append((score, page_number, text))

        best_score, best_page, best_passage = max(
            scored_passages, key=lambda item: item[0]
        )

        result = call_ollama(
            "chat",
            {
                "model": "qwen2.5:0.5b",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Answer in one complete sentence using only the "
                            "provided passage. If the passage does not contain "
                            "the answer, say so."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Passage:\n{best_passage}\n\nQuestion:\n{question}",
                    },
                ],
                "stream": False,
            },
        )
        answer = result["message"]["content"].strip()

    except (URLError, TimeoutError) as error:
        print(f"Ollama request failed: {error}")
        print("Check that Ollama is running and both models appear in ollama list.")
        return

    print(f"Retrieved passage ({best_score:.3f}):")
    print(best_passage)
    print(f"\nAnswer: {answer}")
    print(f"Source: {pdf_path.name}, page {best_page}")


if __name__ == "__main__":
    main()