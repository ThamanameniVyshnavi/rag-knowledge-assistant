from pathlib import Path

document_path = Path(__file__).with_name("sales_pipeline_guide.txt")
document_text = document_path.read_text(encoding="utf-8")

for chunk_number, chunk in enumerate(document_text.strip().split("\n\n"), start=1):
    print(f"Chunk {chunk_number} | Source: {document_path.name}")
    print(chunk)
    print()