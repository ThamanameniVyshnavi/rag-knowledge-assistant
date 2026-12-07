from pathlib import Path

document_path = Path(__file__).with_name("sales_pipeline_guide.txt")
document_text = document_path.read_text(encoding="utf-8")

print(document_text)