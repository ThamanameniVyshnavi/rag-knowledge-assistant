from pathlib import Path

from pypdf import PdfReader

pdf_path = Path(__file__).with_name("sales_pipeline_guide.pdf")
reader = PdfReader(pdf_path)

for page_number, page in enumerate(reader.pages, start=1):
    page_text = page.extract_text()
    print(f"Source: {pdf_path.name}, page {page_number}")
    print(page_text)