# Local RAG Knowledge Assistant

A Streamlit app that answers questions about an uploaded PDF using locally
running Ollama models. It shows the retrieved PDF page and lets the user
inspect the passage behind the answer.

## Demo

![Knowledge Assistant answering a pipeline retry question with a PDF citation](./demo.png)

## How it works

1. PyPDF extracts text and records the page number.
2. MiniLM generates embeddings for the question and PDF pages.
3. Cosine similarity ranks pages and selects the highest-scoring one.
4. Qwen generates an answer from that passage.
5. Streamlit displays the answer, filename, page number, and retrieved text.

## Run locally on Windows

With Python and Ollama installed, run these commands in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull all-minilm:22m
ollama pull qwen2.5:0.5b
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Keep the Ollama server running and open the local URL shown by Streamlit.
Upload a PDF with selectable text, enter a question, and click **Ask**.

## Demo checks

| Test | Observed result |
|---|---|
| Ask for the retry limit in the sample recovery guide | Up to two retries |
| Ask about a person absent from the uploaded document | Reports that the person isn't mentioned |
| Ask for a budget absent from the retrieved passage | Reports that the budget couldn't be verified |
| Ask for the budget in the fictional budget sample | INR 500,000 |

## Current limitations

The app searches one uploaded PDF at a time and uses one passage per page.
Chroma stores page embeddings locally and reuses them when the same PDF is
uploaded again. The app still extracts page text on each submission.
The name and budget checks cover specific question patterns. Open the
retrieved passage to verify an answer against its source.
for each question. The name and budget checks cover specific question
patterns. Open the retrieved passage to verify an answer against its source.
Question and answer history is kept separately for each PDF during the
browser session. Ask each question in full because earlier messages are
not sent to the model.