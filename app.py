import re
from hashlib import sha256
from urllib.error import URLError

import streamlit as st
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from compare_embeddings import call_ollama
from vector_store import retrieve_page


st.title("Knowledge Assistant")
st.write("Upload a PDF and ask a question about it.")

with st.form("ask_pdf"):
    uploaded_pdf = st.file_uploader("PDF document", type=["pdf"])
    question = st.text_input("Your question")
    submitted = st.form_submit_button("Ask")

history = None
if uploaded_pdf is not None:
    pdf_bytes = uploaded_pdf.getvalue()
    document_id = sha256(pdf_bytes).hexdigest()
    histories = st.session_state.setdefault("pdf_histories", {})
    history = histories.setdefault(document_id, [])

if history:
    st.subheader("Earlier questions")
    for entry in history:
        st.text(entry["question"])
        st.text(entry["answer"])
        st.caption(entry["source"])

if submitted:
    question = question.strip()

    if uploaded_pdf is None or not question:
        st.warning("Upload a PDF and enter a question.")
        st.stop()

    try:
        pages = []
        for page_number, page in enumerate(PdfReader(uploaded_pdf).pages, start=1):
            text = page.extract_text().strip()
            if text:
                pages.append((page_number, text))
    except PdfReadError:
        st.error("This PDF could not be read. Try opening it in a PDF viewer first.")
        st.stop()

    if not pages:
        st.warning("This PDF has no extractable text. Try a PDF with selectable text.")
        st.stop()

    name_question = re.fullmatch(
        r"who\s+is\s+([^?]+)\??", question, flags=re.IGNORECASE
    )
    if name_question:
        name = name_question.group(1).strip()
        name_parts = [re.escape(part) for part in name.split()]
        name_pattern = r"(?<!\w)" + r"\s+".join(name_parts) + r"(?!\w)"

        if not any(
            re.search(name_pattern, text, flags=re.IGNORECASE)
            for _, text in pages
        ):
            st.info(f"The uploaded PDF doesn’t mention {name}.")
            st.stop()

    try:
        with st.spinner("Searching the PDF and generating an answer..."):
            page_number, passage = retrieve_page(pdf_bytes, pages, question)

            if re.search(r"\bbudget\b", question, flags=re.IGNORECASE):
                if not re.search(r"\bbudget\b", passage, flags=re.IGNORECASE):
                    st.info("I couldn’t verify a budget from the retrieved passage.")
                    st.stop()

            chat_result = call_ollama(
                "chat",
                {
                    "model": "qwen2.5:0.5b",
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Answer using only the provided passage. "
                                "Attribute facts only to the person they describe. "
                                "If the passage does not answer the question, "
                                "say so. Answer the specific question in one short sentence. "
                                "Include only the details needed to answer it."
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Passage:\n{passage}\n\nQuestion:\n{question}",
                        },
                    ],
                    "stream": False,
                },
            )

        answer = chat_result["message"]["content"].strip()
        source = f"Retrieved source · {uploaded_pdf.name}, page {page_number}"
        history.append({"question": question, "answer": answer, "source": source})

        st.subheader("Answer")
        st.text(answer)
        st.caption(source)

        with st.expander("View retrieved passage"):
            st.text(passage)

    except (URLError, TimeoutError) as error:
        st.error(f"Ollama request failed. Check that Ollama is running. Details: {error}")