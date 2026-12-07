import re
from urllib.error import URLError

import streamlit as st
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from compare_embeddings import call_ollama, cosine_similarity


st.title("Knowledge Assistant")
st.write("Upload a PDF and ask a question about it.")

with st.form("ask_pdf"):
    uploaded_pdf = st.file_uploader("PDF document", type=["pdf"])
    question = st.text_input("Your question")
    submitted = st.form_submit_button("Ask")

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

    # Check whether a name in a "Who is ...?" question appears in the PDF.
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
            embedding_result = call_ollama(
                "embed",
                {
                    "model": "all-minilm:22m",
                    "input": [question] + [text for _, text in pages],
                },
            )
            question_vector, *page_vectors = embedding_result["embeddings"]

            best_page_index = max(
                range(len(pages)),
                key=lambda index: cosine_similarity(
                    question_vector, page_vectors[index]
                ),
            )
            page_number, passage = pages[best_page_index]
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
                                "say so. Use one complete sentence."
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

        st.subheader("Answer")
        st.text(chat_result["message"]["content"].strip())
        st.caption(f"Retrieved source · {uploaded_pdf.name}, page {page_number}")

        with st.expander("View retrieved passage"):
            st.text(passage)

    except (URLError, TimeoutError) as error:
        st.error(f"Ollama request failed. Check that Ollama is running. Details: {error}")