import requests
import streamlit as st

API = "http://127.0.0.1:8000"
st.title("Local RAG Knowledge Assistant")
st.caption("Demo only: no authentication. Do not upload confidential documents.")
file = st.file_uploader("Upload PDF, TXT or Markdown", type=["pdf", "txt", "md"])
if st.button("Index document", disabled=file is None):
    try:
        res = requests.post(f"{API}/ingest", files={"file": (file.name, file.getvalue())}, timeout=180)
        res.raise_for_status()
        st.success(res.json())
    except requests.RequestException as exc:
        st.error(str(exc))
question = st.text_input("Ask a question about indexed documents")
if st.button("Ask", disabled=not question.strip()):
    try:
        res = requests.post(f"{API}/ask", json={"question": question}, timeout=240)
        res.raise_for_status()
        data = res.json()
        st.write(data["answer"])
        with st.expander("Retrieved sources"):
            for item in data["sources"]:
                st.markdown(f"**{item['filename']}**, chunk {item['chunk_index']}, similarity {item['similarity']}")
                st.write(item["content"])
    except requests.RequestException as exc:
        st.error(str(exc))
