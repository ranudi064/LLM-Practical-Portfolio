import streamlit as st

from ingest import (
    delete_document, get_vectorstore, ingest_folder, ingest_pdf, list_documents,
)
from rag_pipeline import get_llm, stream_answer

st.set_page_config(page_title="University AI Assistant", page_icon="🎓", layout="wide")


@st.cache_resource
def load_resources():
    return get_vectorstore(), get_llm()


vs, llm = load_resources()


with st.sidebar:
    st.header("📚 Knowledge base")

    uploads = st.file_uploader(
        "Upload your own PDFs", type="pdf", accept_multiple_files=True,
        help="Uploaded files are indexed and can be queried immediately.",
    )
    if st.button("➕ Add uploaded PDFs", disabled=not uploads, use_container_width=True):
        for f in uploads:
            with st.spinner(f"Indexing {f.name}..."):
                try:
                    r = ingest_pdf(vs, f.getvalue(), f.name)
                except Exception as e:  # e.g. Ollama not running
                    st.error(f"{f.name}: {e}")
                    continue
            if r["status"] == "added":
                st.success(f"{f.name}: {r['chunks']} chunks indexed")
            elif r["status"] == "duplicate":
                st.info(f"{f.name}: already indexed")
            else:
                st.warning(f"{f.name}: no extractable text (scanned PDF?)")

    if st.button("🔄 Index PDFs in ./data folder", use_container_width=True):
        with st.spinner("Indexing data folder..."):
            for r in ingest_folder(vs):
                st.write(f"{r['filename']}: {r['status']} ({r['chunks']} chunks)")

    st.divider()
    docs = list_documents(vs)
    st.subheader(f"Indexed documents ({len(docs)})")
    if not docs:
        st.caption("No documents yet. Upload a PDF to begin.")
    for name, n in docs.items():
        c1, c2 = st.columns([5, 1])
        c1.caption(f"📄 {name} · {n} chunks")
        if c2.button("🗑", key=f"del_{name}", help=f"Remove {name}"):
            delete_document(vs, name)
            st.rerun()

    selected = st.multiselect(
        "Search only in (empty = all documents)", options=list(docs.keys())
    )
    top_k = st.slider("Chunks retrieved (top-k)", 2, 10, 5)
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


st.title("🎓 University AI Assistant")
st.caption("Ask questions based on university documents - including PDFs you upload.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources):
    with st.expander("📎 Sources"):
        for s in sources:
            st.markdown(f"**{s['source']}** - page {s['page']}")
            st.caption(s["text"])


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])

question = st.chat_input("Ask your university question...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not docs:
            reply, sources = "Please upload at least one PDF first (see the sidebar).", []
            st.markdown(reply)
        else:
            try:
                with st.spinner("Searching documents..."):
                    token_gen, retrieved = stream_answer(
                        vs, llm, question, selected or None, top_k
                    )
                reply = st.write_stream(token_gen)
                sources = [
                    {
                        "source": d.metadata["source"],
                        "page": d.metadata["page"],
                        "text": d.page_content[:400] + "...",
                    }
                    for d in retrieved
                ]
                show_sources(sources)
            except Exception as e:
                reply, sources = (
                    f"⚠️ Error: {e}\n\nMake sure Ollama is running "
                    "(`ollama list`) and both models are pulled.", [],
                )
                st.error(reply)
    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": sources}
    )
