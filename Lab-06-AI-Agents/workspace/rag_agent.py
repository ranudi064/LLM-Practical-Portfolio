import glob
import os
import pickle

import numpy as np
from langchain_core.tools import tool
from langchain_ollama import OllamaEmbeddings
from pypdf import PdfReader

from memory_agent import calculate, chat_loop, search_student_memory

DATA_DIR = "data"
CACHE_FILE = "rag_index.pkl"
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
_index = None


def _build_index():
    chunks = []
    pdfs = glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    print(f"[RAG] PDFs found in '{DATA_DIR}': {len(pdfs)}")
    for path in pdfs:
        for page_no, page in enumerate(PdfReader(path).pages, start=1):
            text = (page.extract_text() or "").strip()
            for start in range(0, len(text), 800):          
                piece = text[start:start + 1000]
                if piece.strip():
                    chunks.append({"text": piece, "source": path, "page": page_no})
    if not chunks:
        return None
    print(f"[RAG] Embedding {len(chunks)} chunks (first run only, please wait)...")
    vecs = []
    for i in range(0, len(chunks), 32):
        vecs += embeddings.embed_documents([c["text"] for c in chunks[i:i + 32]])
    m = np.array(vecs, dtype="float32")
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    return {"chunks": chunks, "matrix": m}


def get_index():
    global _index
    if _index is None:
        if os.path.exists(CACHE_FILE):
            with open(CACHE_FILE, "rb") as f:
                _index = pickle.load(f)
        else:
            _index = _build_index()
            if _index:
                with open(CACHE_FILE, "wb") as f:
                    pickle.dump(_index, f)
    return _index


@tool
def search_university_knowledge(query: str) -> str:
    
    print(f"\n[EXECUTING] Searching university knowledge for: '{query}'...")
    index = get_index()
    if index is None:
        return ("ERROR: no university documents are loaded. Tell the user you cannot "
                "answer from the university handbook. Do NOT answer from your own knowledge.")
    q = np.array(embeddings.embed_query(query), dtype="float32")
    q /= np.linalg.norm(q)
    top = np.argsort(index["matrix"] @ q)[::-1][:3]
    return "\n\n".join(
        f"Source: {index['chunks'][i]['source']}, Page: {index['chunks'][i]['page']}\n"
        f"{index['chunks'][i]['text']}" for i in top)


PROMPT = (
    "You are an intelligent university student assistant.\n"
    "RULES:\n"
    "1. For ANY question about the university, its programmes, modules, subjects, "
    "library, exams, deadlines, attendance or regulations, you MUST call "
    "search_university_knowledge FIRST. Never answer these from your own knowledge.\n"
    "2. After the tool returns, answer ONLY from its result and mention the source "
    "file and page.\n"
    "3. Only if the tool result has no relevant information, say you could not find "
    "it in the handbook.\n"
    "4. Never invent sources, file names or page numbers.\n"
    "5. Use calculate for arithmetic and search_student_memory for personal details "
    "the user told you earlier.\n"
    "6. For greetings and general chat, answer directly without tools."
)

UNIVERSITY_WORDS = ["university", "handbook", "degree", "programme", "program", "module",
                    "subject", "course", "library", "exam", "deadline", "attendance",
                    "assessment", "coursework", "late submission", "pass mark",
                    "student services", "semester", "fyp", "dissertation", "credit"]

if __name__ == "__main__":
    chat_loop([calculate, search_student_memory, search_university_knowledge],
              PROMPT, "UNIVERSITY RAG AI AGENT",
              fallback_rules=[(UNIVERSITY_WORDS, "search_university_knowledge")])