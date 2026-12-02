import hashlib
from collections import defaultdict
from pathlib import Path

import fitz  # PyMuPDF
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


DATA_DIR = Path("data")
CHROMA_DIR = "chroma_db"
COLLECTION = "university_docs"
EMBED_MODEL = "qwen3-embedding:0.6b"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
BATCH_SIZE = 64


def get_vectorstore() -> Chroma:
    
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=OllamaEmbeddings(model=EMBED_MODEL),
        persist_directory=CHROMA_DIR,
    )


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_pdf(data: bytes, filename: str, doc_hash: str) -> list[Document]:
    """Extract text page by page, keeping page numbers as metadata."""
    pages = []
    with fitz.open(stream=data, filetype="pdf") as pdf:
        for page_no, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:  # skip blank / image-only pages
                pages.append(
                    Document(
                        page_content=text,
                        metadata={"source": filename, "page": page_no, "doc_hash": doc_hash},
                    )
                )
    return pages


def split_documents(pages: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(pages)


def ingest_pdf(vs: Chroma, data: bytes, filename: str) -> dict:
    
    doc_hash = file_hash(data)

    
    if vs.get(where={"doc_hash": doc_hash}, limit=1)["ids"]:
        return {"filename": filename, "status": "duplicate", "chunks": 0}

    pages = load_pdf(data, filename, doc_hash)
    if not pages:
        return {"filename": filename, "status": "no_text", "chunks": 0}

    chunks = split_documents(pages)
    ids = [f"{doc_hash}_{i}" for i in range(len(chunks))]
    for start in range(0, len(chunks), BATCH_SIZE):
        vs.add_documents(
            chunks[start:start + BATCH_SIZE], ids=ids[start:start + BATCH_SIZE]
        )
    return {"filename": filename, "status": "added", "chunks": len(chunks)}


def ingest_folder(vs: Chroma, folder: Path = DATA_DIR) -> list[dict]:
   
    folder.mkdir(exist_ok=True)
    results = []
    for pdf_path in sorted(folder.glob("*.pdf")):
        results.append(ingest_pdf(vs, pdf_path.read_bytes(), pdf_path.name))
    return results


def list_documents(vs: Chroma) -> dict[str, int]:
    
    metas = vs.get(include=["metadatas"])["metadatas"]
    counts: dict[str, int] = defaultdict(int)
    for m in metas:
        counts[m["source"]] += 1
    return dict(sorted(counts.items()))


def delete_document(vs: Chroma, filename: str) -> None:
    ids = vs.get(where={"source": filename})["ids"]
    if ids:
        vs.delete(ids=ids)


if __name__ == "__main__":
    store = get_vectorstore()
    results = ingest_folder(store)
    if not results:
        print(f"No PDFs found. Put your PDF files in the '{DATA_DIR}' folder.")
    for r in results:
        print(f"{r['filename']}: {r['status']} ({r['chunks']} chunks)")
    print("\nIndexed documents:", list_documents(store))
