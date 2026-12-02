from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from ingest import get_vectorstore, list_documents

LLM_MODEL = "llama3.2:3b"
TOP_K = 5

PROMPT = ChatPromptTemplate.from_template(
    """You are a university assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say: "I could not find this in the provided documents."
Do not invent facts. Mention the document name when it helps, and use bullet points
or numbered lists for lists of items.

Context:
{context}

Question: {question}

Answer:"""
)


def get_llm() -> ChatOllama:
    return ChatOllama(model=LLM_MODEL, temperature=0)


def _build_filter(sources):
    
    if not sources:
        return None
    if len(sources) == 1:
        return {"source": sources[0]}
    return {"source": {"$in": list(sources)}}


def retrieve(vs, question: str, sources=None, k: int = TOP_K):
    return vs.similarity_search(question, k=k, filter=_build_filter(sources))


def format_context(docs) -> str:
    return "\n\n".join(
        f"[{d.metadata['source']} | page {d.metadata['page']}]\n{d.page_content}"
        for d in docs
    )


def stream_answer(vs, llm, question: str, sources=None, k: int = TOP_K):
    """Return (token generator, retrieved docs)."""
    docs = retrieve(vs, question, sources, k)
    chain = PROMPT | llm
    messages = {"context": format_context(docs), "question": question}

    def tokens():
        for chunk in chain.stream(messages):
            yield chunk.content

    return tokens(), docs


def ask(vs, llm, question: str, sources=None, k: int = TOP_K):
    gen, docs = stream_answer(vs, llm, question, sources, k)
    return "".join(gen), docs


def main():
    vs = get_vectorstore()
    docs_in_store = list_documents(vs)
    if not docs_in_store:
        print("No documents indexed. Put PDFs in ./data and run: python ingest.py")
        return
    print("Indexed documents:", ", ".join(docs_in_store))
    llm = get_llm()
    while True:
        q = input("\nAsk a university question (or exit): ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if not q:
            continue
        answer, docs = ask(vs, llm, q)
        print(f"\nAnswer: {answer}")
        print("\nSources:")
        for s in sorted({f"  - {d.metadata['source']} (page {d.metadata['page']})" for d in docs}):
            print(s)


if __name__ == "__main__":
    main()
