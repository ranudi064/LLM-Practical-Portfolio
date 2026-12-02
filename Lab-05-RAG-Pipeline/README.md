# PUSL 3205 – Lab Sheet 05: RAG-Based University AI Assistant

**Module:** PUSL 3205 – Large Language Models and Generative AI
**Programme:** MSc in Artificial Intelligence

A Retrieval-Augmented Generation (RAG) application that answers questions about university documents (such as a degree programme handbook). It runs fully locally using Python, LangChain, ChromaDB, Ollama and Streamlit, and lets users upload their own PDFs and ask questions about them.

---

## Objective

The objective of this practical activity was to build and run a complete local RAG pipeline and understand how each stage works together:

- Set up a Python virtual environment and install the required libraries (LangChain, ChromaDB, Streamlit, PyMuPDF and others).
- Run a local LLM (**Llama 3.2 3B**) and a local embedding model (**Qwen3 Embedding 0.6B**) through Ollama.
- Ingest university PDF documents: load, split into chunks, embed, and store them in a **ChromaDB** vector database.
- Build a RAG pipeline that retrieves the most relevant chunks for a question and passes them to the LLM as context.
- Create a chat interface (terminal and **Streamlit**) to test the assistant.
- Extend the application so users can **upload their own PDFs** and get answers from them.

### RAG workflow

```
User Query → Retriever (ChromaDB) → Prompt Template (context + question) → LLM (Llama 3.2) → Answer

PDF → Document Loader → Text Splitter → Embeddings (Qwen3) → Vector Store (ChromaDB)
```

---

## Tech Stack

| Component | Tool |
|---|---|
| Language | Python 3.12 |
| Framework | LangChain |
| LLM | Llama 3.2 3B (via Ollama) |
| Embedding model | Qwen3 Embedding 0.6B (via Ollama) |
| Vector database | ChromaDB |
| PDF loading | PyMuPDF |
| User interface | Streamlit |

---

## Project Structure

```
RAG System/
├── ingest.py          # Loads PDFs, splits them, embeds and stores them in ChromaDB
├── rag_pipeline.py    # Terminal-based RAG chat
├── app.py             # Streamlit "University AI Assistant" with PDF upload
├── requirements.txt   # Saved dependencies
└── README.md
```

> Adjust the file names above if yours differ.

---

## Setup and Installation

1. **Install Ollama** and pull the models:
   ```powershell
   ollama pull llama3.2:3b
   ollama pull qwen3-embedding:0.6b
   ollama list
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   py -3.12 -m venv rag_env
   .\rag_env\Scripts\Activate.ps1
   ```

3. **Install the dependencies:**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   Or install them directly:
   ```powershell
   pip install langchain langchain-community langchain-ollama langchain-chroma chromadb streamlit pymupdf python-docx sentence-transformers python-dotenv
   ```

4. **Verify ChromaDB:**
   ```powershell
   python -c "import chromadb; print('ChromaDB installed successfully')"
   ```

---

## How to Run

1. Make sure Ollama is running (`ollama list`, or open `http://localhost:11434`).
2. Ingest the PDFs into the vector database:
   ```powershell
   python ingest.py
   ```
3. Run the app:
   - Terminal chat:
     ```powershell
     python rag_pipeline.py
     ```
   - Streamlit web app:
     ```powershell
     python -m streamlit run app.py
     ```
     Then open `http://localhost:8501`.

### Uploading your own PDFs

1. In the Streamlit sidebar, use **Upload PDF files** to select one or more PDFs.
2. Click **Add to knowledge base**. The files are read, split into chunks, embedded and added to ChromaDB.
3. Ask questions in the chat box. The assistant answers using both the original and the newly uploaded documents.

---

## Screenshots

<!-- Add your screenshots here, for example: -->
<!-- ![Terminal RAG chat](screenshots/terminal_chat.png) -->
<!-- ![Streamlit University AI Assistant](screenshots/streamlit_app.png) -->
<!-- ![PDF upload](screenshots/pdf_upload.png) -->

---

## Observations

**Results**

- The terminal chat and the Streamlit app both returned answers grounded in the university handbook. For example, asked about the main subjects in the Computer Science degree programme, the assistant listed the core modules together with their module codes (such as CS303.3 Computational Theory and CS306.3 Information Assurance and Security).
- For a more general question ("What is computer science?"), the assistant stated that a direct definition was not in the document, then described the programme's aims from the retrieved text. This shows that the model stays close to the retrieved context, but it also shows that the answer quality depends on what the document actually contains.
- After adding the upload feature, questions about newly uploaded PDFs could be answered without re-running the ingestion script.

**Challenges encountered**

- **Broken virtual environment after moving the project:** running `streamlit run app.py` gave a *"Fatal error in launcher: Unable to create process"* error. The `rag_env` folder had been created in a different location (`C:\RAG System`) and later moved into OneDrive, and virtual environments store absolute paths. Running Streamlit with `python -m streamlit run app.py` avoided the broken launcher, and recreating the environment in the new folder and reinstalling from `requirements.txt` fixed it properly.
- **Package name typo in the instructions:** the lab sheet's install command splits `langchain-chroma` across two lines, which can cause an install error if copied literally. It is one package name.
- **Keeping the upload and the retriever consistent:** uploaded PDFs only become searchable if they are added to the same ChromaDB store, using the same embedding model, that the retriever reads from.

**Important observations**

- The 3B model is small, so answers can be partly inferred rather than strictly quoted, especially when the retrieved chunks do not contain the exact answer.
- The first response after starting the app is slower because Ollama has to load the model into memory.
- Retrieval quality depends strongly on how documents are chunked. Fixed-size chunking can split related information (for example a table of modules) across chunks, which can lead to incomplete lists.
- Scanned PDFs without a text layer cannot be read by the loader and would need OCR.

---

## Learning Outcomes

- Understood the full RAG architecture: document loading, text splitting, embedding, vector storage, retrieval, prompt construction and generation.
- Gained hands-on experience running local LLMs and embedding models with **Ollama**.
- Learned to use **LangChain** to connect LLMs with embedding models, vector databases and retrievers.
- Learned to store and query embeddings with **ChromaDB**, including persisting data between runs.
- Built an interactive chat interface with **Streamlit**, including file upload with `st.file_uploader`.
- Practised setting up and troubleshooting Python virtual environments (activation, execution policy, relocated environments, `python -m` usage).
- Recognised the limitations of a basic ("naive") RAG system, such as fixed-size chunking, dense-only retrieval and top-k search. These limitations motivate advanced approaches like hybrid retrieval with reranking, hierarchical chunking, corrective RAG, knowledge graphs and multilingual retrieval.

---



