<div align="center">

#  PUSL3205 — Large Language Models & Generative AI

### Lab Sheets & Practical Work

*From classical NLP to applied LLM product design, transformers, fine-tuning, RAG, and tool-using AI agents*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers%20%7C%20PEFT%20%7C%20TRL-FFD21E?logo=huggingface&logoColor=black)
![LangChain](https://img.shields.io/badge/LangChain-RAG%20%26%20Agents-1C3C3C)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLMs-000000)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-FF6F00)
![n8n](https://img.shields.io/badge/n8n-Workflow%20Automation-EA4B71?logo=n8n&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containers-2496ED?logo=docker&logoColor=white)

</div>

---

## 📖 About

This repository contains my coursework for **PUSL3205 – Large Language Models and Generative AI** (BSc (Hons) Data Science, University of Plymouth). The labs follow a deliberate progression: starting with a traditional machine-learning NLP baseline, using an LLM as a product-development partner to tackle an everyday student problem, then building a transformer from scratch, adapting a pre-trained LLM with parameter-efficient fine-tuning, grounding it with retrieval (RAG), and finally turning it into an **agent** that can use tools, remember context, and run inside automated workflows.

> **Learning path:** Classical NLP → Applied LLM problem solving → Transformer internals → Fine-tuning (LoRA/QLoRA) → RAG → Tool-using agents → Workflow automation

---

## 📑 Table of Contents

- [Lab Overview](#-lab-overview)
- [Lab 01 – Sentiment Analysis with Traditional ML](#lab-01--sentiment-analysis-using-traditional-machine-learning)
- [Lab 02 – AI in Everyday Challenges (The Food Waster)](#lab-02--ai-in-everyday-challenges)
- [Lab 03 – Tiny Transformer Language Model](#lab-03--developing-a-tiny-transformer-language-model)
- [Lab 04 – Fine-Tuning an LLM with LoRA/QLoRA](#lab-04--fine-tuning-an-llm-using-loraqlora)
- [Lab 05 – RAG Architecture](#lab-05--rag-architecture)
- [Lab 06 – Tool-Using AI Agent with Ollama](#lab-06--building-a-tool-using-ai-agent-with-ollama)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)
- [Repository Structure](#-repository-structure)
- [Key Takeaways](#-key-takeaways)
- [Author](#-author)

---

## 🗂 Lab Overview

| Lab | Topic | Core Concepts | Main Tools |
|:---:|-------|---------------|------------|
| **01** | Sentiment Analysis (Traditional ML) | Text preprocessing, Bag-of-Words, TF-IDF, classification metrics | Pandas, NLTK, Scikit-learn |
| **02** | AI in Everyday Challenges (Group 3: The Food Waster) | Prompting, LLM-assisted product development, ideation, prototyping, presenting | LLM chat assistant, mock-up/prototyping tools |
| **03** | Tiny Transformer Language Model | Self-attention, positional embeddings, next-token prediction, perplexity | PyTorch, Hugging Face Datasets, Gradio |
| **04** | LoRA / QLoRA Fine-Tuning | Parameter-efficient fine-tuning, 4-bit quantisation, SFT | Transformers, PEFT, TRL, bitsandbytes |
| **05** | RAG Architecture | Embeddings, vector databases, retrieval, grounded generation | LangChain, Ollama, ChromaDB, Streamlit |
| **06** | Tool-Using AI Agents | Tool calling, agent loop, memory, RAG agents, n8n workflows | LangChain, Ollama, SQLite, n8n, Docker |

---

## Lab 01 — Sentiment Analysis Using Traditional Machine Learning

**Objective:** Practise basic NLP tasks and build a classical sentiment-classification baseline.

**Dataset:** [Sentiment Labelled Sentences (UCI ML Repository)](https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentences)
**Libraries:** Pandas, NumPy, NLTK, Scikit-learn, Matplotlib, Seaborn

### What was covered
1. **Data loading** – downloaded and loaded the labelled sentiment dataset.
2. **Text preprocessing** – lower-casing, removing punctuation/unnecessary characters, trimming extra whitespace, and creating a `clean_text` column; compared original vs. cleaned text.
3. **Exploratory analysis** – inspected positive and negative examples, found the most frequent words, and observed how vocabulary differs between sentiment classes.
4. **Feature extraction** – train/test split and a **Bag-of-Words** representation (TF-IDF covered in the lab topic).
5. **Modelling** – trained classical ML classifiers (e.g. **SVM**, **Logistic Regression**).
6. **Evaluation** – **Accuracy, Precision, Recall, and F1-score**.
7. **Inference** – tested the trained model on new, unseen sentences.

---

## Lab 02 — AI in Everyday Challenges

**Objective:** Apply LLMs to a real everyday challenge faced by university students, building critical thinking, problem-solving, and creativity while learning how to use AI in a real-world situation.

**Format:** Group activity — each group tackles one student problem, using an LLM as its **product-development partner**.

### 🍽 My Group — Group 3: The Food Waster

**Problem:** Students often buy more food than they can eat, forget what they have stored, or throw away leftovers because they don't know what to do with them. At the same time, other students may be looking for affordable food.

**Challenge:** Design a product or service that helps reduce unnecessary food waste.

### Required deliverables

| Deliverable | Description |
|-------------|-------------|
|  **Product concept** | The core idea and how it tackles food waste among students |
|  **Name** | Product / service name |
|  **Key features** | What the product does and how the LLM supports it |
|  **Target user** | Who the product is designed for |
|  **Visual prototype / mock-up** | Visual representation of the product |

<!-- Add your product name, concept summary, key features, and a mock-up image here, e.g. ![Mock-up](Lab02_Everyday_Challenges/mockup.png) -->

### Final presentation
- **2–3 minutes** per group
- Covers the **problem**, the **product**, the **development process**, and **how LLMs were used**

### Other group topics in this lab
The Forgetful Student · The Distracted Student · The Dehydrated Student · The Busy Student · The Plastic Problem · The Overloaded Student · The Budget-Challenged Student

---

## Lab 03 — Developing a Tiny Transformer Language Model

**Objective:** Understand how a GPT-style language model works by building a small one end to end.

**Dataset:** [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) (Hugging Face)

### What was covered
1. **Dataset exploration** – displayed sample stories; examined text length and structure.
2. **Preprocessing** – selected a small subset and tokenised at character level (or with a tokenizer).
3. **Training data** – built input/target sequences for **next-token prediction**.
4. **Architecture** – implemented the core transformer components:
   - Token embeddings and positional embeddings
   - **Masked multi-head self-attention**
   - Feed-forward layers
   - Residual connections and layer normalisation
5. **Training** – cross-entropy loss, back-propagation, and optimiser updates.
6. **Monitoring** – recorded and plotted training/validation loss curves.
7. **Evaluation** – validation loss and **perplexity**.
8. **Generation** – generated stories from a prompt such as *"Once upon a time"*.
9. **Experimentation** – varied the number of layers, attention heads, and epochs, and observed the effect on loss and generated text.
10. **Persistence** – saved model parameters and configuration for later generation.
11. **Optional** – a chat window built with **Gradio**.

**Discussion:** the mechanisms that improve model performance (e.g. attention, residual connections, layer normalisation, depth/width of the model, and training duration).

---

## Lab 04 — Fine-Tuning an LLM using LoRA/QLoRA

**Objective:** Adapt a small instruction-tuned LLM to a specific domain using parameter-efficient fine-tuning.

**Candidate models:** `Qwen/Qwen2.5-0.5B-Instruct`, `HuggingFaceTB/SmolLM2-360M-Instruct`
**Libraries:** `transformers`, `datasets`, `peft`, `trl`, `accelerate`, `bitsandbytes`

### What was covered
1. **Environment setup** – installed the required libraries.
2. **Hardware check** – identified the available GPU (type and memory) and why GPUs matter for LLM fine-tuning.
3. **Model selection** – chose a small instruction-tuned causal LM compatible with the available GPU.
4. **Custom dataset** – created at least **30 domain-specific Q&A pairs** (e.g. a computer shop) or used a suitable public dataset.
5. **LoRA configuration** – set up adapters with **PEFT**; used **QLoRA (4-bit)** when GPU memory was limited.
6. **Supervised fine-tuning** – trained with TRL's **`SFTTrainer`**.
7. **Comparison** – tested the **original vs. fine-tuned** model on the same questions, including questions **not present in the training data**.

---

## Lab 05 — RAG Architecture

**Objective:** Build a Retrieval-Augmented Generation system that answers questions from PDF documents using a fully local stack.

### Architecture

```
 ┌──────────┐   ┌───────────┐   ┌────────────┐   ┌──────────────┐
 │  PDFs /  │──▶│  Chunking │──▶│ Embeddings │──▶│   ChromaDB   │
 │  Docs    │   │           │   │ (Qwen3-0.6B)│   │ Vector Store │
 └──────────┘   └───────────┘   └────────────┘   └──────┬───────┘
                                                        │ retrieve top-k
 ┌──────────┐   ┌───────────────────────────┐          ▼
 │  Answer  │◀──│ Llama 3.2 3B (via Ollama) │◀── Context + Question
 └──────────┘   └───────────────────────────┘
```

### Stack
| Component | Choice |
|-----------|--------|
| Environment | Python 3.12 virtual environment (`rag_env`) |
| LLM | **Llama 3.2 3B** via **Ollama** |
| Embedding model | **Qwen3 Embedding 0.6B** |
| Vector database | **ChromaDB** |
| Framework | **LangChain** |
| UI | **Streamlit** chat window |

### What was covered
1. Set up the virtual environment and installed dependencies (`langchain`, `langchain-community`, `langchain-ollama`, `langchain-chroma`, `chromadb`, `streamlit`, `pymupdf`, `python-docx`, `sentence-transformers`, `python-dotenv`); saved them to `requirements.txt`.
2. Pulled the local LLM and embedding model with Ollama and verified the service at `http://localhost:11434`.
3. Built the **ingestion pipeline** (`ingest.py`) and the **RAG pipeline** (`rag_pipeline.py`).
4. Built a small chat interface and tested the system.

###  Task
Extend the app to **read multiple PDFs** and allow users to **upload their own PDFs** on demand to get answers from them.

---

## Lab 06 — Building a Tool-Using AI Agent with Ollama

**Objective:** Move from "LLM that answers" to "LLM that acts" — by giving a local model tools, memory, retrieval, and automated workflows.

### Part A — Calculator Agent & Multi-Tool Agent
Built an agent loop with **LangChain + Ollama (`llama3.2:3b`)**: initialise the LLM → define tools → register tools → run the agent execution loop.

| Tool | Description |
|------|-------------|
|  Calculator | Opens the calculator and performs calculations automatically (PyAutoGUI) |
|  Date & Time | Retrieves the current date and time |
|  Notepad | Opens Windows Notepad and writes user-provided text |
|  File Search | Searches for files by name or extension in a directory |
|  File Creation | Creates a text file with user-provided content |
|  System Information | Retrieves OS, processor, and memory information |

**Test queries used**

| # | User query |
|:-:|------------|
| 1 | Calculate 25 × 4 |
| 2 | What is the date today? |
| 3 | Open Notepad and write Hello Students |
| 4 | Find all PDF files in a given folder |
| 5 | Create a file called `test.txt` with "Hello World" |
| 6 | Show my computer specifications |

### Part B — Agent Memory & RAG Agent
- **Memory with SQLite** – lets the agent retain context across turns (e.g. remembering a user's name).
  - *Without memory:* "What is my name?" → *"I don't know your name."*
  - *With memory:* "What is my name?" → *"Your name is Alex."*
- **Agent v1:** Calculator Tool + Memory Search Tool.
- **Agent v2 (RAG-powered):** Calculator + Memory Search + **RAG Search Tool** (university knowledge base from Lab 05).
- **Google Calendar tools:** create new events and check today's schedule (Google API + OAuth).

### Part C — Workflow Automation with n8n
- Ran **n8n** locally with **Docker** (persistent volume, `Asia/Colombo` timezone) on port `5678`.
- Built an **AI Agent workflow** connected to a local **Ollama chat model**, with a custom system instruction.
- Configured **Google Calendar** tools: *get events* and *create event*.

###  Exercise — Intelligent University Assistant
Design a system that:
- Receives requests through a **chat interface**
- Understands intent with an **AI Agent**
- Retrieves university information using **RAG**
- Checks **Google Calendar** availability
- Creates calendar events **after approval**
- Reads and updates student records in **Google Sheets**
- Generates documents with **Google Docs**
- Sends notifications via **Gmail**

**Further project ideas explored:** Weather Notification System · GitHub Activity Monitor · Currency Rate Monitoring · Multi-agent University Assistant · Automated Research Monitoring

---

## 🛠 Tech Stack

| Category | Tools |
|----------|-------|
| **Language** | Python 3.12 |
| **Classical ML / NLP** | Pandas, NumPy, NLTK, Scikit-learn, Matplotlib, Seaborn |
| **Deep Learning** | PyTorch, Hugging Face Transformers & Datasets |
| **Fine-tuning** | PEFT (LoRA/QLoRA), TRL (`SFTTrainer`), bitsandbytes, Accelerate |
| **RAG** | LangChain, ChromaDB, Sentence-Transformers, PyMuPDF, python-docx |
| **Local LLM runtime** | Ollama (Llama 3.2 3B, Qwen3 Embedding 0.6B) |
| **Agents & Automation** | LangChain tools, SQLite, n8n, Docker, Google Calendar/Sheets/Docs/Gmail APIs |
| **UI** | Gradio, Streamlit |

---

##  Getting Started

### Prerequisites
- Python **3.12**
- [Ollama](https://ollama.com/) installed and running
- [Docker](https://www.docker.com/) (for the n8n section of Lab 06)
- A CUDA-capable GPU is recommended for Labs 03–04 (Google Colab also works)

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. Create and activate a virtual environment
python -m venv rag_env

# Windows (PowerShell)
.\rag_env\Scripts\Activate.ps1
# macOS / Linux
source rag_env/bin/activate

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Pull the local models (Labs 05–06)

```bash
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

Verify Ollama is running at <http://localhost:11434>.

### Run n8n locally (Lab 06)

```bash
docker volume create n8n_data

docker run -d --name n8n --restart unless-stopped -p 5678:5678 \
  -e GENERIC_TIMEZONE=Asia/Colombo -e TZ=Asia/Colombo \
  -e N8N_ENFORCE_SETTINGS_FILE_PERMISSIONS=true \
  -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
```

Then open <http://localhost:5678/>.

>  **Note:** Some Lab 06 tools (Notepad, calculator automation via PyAutoGUI) are **Windows-specific**.

---

##  Repository Structure

```
.
├── README.md
├── requirements.txt
├── Lab01_Sentiment_Analysis/
│   └── sentiment_analysis.ipynb
├── Lab02_Everyday_Challenges/
│   ├── product_concept.md
│   ├── mockup.png
│   └── presentation.pdf
├── Lab03_Tiny_Transformer/
│   └── tiny_transformer.ipynb
├── Lab04_LoRA_QLoRA/
│   └── lora_finetuning.ipynb
├── Lab05_RAG/
│   ├── ingest.py
│   ├── rag_pipeline.py
│   └── app.py
└── Lab06_AI_Agents/
    ├── calculator_agent.py
    ├── multi_tool_agent.py
    ├── memory_agent.py
    ├── rag_agent.py
    └── n8n_workflows/
```

> Adjust folder and file names to match your actual repository.

---

##  Key Takeaways

- **Baselines matter** – a TF-IDF/BoW + linear model is a strong, interpretable starting point before reaching for deep learning.
- **LLMs as a creative partner** – good prompting can speed up ideation, feature design, and prototyping for real-world problems like food waste.
- **Transformers demystified** – building attention, embeddings, and the training loop by hand clarifies how LLMs actually predict text.
- **Efficient adaptation** – LoRA/QLoRA makes it possible to specialise an LLM on modest hardware by training only a small set of adapter weights.
- **Grounding reduces hallucination** – RAG lets a model answer from your own documents rather than from memory alone.
- **Agents = LLM + tools + memory** – tool calling, persistent memory, and workflow automation turn a chatbot into something that can act.
- **Local-first AI** – Ollama and ChromaDB show how a complete private AI stack can run on a personal machine.

---


</div>
