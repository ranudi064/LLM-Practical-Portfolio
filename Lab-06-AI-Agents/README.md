# Lab Sheet 06: Building a Tool-Using AI Agent with Ollama

**Module:** PUSL 3205 - Large Language Models and Generative AI
**Name:** `<your name>`
**Student ID:** `<your student ID>`

---

## Objective

The objective of this practical was to build a local, tool-using AI agent with **Ollama** (`llama3.2:3b`) and **LangChain**, and to extend it step by step into a more capable assistant. The lab covered:

- **Part A - Tool-using agent:** a calculator agent that opens Windows Calculator and types the calculation automatically, extended with Date/Time, Notepad, File Search, File Creation and System Information tools.
- **Part B - Agent memory:** short-term, long-term (SQLite) and working memory, so the agent can remember user details such as their name across sessions.
- **Part C - RAG-powered agent:** a Retrieval-Augmented Generation tool that answers questions from a university handbook PDF.
- **Part D - Google Calendar integration:** tools to check today's schedule and create new events using OAuth 2.0 and the Google Calendar API.
- **Part E - n8n workflow automation:** running n8n locally in Docker and building a no-code AI agent workflow with a local Ollama model and Google Calendar tools.

---

## Project Structure

```
Lab6_AI_Agent/
├── part_a_tools_agent.py   # Part A: calculator + multi-tool agent
├── memory_agent.py         # Part B: agent with SQLite memory
├── rag_agent.py            # Part C: agent with RAG search tool
├── calendar_agent.py       # Part D: agent with Google Calendar tools
├── data/                   # University handbook PDF(s) used by RAG
├── student_memory.db       # SQLite long-term memory (local only)
├── rag_index.pkl           # Cached RAG index (local only)
└── README.md
```

> **Note:** `credentials.json`, `token.json` and `student_memory.db` are not committed to the repository. See the Security section below.

---

## Tools Implemented

| Part | Agent | Tools |
|------|-------|-------|
| A | `part_a_tools_agent.py` | Calculator, Date and Time, Notepad, File Search, File Creation, System Information |
| B | `memory_agent.py` | Calculator, Memory Search |
| C | `rag_agent.py` | Calculator, Memory Search, University Knowledge (RAG) Search |
| D | `calendar_agent.py` | Calculator, Memory Search, RAG Search, Get Today's Schedule, Create Calendar Event |

---

## Setup and Run

### Prerequisites
- Python 3.10+ and Ollama installed
- Models pulled:
  ```powershell
  ollama pull llama3.2:3b
  ollama pull qwen3-embedding:0.6b
  ```

### Environment
```powershell
python -m venv rag_env
.\rag_env\Scripts\Activate.ps1
pip install langchain langchain-ollama pyautogui pygetwindow psutil numpy scikit-learn pypdf langchain-community tzdata google-api-python-client google-auth-oauthlib google-auth-httplib2
```

### Run each part
```powershell
python part_a_tools_agent.py   # Part A
python memory_agent.py         # Part B
python rag_agent.py            # Part C
python calendar_agent.py       # Part D
```

Type questions at the `You:` prompt (not in PowerShell).

### Google Calendar (Part D)
1. Create a project in Google Cloud and enable the **Google Calendar API**.
2. Create an **OAuth client ID** (Desktop app) and add your Gmail as a **test user**.
3. Download the JSON file, rename it `credentials.json` and place it in the project folder.
4. On first run a browser window opens for sign-in. A `token.json` file is then created automatically.

### n8n (Part E)
```powershell
docker volume create n8n_data
docker run -d --name n8n --restart unless-stopped -p 5678:5678 -e GENERIC_TIMEZONE=Asia/Colombo -e TZ=Asia/Colombo -e N8N_ENFORCE_SETTINGS_FILE_PERMISSIONS=true -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
```
Open `http://localhost:5678` and set the Ollama base URL to `http://host.docker.internal:11434`.

---

## Test Queries

| No. | Query | Expected Tool |
|-----|-------|---------------|
| 1 | Calculate 25 × 4 | Calculator |
| 2 | What is the date today? | Date and Time |
| 3 | Open Notepad and write Hello Students | Notepad |
| 4 | Find all PDF files in `<folder>` | File Search |
| 5 | Create a file called test.txt in `<folder>` with Hello World | File Creation |
| 6 | Show my computer specifications | System Information |
| 7 | My name is Alex. / What is my name? | Memory |
| 8 | What are the main subjects in the Computer Science degree program? | RAG Search |
| 9 | What's on my schedule today? | Get Today's Schedule |
| 10 | Create an event called Meeting tomorrow at 10 AM | Create Calendar Event |

---

## Observations

### Results
- **Part A:** The agent selected the correct tool for each query. For calculations, Windows Calculator opened and the expression was typed automatically with `pyautogui`. The Date/Time, Notepad, File Search, File Creation and System Information tools all worked as expected.
- **Part B:** The agent saved personal details (such as the user's name) to SQLite and retrieved them with the memory search tool. The information persisted after restarting the program, which shows the difference between short-term conversation context and long-term memory.
- **Part C:** For handbook questions the agent called the RAG search tool and returned relevant passages from the university handbook PDF, with the source file and page number shown.
- **Part D:** After OAuth authorisation, the agent could read today's events and create new events in Google Calendar, which were visible in the calendar itself.
- **Part E:** n8n ran locally in Docker, connected to the local Ollama model, and used Google Calendar tools through a chat-triggered AI Agent node with Simple Memory.

### Challenges Encountered
- **Environment setup:** `conda` was not available, so a standard `venv` was created and activated instead. The old `D:\MSC AI` paths from the lab sheet did not exist on this machine, so test paths were changed to the project folder.
- **Missing dependencies:** `ModuleNotFoundError` appeared for `psutil` and `numpy`, and `tzdata` was missing, which caused a `ZoneInfoNotFoundError` for `Asia/Colombo` on Windows. All were fixed with `pip install`.
- **Google OAuth token expiry:** the Calendar tool failed with `invalid_grant: Token has been expired or revoked`. Apps in Google "Testing" mode expire refresh tokens after about 7 days. Deleting `token.json` and signing in again fixed it.
- **Running queries in the wrong place:** test queries were typed into PowerShell instead of the agent's `You:` prompt, which caused "command not recognized" errors.

### Important Observations
- A small local model (`llama3.2:3b`) sometimes chooses the wrong tool or passes weak arguments. Clear, direct prompts and a well-written system prompt improved tool selection noticeably.
- Tool descriptions matter: the model decides which tool to call largely from the tool's name and docstring.
- Separating memory into short-term, long-term and working memory makes the agent's behaviour easier to understand and debug.
- Running everything locally keeps data private and costs nothing, but responses are slower and less reliable than larger hosted models.
- The agent can control the user's computer (mouse, keyboard, files), so it should be run carefully and the mouse and keyboard left alone while automation is running.

---

## Learning Outcomes

After completing this lab, I was able to:

- Set up and run a local LLM with **Ollama** and connect it to **LangChain**.
- Define custom **tools** and register them with an LLM using tool/function calling.
- Implement an **agent execution loop**: the model selects a tool, the tool runs, and the result is passed back to the model for the final answer.
- Automate desktop actions (Calculator, Notepad, file operations) using Python libraries such as `pyautogui` and `psutil`.
- Add **persistent memory** to an agent using **SQLite**, and distinguish short-term, long-term and working memory.
- Integrate **RAG** into an agent so it can answer questions from a document knowledge base with source references.
- Use the **Google Calendar API** with **OAuth 2.0**, including the Google Cloud setup, consent screen, test users and token handling.
- Deploy **n8n** with Docker and build a no-code AI agent workflow with a local model, memory and external tools.
- Diagnose and fix common issues such as missing packages, timezone data, expired OAuth tokens and path differences between machines.

---
