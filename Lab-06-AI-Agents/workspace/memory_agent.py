import ast
import json
import operator
import re
import sqlite3
from datetime import datetime

from langchain_core.messages import (AIMessage, HumanMessage, SystemMessage,
                                     ToolMessage)
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

DB_PATH = "student_memory.db"
MODEL = "llama3.2:3b"
llm = ChatOllama(model=MODEL, temperature=0)
extractor = ChatOllama(model=MODEL, temperature=0, format="json")



def init_db():
    with sqlite3.connect(DB_PATH) as c:
        c.execute("""CREATE TABLE IF NOT EXISTS memories (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        fact TEXT UNIQUE,
                        created_at TEXT)""")


def save_memory(fact: str):
    with sqlite3.connect(DB_PATH) as c:
        c.execute("INSERT OR IGNORE INTO memories (fact, created_at) VALUES (?, ?)",
                  (fact, datetime.now().isoformat(timespec="seconds")))


def all_memories() -> list[str]:
    with sqlite3.connect(DB_PATH) as c:
        return [r[0] for r in c.execute("SELECT fact FROM memories ORDER BY id")]


def extract_memories(user_text: str) -> list[str]:
    
    if user_text.strip().endswith("?"):         
        return []
    prompt = (
        "Extract durable personal facts the USER states about themselves "
        "(name, degree, interests, goals, preferences). Write each as a short "
        "sentence such as \"The user's name is Alex.\" Ignore greetings, "
        "questions and small talk. Reply ONLY with JSON: {\"facts\": [\"...\"]}. "
        "If there is nothing to save reply {\"facts\": []}.\n\n"
        f"User message: {user_text}"
    )
    try:
        data = json.loads(extractor.invoke(prompt).content)
        return [f.strip() for f in data.get("facts", []) if isinstance(f, str) and f.strip()]
    except Exception:
        return []


_STOP = {"what", "who", "whom", "which", "the", "and", "for", "with", "about",
         "you", "your", "are", "was", "does", "did", "can", "tell", "know",
         "remember", "my", "mine", "his", "her", "its", "our", "have", "has"}


@tool
def search_student_memory(query: str) -> str:
   
    words = [w for w in re.findall(r"[a-z0-9']+", query.lower())
             if len(w) > 2 and w not in _STOP]
    hits = [f for f in all_memories() if any(w in f.lower() for w in words)]
    return "\n".join(hits) if hits else "No matching memories found."



_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _safe_eval(expr: str):
    def _ev(n):
        if isinstance(n, ast.Expression):
            return _ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](_ev(n.left), _ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](_ev(n.operand))
        raise ValueError("unsupported expression")
    return _ev(ast.parse(expr, mode="eval"))


@tool
def calculate(expression: str) -> str:
    
    try:
        return str(_safe_eval(expression.replace("×", "*").replace("÷", "/").replace(" ", "")))
    except Exception as e:
        return f"Could not calculate '{expression}': {e}"



def chat_loop(tools, system_prompt: str, title: str, max_history: int = 12,
              fallback_rules=None):
    init_db()
    tool_map = {t.name: t for t in tools}
    llm_tools = llm.bind_tools(tools)
    history = []                                   
    working = {"last_tool": None, "last_result": None}   

    print("=" * 36)
    print(f" {title}\n SHORT-TERM MEMORY\n LONG-TERM SQLITE MEMORY\n WORKING MEMORY")
    print("=" * 36)

    while True:
        user = input("\nYou: ").strip()
        if user.lower() in {"exit", "quit"}:
            break
        if not user:
            continue

        
        facts = extract_memories(user)
        if facts:
            print("\n[NEW MEMORIES DETECTED]")
            for f in facts:
                save_memory(f)
                print("[SAVED]", f)
        else:
            print("\n[MEMORY] No new information to save.")

        history.append(HumanMessage(user))
        wm = ""
        if working["last_tool"]:
            wm = (f"\n\nWorking memory: last tool used = {working['last_tool']}; "
                  f"its result = {str(working['last_result'])[:300]}")
        messages = [SystemMessage(system_prompt + wm), *history]

        answer = "Sorry, I could not finish that request."
        used = set()
        for _ in range(5):
            ai = llm_tools.invoke(messages)
            if not ai.tool_calls:
               
                forced = next((tn for kws, tn in (fallback_rules or [])
                               if tn not in used and any(k in user.lower() for k in kws)), None)
                if forced is None:
                    messages.append(ai)
                    answer = ai.content
                    break
                print(f"\n[FALLBACK] The model skipped '{forced}', so it is called automatically.")
                ai = AIMessage(content="", tool_calls=[{
                    "name": forced, "args": {"query": user},
                    "id": f"fallback_{forced}", "type": "tool_call"}])
            messages.append(ai)
            for call in ai.tool_calls:
                print(f"\n[TOOL SELECTED] {call['name']}")
                print(f"[TOOL ARGUMENTS] {call['args']}")
                fn = tool_map.get(call["name"])
                result = fn.invoke(call["args"]) if fn else f"Unknown tool {call['name']}"
                print(f"[TOOL RESULT] {result}")
                working.update(last_tool=call["name"], last_result=result)
                used.add(call["name"])
                messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

        history.append(AIMessage(answer))
        del history[:-max_history]                 
        print("\n[SHORT-TERM MEMORY] Conversation updated.")
        print(f"\nAgent: {answer}")


PROMPT = (
    "You are a friendly student assistant.\n"
    "- Use the calculate tool for any arithmetic.\n"
    "- Use search_student_memory when the user asks about personal details they "
    "told you before (name, degree, interests, goals).\n"
    "- For greetings and general chat, answer directly WITHOUT tools.\n"
    "Never invent personal facts. If memory returns nothing, say you don't know yet."
)

if __name__ == "__main__":
    chat_loop([calculate, search_student_memory], PROMPT, "INTELLIGENT STUDENT AI AGENT")