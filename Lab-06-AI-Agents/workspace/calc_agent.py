import ast
import operator
import os
import platform
import subprocess
import time
from datetime import datetime

import psutil
import pyautogui
import pygetwindow as gw
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama


llm = ChatOllama(model="llama3.2:3b", temperature=0)


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_eval(expr: str):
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
def open_calculator(expression: str) -> str:
   
    expr = (expression.replace("×", "*").replace("÷", "/")
            .replace("x", "*").replace("X", "*").replace(" ", ""))
    try:
        result = safe_eval(expr)
    except Exception as e:
        return f"Could not evaluate '{expression}': {e}"
    print("[EXECUTING] Opening Windows Calculator...")
    subprocess.Popen("calc.exe")
    time.sleep(2)
    wins = gw.getWindowsWithTitle("Calculator")
    if wins:
        try:
            wins[0].activate()
        except Exception:
            pass
        time.sleep(0.5)
    pyautogui.press("esc")                    
    pyautogui.write(expr, interval=0.15)
    pyautogui.press("enter")
    return f"Entered {expr} into Windows Calculator. The result is {result}."


@tool
def get_date_time() -> str:
   
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


@tool
def open_notepad(text: str) -> str:
  
    subprocess.Popen("notepad.exe")
    time.sleep(2)
    pyautogui.write(text, interval=0.03)
    return f"Opened Notepad and wrote: {text}"


@tool
def find_files(directory: str, name_or_extension: str) -> str:
    
    if not os.path.isdir(directory):
        return f"Directory not found: {directory}"
    q = name_or_extension.lower().strip().lstrip("*")
    if q and not q.startswith(".") and q.isalpha() and len(q) <= 4:
        q = "." + q                               
    found = []
    for root, _, files in os.walk(directory):
        for f in files:
            name = f.lower()
            if (name.endswith(q) if q.startswith(".") else q in name):
                found.append(os.path.join(root, f))
    if not found:
        return f"No files matching '{name_or_extension}' in {directory}."
    shown = "\n".join(found[:50])
    more = f"\n... and {len(found) - 50} more" if len(found) > 50 else ""
    return f"Found {len(found)} file(s):\n{shown}{more}"


@tool
def create_text_file(file_path: str, content: str) -> str:
   
    folder = os.path.dirname(file_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Created {file_path} with content: {content}"


@tool
def get_system_info() -> str:
   
    ram = psutil.virtual_memory().total / (1024 ** 3)
    return (f"OS: {platform.system()} {platform.release()} ({platform.version()})\n"
            f"Processor: {platform.processor()}\n"
            f"CPU cores: {psutil.cpu_count(logical=False)} physical / "
            f"{psutil.cpu_count(logical=True)} logical\n"
            f"Memory: {ram:.1f} GB total")



tools = [open_calculator, get_date_time, open_notepad,
         find_files, create_text_file, get_system_info]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = (
    "You are a Windows desktop assistant that can call tools.\n"
    "- For ANY arithmetic call open_calculator with the expression, e.g. '25*4'.\n"
    "- For the date/time call get_date_time.\n"
    "- To write text in Notepad call open_notepad.\n"
    "- To search for files call find_files.\n"
    "- To create a file call create_text_file.\n"
    "- For computer specs call get_system_info.\n"
    "Never do maths yourself. Keep Windows paths exactly as the user typed them. "
    "After a tool result, answer in one short sentence."
)



def run_agent(user_input: str, history: list) -> str:
    history.append(HumanMessage(user_input))
    for _ in range(5):                                   
        ai = llm_with_tools.invoke(history)
        history.append(ai)
        if not ai.tool_calls:                            
            return ai.content
        for call in ai.tool_calls:
            print(f"\n[TOOL SELECTED] {call['name']}")
            print(f"[TOOL ARGUMENTS] {call['args']}")
            fn = tool_map.get(call["name"])
            result = fn.invoke(call["args"]) if fn else f"Unknown tool {call['name']}"
            print(f"[TOOL RESULT] {result}")
            history.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return "Sorry, I could not finish that request."


if __name__ == "__main__":
    print("=== Tool-using agent (type 'exit' to quit) ===")
    history = [SystemMessage(SYSTEM_PROMPT)]
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            print("\nAgent:", run_agent(q, history))