# agent.py - will be filled manually
import os
import math
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from duckduckgo_search import DDGS
from duckduckgo_search import DDGS
from ddgs import DDGS

load_dotenv()

client = InferenceClient(
    provider="novita",
    api_key=os.getenv("HF_TOKEN")
)
# ─── TOOL 1: Calculator ───────────────────────────────────────
def calculator(expression: str) -> str:
    try:
        result = eval(expression, {"__builtins__": {}}, vars(math))
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"

# ─── TOOL 2: Web Search ───────────────────────────────────────
def web_search(query: str) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
            return "\n".join([r["body"] for r in results])
    except Exception as e:
        return f"Error: {str(e)}"

# ─── TOOL 3: File Reader ──────────────────────────────────────
def read_file(filename: str) -> str:
    try:
        with open(filename, "r") as f:
            return f.read()
    except Exception as e:
        return f"Error: {str(e)}"
    # ─── AGENT LOGIC ──────────────────────────────────────────────
def run_agent(user_input: str) -> str:
    system_prompt = (
        "You are a helpful AI assistant with access to these tools:\n"
        "1. calculator(expression) - for math e.g. calculator(34 * 89)\n"
        "2. web_search(query) - to search the web\n"
        "3. read_file(filename) - to read a file\n\n"
        "To use a tool respond EXACTLY like this:\n"
        "TOOL: tool_name\n"
        "INPUT: your input\n\n"
        "After getting the result give your final answer like this:\n"
        "FINAL ANSWER: your answer"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input}
    ]

    for _ in range(5):
        response = client.chat_completion(
            model="meta-llama/llama-3.1-8b-instruct",
            messages=messages,
            max_tokens=256
        )
        reply = response.choices[0].message.content
        print(f"\n🤖 Agent thinking: {reply}")

        if "FINAL ANSWER:" in reply:
            return reply.split("FINAL ANSWER:")[-1].strip()

        if "TOOL:" in reply and "INPUT:" in reply:
            tool_name = reply.split("TOOL:")[-1].split("\n")[0].strip()
            tool_input = reply.split("INPUT:")[-1].split("\n")[0].strip()
            print(f"🔧 Using tool: {tool_name} | Input: {tool_input}")

            if "calculator" in tool_name.lower():
                result = calculator(tool_input)
            elif "web_search" in tool_name.lower():
                result = web_search(tool_input)
            elif "read_file" in tool_name.lower():
                result = read_file(tool_input)
            else:
                result = "Tool not found"

            print(f"✅ Tool result: {result}")
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": f"Tool result: {result}"})
        else:
            return reply

    return "Agent could not complete the task."
# ─── TEST IT ──────────────────────────────────────────────────
print("\n--- Test 1: Calculator ---")
print(run_agent("What is 34 * 89?"))

print("\n--- Test 2: Web Search ---")
print(run_agent("What is the latest version of Python?"))
