import os
import math
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from ddgs import DDGS

load_dotenv()

client = InferenceClient(
    provider="novita",
    api_key=os.getenv("HF_TOKEN")
)

# ─── MEMORY ───────────────────────────────────────────────────
conversation_history = []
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
    # ─── AGENT WITH MEMORY ────────────────────────────────────────
def run_agent(user_input: str) -> str:
    global conversation_history

    system_prompt = (
        "You are a helpful AI assistant with memory and access to these tools:\n"
        "1. calculator(expression) - for math e.g. calculator(34 * 89)\n"
        "2. web_search(query) - to search the web\n"
        "3. read_file(filename) - to read a file\n\n"
        "To use a tool respond EXACTLY like this:\n"
        "TOOL: tool_name\n"
        "INPUT: your input\n\n"
        "After getting the result give your final answer like this:\n"
        "FINAL ANSWER: your answer\n\n"
        "You remember everything from the conversation history."
    )

    # Add user message to memory
    conversation_history.append({"role": "user", "content": user_input})

    # Build messages with full history
    messages = [{"role": "system", "content": system_prompt}] + conversation_history

    for _ in range(5):
        response = client.chat_completion(
            model="meta-llama/llama-3.1-8b-instruct",
            messages=messages,
            max_tokens=256
        )
        reply = response.choices[0].message.content
        print(f"\n🤖 Agent thinking: {reply}")

        if "FINAL ANSWER:" in reply:
            final = reply.split("FINAL ANSWER:")[-1].strip()
            # Save agent response to memory
            conversation_history.append({"role": "assistant", "content": final})
            return final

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
            conversation_history.append({"role": "assistant", "content": reply})
            return reply

    return "Agent could not complete the task."
# ─── CHAT LOOP ────────────────────────────────────────────────
print("🤖 AI Agent with Memory — type 'quit' to exit")
print("─" * 50)

while True:
    user_input = input("\nYou: ")
    if user_input.lower() == "quit":
        print("Goodbye!")
        break

    response = run_agent(user_input)
    print(f"\n✅ Answer: {response}")
    print(f"\n📝 Memory: {len(conversation_history)} messages remembered")