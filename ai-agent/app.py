import os
import math
import streamlit as st
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from ddgs import DDGS

load_dotenv()

client = InferenceClient(
    provider="novita",
    api_key=os.getenv("HF_TOKEN")
)

# ─── PAGE CONFIG ──────────────────────────────────────────────
st.set_page_config(
    page_title="AI Agent",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Agent with Memory")
st.caption("Powered by LLaMA 3.1 via HuggingFace")
# ─── TOOLS ────────────────────────────────────────────────────
def calculator(expression: str) -> str:
    try:
        result = eval(expression, {"__builtins__": {}}, vars(math))
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"

def web_search(query: str) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
            return "\n".join([r["body"] for r in results])
    except Exception as e:
        return f"Error: {str(e)}"

def read_file(filename: str) -> str:
    try:
        with open(filename, "r") as f:
            return f.read()
    except Exception as e:
        return f"Error: {str(e)}"

# ─── SESSION MEMORY ───────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
    # ─── AGENT FUNCTION ───────────────────────────────────────────
def run_agent(user_input: str) -> str:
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

    st.session_state.chat_history.append({"role": "user", "content": user_input})
    messages = [{"role": "system", "content": system_prompt}] + st.session_state.chat_history

    for _ in range(5):
        response = client.chat_completion(
            model="meta-llama/llama-3.1-8b-instruct",
            messages=messages,
            max_tokens=256
        )
        reply = response.choices[0].message.content

        if "FINAL ANSWER:" in reply:
            final = reply.split("FINAL ANSWER:")[-1].strip()
            st.session_state.chat_history.append({"role": "assistant", "content": final})
            return final

        if "TOOL:" in reply and "INPUT:" in reply:
            tool_name = reply.split("TOOL:")[-1].split("\n")[0].strip()
            tool_input = reply.split("INPUT:")[-1].split("\n")[0].strip()

            if "calculator" in tool_name.lower():
                result = calculator(tool_input)
            elif "web_search" in tool_name.lower():
                result = web_search(tool_input)
            elif "read_file" in tool_name.lower():
                result = read_file(tool_input)
            else:
                result = "Tool not found"

            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": f"Tool result: {result}"})
        else:
            st.session_state.chat_history.append({"role": "assistant", "content": reply})
            return reply

    return "Agent could not complete the task."
# ─── CHAT UI ──────────────────────────────────────────────────
# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask me anything..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get agent response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = run_agent(prompt)
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})

# Sidebar
with st.sidebar:
    st.header("🧠 Memory")
    st.write(f"Messages remembered: {len(st.session_state.chat_history)}")

    st.header("🔧 Tools Available")
    st.write("🧮 Calculator")
    st.write("🔍 Web Search")
    st.write("📁 File Reader")

    if st.button("🗑️ Clear Memory"):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()
        