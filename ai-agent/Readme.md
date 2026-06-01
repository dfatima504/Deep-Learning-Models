# 🤖 AI Agent with Memory

An intelligent AI agent built with LLaMA 3.1 and HuggingFace that can use tools and remember conversations.

## Features
- 🧮 Calculator — solves math problems
- 🔍 Web Search — finds current information
- 📁 File Reader — reads text files
- 🧠 Memory — remembers full conversation history
- 💬 Chat UI built with Streamlit

## Tech Stack
- LLaMA 3.1 8B via HuggingFace Inference API
- Streamlit
- DuckDuckGo Search
- Python

## How to Run
1. Clone the repo
2. Install dependencies: `pip install -r requirements.txt`
3. Add your HuggingFace token to `.env`
4. Run: `streamlit run app.py`