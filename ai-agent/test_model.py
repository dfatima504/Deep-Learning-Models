import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

load_dotenv()

client = InferenceClient(
    provider="novita",
    api_key=os.getenv("HF_TOKEN")
)

response = client.chat_completion(
    model="meta-llama/llama-3.1-8b-instruct",
    messages=[
        {"role": "user", "content": "What is the capital of France? Answer in one sentence."}
    ],
    max_tokens=100
)

print(response.choices[0].message.content)