import os
import sys
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prompt import SYSTEM_PROMPT
from llm import stream_chat

load_dotenv()

# Consts

VLLM_URL = os.getenv("VLLM_URL")
client = OpenAI(base_url=f"{VLLM_URL}/v1", api_key="none", max_retries=0)

EXAMPLES = [
    "CREATE TABLE employees (id INTEGER, name TEXT, department TEXT, salary INTEGER)\n\n"
    "What is the average salary in the Sales department?",
    "CREATE TABLE orders (id INTEGER, city TEXT, total REAL, status TEXT)\n\n"
    "How many orders from Jakarta are still pending?",
]


def chat(message: str, history: list[dict]):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": message}]
    try:
        for answer, _ in stream_chat(client, messages):
            yield answer
    except APIConnectionError:
        raise gr.Error(f"Can't reach the model at {VLLM_URL}.")
    except APIStatusError as e:
        raise gr.Error(f"The model returned HTTP {e.status_code}, try again in a moment.")


demo = gr.ChatInterface(
    chat,
    title="SQL assistant",
    description="Paste a CREATE TABLE, then ask a question.",
    examples=EXAMPLES,
)

if __name__ == "__main__":
    demo.launch()
