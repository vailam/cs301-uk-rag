# Authors: Hayden Cook

import json
import re
import sys
from pathlib import Path

from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"

# Qwen2.5-3B-Instruct, 4-bit GGUF. Downloaded on first use.
MODEL_REPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
MODEL_PATH = ROOT / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf"

# Same settings for every method so the comarison is accurate
MAX_TOKENS = 320
TEMPERATURE = 0.0


REFUSAL = "INSUFFICIENT_EVIDENCE"
REFUSAL_ANSWER = "I can't answer this from the information available."

# Prompt for no outside information
RAG_PROMPT = """You answer questions about University of Kentucky academic policies.

Use only the provided passages as evidence.
Answer the question directly and concisely.
If one or more passages support an answer, provide that answer.
Not every passage needs to be relevant.
Do not add unsupported information.

If the passages support an answer, respond using this format:
ANSWER: Your answer in at most three sentences.
SOURCES: The exact IDs of passages supporting your answer.

If the passages do not contain sufficient evidence to answer the question, respond only with:
INSUFFICIENT_EVIDENCE"""

# Prompt for any info accessable
BASELINE_PROMPT = f"""You answer questions about University of Kentucky academic policies.
Answer in at most three sentences.
If you are not sure of the actual policy, answer exactly {REFUSAL}

Reply in this format:
ANSWER: <answer>"""

# Local Ollama inference backend
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "uk-rag-qwen"


def ask_model(system_prompt, user_message):
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "stream": False,
        "keep_alive": "30m",
        "options": {
            "num_ctx": 4096,
            "num_predict": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "seed": 0,
        },
    }

    request = Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=180) as response:
        reply = json.load(response)

    return reply["message"]["content"]


def build_result(reply, chunks):
    if not reply.strip() or REFUSAL in reply:
        return {
            "answer": REFUSAL_ANSWER,
            "citations": [],
            "refused": True,
        }

    answer = reply.split("SOURCES:")[0].replace("ANSWER:", "").strip()

    citations = [
        chunk["chunk_id"]
        for chunk in chunks
        if chunk["chunk_id"] in reply
    ]

    return {
        "answer": answer,
        "citations": citations,
        "refused": False,
    }

def generate_answer(question, chunks=None):
    if chunks is None:
        reply = ask_model(BASELINE_PROMPT, f"Question: {question}")
        return build_result(reply, [])

    if not chunks:
        return {
            "answer": REFUSAL_ANSWER,
            "citations": [],
            "refused": True,
        }

    passages = "\n\n".join(
        f"[{chunk['chunk_id']}]\n{chunk['text']}"
        for chunk in chunks
    )

    reply = ask_model(
        RAG_PROMPT,
        f"Passages:\n{passages}\n\nQuestion: {question}",
    )

    return build_result(reply, chunks)
