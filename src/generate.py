# Authors: Hayden Cook

import json
import re
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from llama_cpp import Llama

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"

# Qwen2.5-3B-Instruct, 4-bit GGUF. Downloaded on first use.
MODEL_REPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
MODEL_PATH = ROOT / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf"

# Same settings for every method so the comarison is accurate
MAX_TOKENS = 160
TEMPERATURE = 0.0


REFUSAL = "INSUFFICIENT_EVIDENCE"
REFUSAL_ANSWER = "I can't answer this from the information available."

# Prompt for no outside information
RAG_PROMPT = f"""You answer questions about University of Kentucky academic policies.
Use ONLY the passages provided. Do not guess or use outside knowledge.
Answer in at most three sentences, including any numbers or deadlines.
If the passages do not contain enough information, answer exactly {REFUSAL}.

Reply in this format:
ANSWER: <answer>
SOURCES: <ids of the passages you used, e.g. grading-p007-c004>"""

# Prompt for any info accessable
BASELINE_PROMPT = f"""You answer questions about University of Kentucky academic policies.
Answer in at most three sentences.
If you are not sure of the actual policy, answer exactly {REFUSAL}

Reply in this format:
ANSWER: <answer>"""

# Holds the loaded model so it is only loaded once.
LOADED = {}

def load_model():
    if "model" not in LOADED:
        if not MODEL_PATH.exists():
            hf_hub_download(
                MODEL_REPO,
                MODEL_PATH.name,
                local_dir=MODEL_PATH.parent,
            )

        LOADED["model"] = Llama(
            model_path=str(MODEL_PATH),
            n_ctx=4096,
            n_gpu_layers=-1,
            verbose=False,
        )

    return LOADED["model"]

def ask_model(system_prompt, user_message):
    reply = load_model().create_chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        seed=0,
    )

    return reply["choices"][0]["messages"]["content"]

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
