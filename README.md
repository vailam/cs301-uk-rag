# CS301: University Rules Question Answering Assistant

A retrieval-augmented generation (RAG) system for answering questions about official University of Kentucky academic policies.

## Project overview

The system retrieves relevant policy passages and uses Qwen2.5-3B-Instruct to generate evidence-supported answers. The experiment compares five methods:

1. Fixed-refusal baseline
2. Language model without retrieval
3. BM25 retrieval with language model
4. Dense embedding retrieval with language model
5. Hybrid BM25 and dense retrieval with language model

## Project structure

- `data/policies/` - Original policy PDFs
- `data/policies_manifest.csv` - Source URLs and SHA-256 hashes
- `data/processed/pages.jsonl` - Extracted PDF pages
- `data/processed/chunks.jsonl` - Searchable passages
- `data/questions/` - Evaluation questions and reference answers
- `src/extract.py` - PDF extraction and text cleaning
- `src/chunk.py` - Sentence-aware token chunking
- `src/retrieve.py` - BM25, dense, and hybrid retrieval
- `src/generate.py` - Answer generation through Ollama
- `src/run_evaluation.py` - Experimental evaluation runner
- `results/` - Experimental responses
- `tests/` - Automated tests

## Setup

Use Python 3.13 and install Ollama from https://ollama.com/.

Run the following commands from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Preparing the corpus

The corpus contains ten official UK academic policy documents, covering 45 PDF pages and approximately 17,510 extracted words.

To regenerate the processed corpus, place the original policy PDFs in `data/policies/` and run:

```powershell
python -m src.extract
python -m src.chunk
```

The preprocessing pipeline extracts document text, applies corrections for known PDF encoding errors, and splits the text into 243 searchable passages.

Each passage has a unique chunk identifier, document name, page number, section label, passage text, embedding text, and token count.

Section detection is heuristic. Some extracted text and section labels may contain residual errors.

## Model setup

The generation model is Qwen2.5-3B-Instruct using Q4_K_M GGUF quantization.

Download the model:

```powershell
python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='Qwen/Qwen2.5-3B-Instruct-GGUF', filename='qwen2.5-3b-instruct-q4_k_m.gguf', local_dir='models')"
```

Import the model into Ollama:

```powershell
'FROM ./qwen2.5-3b-instruct-q4_k_m.gguf' | Set-Content -Encoding ASCII models/Modelfile
ollama create uk-rag-qwen -f models/Modelfile
```

Ensure Ollama is running before executing the generation or evaluation components.

The generation component communicates with the local Ollama API at `http://localhost:11434/api/chat`.

## Retrieval

BM25 uses keyword-based retrieval with lowercase whitespace tokenization.

Dense retrieval uses the all-MiniLM-L6-v2 sentence transformer model and cosine similarity.

Hybrid retrieval combines the top 20 results from each retrieval method using reciprocal rank fusion.

Each retrieval-assisted experimental condition provides the five highest-ranked passages to the generation model.

The retrieval interface is:

```python
retrieve(question, method="hybrid", k=5)
```

## Generation

The generation interface is:

```python
generate_answer(question, chunks=None)
```

The function returns an answer, supporting chunk identifiers, and a refusal indicator.

When passages are supplied, the model is instructed to use only those passages as evidence and refuse when evidence is insufficient. Without retrieval, the model answers using its existing knowledge or refuses when uncertain.

All model-based experimental conditions use the same model weights and decoding settings:

- Context window: 4096 tokens
- Maximum generated tokens: 320
- Temperature: 0
- Seed: 0

The experiment was executed using an NVIDIA GeForce RTX 4060 and Ollama 0.40.19.

## Evaluation

The final dataset contains 120 questions contributed by four group members:

- 75 single-section questions
- 24 two-section questions
- 21 unanswerable questions

The five experimental conditions produce 600 responses.

Run the full evaluation with:

```powershell
python -m src.run_evaluation data/questions/owen_questions.xlsx data/questions/Ben_Questions.xlsx data/questions/hayden_questions.xlsx data/questions/Yebin_questions.xlsx --output results/evaluation.jsonl
```

The evaluation runner saves responses incrementally and supports resuming an interrupted run. Resume an existing output file only when the questions, corpus, model, and experimental settings are unchanged.

Each response includes the question identifier, experimental method, generated answer, citations, refusal indicator, retrieved chunk identifiers, and response latency.

Three questions were used during pilot testing and prompt refinement: DEV001, DEV005, and DEV017. These questions are distinguished from the remaining 117 questions when reporting evaluation performance.

The primary evaluation metric is fully correct response rate. Additional metrics concern refusal behavior, retrieval effectiveness, citation support, and response latency.

## Limitations

The system is limited to the selected academic policy corpus and does not provide authoritative academic advice.

The question categories are unevenly distributed. Some reference answers and extracted policy passages may contain ambiguities or residual errors.

A retrieved passage or valid citation identifier does not necessarily establish that a generated answer is correct.

## Reproducibility

The repository includes the processed corpus, evaluation questions, experimental implementation, and recorded model responses. Model weights and virtual environments are excluded from version control.
