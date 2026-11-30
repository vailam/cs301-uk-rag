
# CS301: University Rules Question Answering Assistant

A retrieval-augmented generation (RAG) assistant for answering questions about official University of Kentucky academic policies.

## Project overview

The system retrieves relevant passages from university policy documents and uses Qwen2.5-3B-Instruct to generate concise, evidence-supported answers.

We will compare:
1. Fixed-refusal baseline
2. Language model without retrieval
3. BM25 retrieval + language model
4. Embedding-only retrieval + language model
5. Hybrid BM25/embedding retrieval + language model

## Project structure

- `data/policies/` - Original policy PDFs
- `data/policies_manifest.csv` - Source URLs and SHA-256 hashes
- `data/processed/pages.jsonl` - Extracted PDF pages
- `data/processed/chunks.jsonl` - Searchable passages
- `data/questions/` - Evaluation questions and reference answers
- `src/extract.py` - PDF extraction and text cleaning
- `src/chunk.py` - Sentence-aware token chunking
- `tests/` - Automated tests

## Setup

Use Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Preparing the corpus

Download the ten selected UK policy PDFs into `data/policies/`.

Then run:

```powershell
python -m src.extract
python -m src.chunk
```

The pipeline extracts document text, applies document-specific corrections for known PDF encoding errors, and splits the text into passages.

The selected corpus currently contains:
- 10 policy documents
- 45 PDF pages
- Approximately 17,510 extracted words
- 243 searchable passages

## Passage format

Each line of `chunks.jsonl` is a JSON object:

```json
{
  "chunk_id": "grading-p007-c004",
  "document": "grading",
  "source_file": "grading.pdf",
  "page": 7,
  "section": "Repeat Options > Undergraduate",
  "text": "...",
  "embedding_text": "...",
  "token_count": 176
}
```

The example illustrates the schema; passage text and token counts vary.

Document and page metadata are used for citations.

Section detection is currently heuristic. Some labels may be incomplete or incorrectly carried forward. Section labels must be reviewed before being treated as authoritative.

## Retrieval interface

All retrieval implementations should accept:

- A user question (string)
- The number of results to return (`k`, default 5)

Each result should contain:

- `chunk_id`
- `text`
- `document`
- `page`
- `section` (optional, provisional)
- `score`

Scores are retrieval-system-specific and should not be compared directly across algorithms.

The BM25 and embedding retrievers should both use `chunks.jsonl`.

The hybrid retriever will combine the top 20 candidates from each using reciprocal rank fusion, then return the top five passages.

## Generation interface

The generation component will accept:

- The original question
- A list of retrieved passages

It should return:

- A concise answer
- The identifiers of supporting passages

The model should refuse when the retrieved passages do not contain sufficient evidence.

All model-based approaches should use the same model version, decoding settings, and answer-length constraints.

## Evaluation

The dataset will contain 120 questions:

- 60 single-section questions
- 30 two-section questions
- 30 unanswerable questions

Target split:
- 60 development
- 30 validation
- 30 test

Related questions must stay in the same split to reduce leakage.

Primary metric: fully correct response rate.

Additional metrics:
- Retrieval recall@5
- Both-section retrieval rate
- Correct-refusal rate
- Mistaken-refusal rate
- Citation support
- Median response time

## Current status

Implemented:
- Document collection and version manifest
- PDF text extraction
- Known font-encoding corrections
- Sentence-aware chunking
- Page-level source metadata

Remaining:
- Review residual extraction errors and section labels
- BM25 retrieval
- Embedding retrieval
- Hybrid ranking
- Local Qwen inference
- Evaluation implementation
- Integration and testing
```
