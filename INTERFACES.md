# Component Interfaces

All components should be implemented inside src/.
Run commands from the repository root.

## Ben - Retrieval (src/retrieve.py)

Implement:

    retrieve(question, method="hybrid", k=5)

Supported methods:
- "bm25": keyword search
- "dense": MiniLM embedding search
- "hybrid": reciprocal rank fusion

Load passages from data/processed/chunks.jsonl.

Return a list of dictionaries, ordered from most to least relevant.
Preserve the original passage fields and add a numeric score.

Required fields:
- chunk_id
- text
- document
- source_file
- page
- section
- score

For hybrid retrieval, combine the top 20 candidates from
each retrieval method using reciprocal rank fusion.

Use all-MiniLM-L6-v2 for embeddings.
Use the embedding_text field when embedding passages.

## Hayden - Generation (src/generate.py)

Implement:

    generate_answer(question, chunks=None)

When chunks are provided, answer using only those passages.
Cite supporting passages using their chunk IDs.
Refuse if the passages contain insufficient evidence.

When chunks is None, generate an answer without retrieval.
This is our no-retrieval baseline.
An empty list is not the same as None.

Return a dictionary containing:
- answer: string
- citations: list of chunk IDs
- refused: boolean

Use Qwen2.5-3B-Instruct.

Generation can be developed independently by loading sample
passages directly from data/processed/chunks.jsonl.

## YeBin - Evaluation (src/evaluate.py)

Prepare the combined question dataset and evaluation workflow.

Support five experimental methods:
- refusal
- no_retrieval
- bm25
- dense
- hybrid

For each experimental run, record:
- question_id
- method
- answer
- citations
- refused
- retrieved_chunk_ids
- latency_seconds

Prepare results for human grading against reference answers.

The evaluation workflow can initially use mock responses.
Final integration will connect it to the actual system.

## Integration

Owen will coordinate integration between these components.

Record any additional dependencies and installation commands.
Discuss interface changes before modifying shared contracts.
Avoid editing another member's component without coordination.
