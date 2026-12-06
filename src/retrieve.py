import json
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

miniLLM = SentenceTransformer("all-MiniLM-L6-v2")

# Load passages from data/processed/chunks.jsonl
def load_passages():
    passages = []
    with open("data/processed/chunks.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            passages.append(json.loads(line))
    return passages

# Precompute passage embeddings for dense retrieval
retrieve_passage = load_passages()
passage_embeddings = miniLLM.encode(
    [passage["embedding_text"] for passage in retrieve_passage],
    show_progress_bar=True
)
bm25 = BM25Okapi([
    passage["text"].lower().split()
    for passage in retrieve_passage
])


def retrieve(question, method="hybrid", k=5):
    twenty_candidates = []
    #Implement the different retrieval methods
    #Using an if-else statement to determine which method to use based on the input parameter
    if method == "bm25":
        #Implement bm25 retrieval
        question_tokens = question.lower().split()
        scores = bm25.get_scores(question_tokens)
        for i, score in enumerate(scores):
            twenty_candidates.append({
                **retrieve_passage[i],
                "score": float(score)
            })
        #Sort the candidates by descending score
        twenty_candidates = sorted(twenty_candidates, key=lambda x: x["score"], reverse=True)
    elif method == "dense":
        #Implement dense retrieval
        question_embedding = miniLLM.encode([question])
        scores = cosine_similarity(question_embedding, passage_embeddings)[0]
        for passage, score in zip(retrieve_passage, scores):
            twenty_candidates.append({
                **passage,
                "score": float(score)
            })
        #Sort the candidates by descending score
        twenty_candidates = sorted(twenty_candidates, key=lambda x: x["score"], reverse=True)
    elif method == "hybrid":
        #Implement hybrid retrieval
        bm25_candidates = retrieve(question, "bm25", 20)
        dense_candidates = retrieve(question, "dense", 20)
        # Combine candidates using reciprocal rank fusion
        combined_candidates = {}
        for rank, candidate in enumerate(bm25_candidates):
            if candidate["chunk_id"] not in combined_candidates:
                combined_candidates[candidate["chunk_id"]] = candidate
                combined_candidates[candidate["chunk_id"]]["score"] = 0
            combined_candidates[candidate["chunk_id"]]["score"] += 1 / (rank + 1)

        for rank, candidate in enumerate(dense_candidates):
            if candidate["chunk_id"] not in combined_candidates:
                combined_candidates[candidate["chunk_id"]] = candidate
                combined_candidates[candidate["chunk_id"]]["score"] = 0
            combined_candidates[candidate["chunk_id"]]["score"] += 1 / (rank + 1)

        # Sort combined candidates by score
        twenty_candidates = sorted(combined_candidates.values(), key=lambda x: x["score"], reverse=True)
    else:
        #Throw an error if the method is not supported
        raise ValueError("Unsupported retrieval method")
    #Return the top k candidates
    return twenty_candidates[:k]

