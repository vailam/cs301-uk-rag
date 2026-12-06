import json
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

miniLLM = SentenceTransformer("all-MiniLM-L6-v2")

# Load passages from data/processed/passages.jsonl
def load_passages():
    passages = []
    with open("data/processed/passages.jsonl", "r") as f:
        for line in f:
            passages.append(json.loads(line))
    return passages

# Precompute passage embeddings for dense retrieval
retrieve_passage = load_passages()
passage_embeddings = []
for passage in retrieve_passage:
    passage_embeddings.append(miniLLM.encode([passage["embedding_text"]]))


def retrieve(question, method="hybrid", k=5):
    twenty_candidates = []
    #Implement the different retrieval methods
    #Using an if-else statement to determine which method to use based on the input parameter
    if method == "bm25":    
        #Implement bm25 retrieval
        bm25 = BM25Okapi([passage["text"].lower().split() for passage in retrieve_passage])
        question_tokens = question.lower().split()
        scores = bm25.get_scores(question_tokens)
        for i, score in enumerate(scores):
            twenty_candidates.append({
                "chunk_id": retrieve_passage[i]["chunk_id"],
                "text": retrieve_passage[i]["text"],
                "document": retrieve_passage[i]["document"],
                "source_file": retrieve_passage[i]["source_file"],
                "page": retrieve_passage[i]["page"],
                "section": retrieve_passage[i]["section"],
                "score": score
            })
        #Sort the candidates by score and keep the top 20
        twenty_candidates = sorted(twenty_candidates, key=lambda x: x["score"], reverse=True)[:20]
    elif method == "dense":
        #Implement dense retrieval
        question_embedding = miniLLM.encode([question])
        for passage in retrieve_passage:
            score = cosine_similarity(question_embedding, passage_embeddings)[0][0]
            twenty_candidates.append({
                "chunk_id": passage["chunk_id"],
                "text": passage["text"],
                "document": passage["document"],
                "source_file": passage["source_file"],
                "page": passage["page"],
                "section": passage["section"],
                "score": score
            })
        #Sort the candidates by score and keep the top 20
        twenty_candidates = sorted(twenty_candidates, key=lambda x: x["score"], reverse=True)[:20]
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
        twenty_candidates = sorted(combined_candidates.values(), key=lambda x: x["score"], reverse=True)[:20]
    else:
        #Throw an error if the method is not supported
        raise ValueError("Unsupported retrieval method")
    #Return the top k candidates
    return twenty_candidates[:k]

