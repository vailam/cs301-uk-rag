import argparse
import json
from pathlib import Path
from time import perf_counter

from openpyxl import load_workbook

METHODS = ["refusal", "no_retrieval", "bm25", "dense", "hybrid"]


def load_questions(files):
    questions = []

    for file in files:
        wb = load_workbook(file, read_only=True, data_only=True)
        ws = wb.worksheets[0]

        for row in ws.iter_rows(min_row=2, values_only=True):
            if not row[2]:
                continue

            questions.append({
                "question_id": str(row[0]).strip(),
                "question_type": str(row[1]).strip(),
                "question": row[2],
                "reference_answer": row[3],
                "evidence": row[4],
                "source_file": Path(file).name,
            })

        wb.close()

    ids = [q["question_id"] for q in questions]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question IDs found.")

    return questions


def run_evaluation(questions, output):
    from src.retrieve import retrieve
    from src.generate import generate_answer

    output.parent.mkdir(parents=True, exist_ok=True)

    completed = set()

    if output.exists():
        with output.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    completed.add((
                        record["question_id"],
                        record["method"]
                    ))

    total = len(questions) * len(METHODS)
    done = 0

    with output.open("a", encoding="utf-8") as f:
        for q in questions:
            for method in METHODS:
                key = (q["question_id"], method)

                if key in completed:
                    done += 1
                    continue

                start = perf_counter()
                chunks = None

                if method == "refusal":
                    result = {
                        "answer": "I can't answer this from the information available.",
                        "citations": [],
                        "refused": True,
                    }

                elif method == "no_retrieval":
                    result = generate_answer(q["question"])

                else:
                    chunks = retrieve(
                        q["question"],
                        method=method,
                        k=5
                    )

                    result = generate_answer(
                        q["question"], chunks
                    )

                latency = perf_counter() - start

                record = {
                    **q,
                    "method": method,
                    "answer": result["answer"],
                    "citations": result["citations"],
                    "refused": result["refused"],
                    "retrieved_chunk_ids": [
                        c["chunk_id"] for c in (chunks or [])
                    ],
                    "latency_seconds": round(latency, 4),
                }

                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()

                completed.add(key)
                done += 1

                print(
                    f"[{done}/{total}] "
                    f"{q['question_id']} | {method} | "
                    f"{latency:.2f}s | "
                    f"refused={result['refused']}",
                    flush=True
                )

    print(f"\nEvaluation complete: {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("--output", required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()

    questions = load_questions(args.files)

    if args.pilot:
        selected = {}

        for q in questions:
            selected.setdefault(q["question_type"], q)

        questions = list(selected.values())

    print("Questions:", len(questions))
    print("Experimental conditions:", len(METHODS))
    print("Total responses:", len(questions) * len(METHODS))

    run_evaluation(questions, Path(args.output))


if __name__ == "__main__":
    main()
