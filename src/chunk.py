import json
import re
from pathlib import Path

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "pages.jsonl"
OUTPUT = ROOT / "data" / "processed" / "chunks.jsonl"

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 180
OVERLAP = 30

# Conservative list of headings identified in the policies.
HEADINGS = {
    "Purpose",
    "Scope",
    "Process",
    "Policy",
    "Definitions",
    "Standard Grading System",
    "Repeat Options",
    "Undergraduate",
    "Graduate",
    "Excused Absences",
    "Attendance and Completion of Required Work",
    "Course Information",
    "Instructor Information",
    "Academic Requirements and Instructor Expectations",
    "Relationship to Professional Program Policies",
}

HEADING_LOOKUP = {
    heading.casefold(): heading for heading in HEADINGS
}


def page_segments(page_text, previous_section):
    section = previous_section
    lines = []
    segments = []

    for raw in page_text.splitlines():
        line = raw.strip()
        if not line:
            continue

        heading = HEADING_LOOKUP.get(
            line.rstrip(":").casefold()
        )

        if heading:
            if lines:
                segments.append(
                    (section, " ".join(lines))
                )
                lines = []

            if (
                heading in {"Undergraduate", "Graduate"}
                and section
                and section.startswith("Repeat Options")
            ):
                section = f"Repeat Options > {heading}"
            else:
                section = heading
        else:
            lines.append(line)

    if lines:
        segments.append((section, " ".join(lines)))

    return segments, section


def sentences_from(text):
    """Split at likely sentence and bullet boundaries."""
    parts = re.split(
        r'(?<=[.!?])\s+(?=[A-Z0-9“"(•])'
        r'|\s+(?=•\s)',
        text,
    )
    return [part.strip() for part in parts if part.strip()]


def chunk_segment(text, prefix, tokenizer):
    budget = (
        MAX_TOKENS
        - len(tokenizer.encode(prefix, add_special_tokens=True))
        - 4
    )

    if budget <= OVERLAP:
        raise ValueError("Source metadata leaves too little room")

    def tokens(value):
        return len(
            tokenizer.encode(value, add_special_tokens=False)
        )

    current = []

    for sentence in sentences_from(text):
        # Fall back to token windows for exceptionally long sentences.
        if tokens(sentence) > budget:
            if current:
                yield " ".join(current)
                current = []

            encoded = tokenizer(
                sentence,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            offsets = encoded["offset_mapping"]
            start = 0

            while start < len(offsets):
                end = min(start + budget, len(offsets))

                yield sentence[
                    offsets[start][0]:offsets[end - 1][1]
                ].strip()

                if end == len(offsets):
                    break

                start = end - OVERLAP

            continue

        if (
            current
            and tokens(" ".join(current + [sentence])) > budget
        ):
            yield " ".join(current)

            # Retain roughly 30 tokens of prior sentence context.
            tail = []
            for candidate in reversed(current):
                if tokens(" ".join(tail)) >= OVERLAP:
                    break
                tail.insert(0, candidate)

            while (
                tail
                and tokens(" ".join(tail + [sentence])) > budget
            ):
                tail.pop(0)

            current = tail

        current.append(sentence)

    if current:
        yield " ".join(current)


def main():
    if not INPUT.exists():
        raise FileNotFoundError(
            "Run python -m src.extract first."
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL,
        use_fast=True,
    )

    last_document = None
    active_section = None
    total = 0

    with (
        INPUT.open(encoding="utf-8") as source,
        OUTPUT.open("w", encoding="utf-8") as dest,
    ):
        for line in source:
            page = json.loads(line)

            if page["document"] != last_document:
                last_document = page["document"]
                active_section = None

            segments, active_section = page_segments(
                page["text"], active_section
            )

            chunk_index = 0

            for section, segment_text in segments:
                prefix = (
                    f"Document: {page['document'].replace('_', ' ')}\n"
                    f"Page: {page['page']}\n"
                )

                if section:
                    prefix += f"Section: {section}\n"

                for chunk_text in chunk_segment(
                    segment_text, prefix, tokenizer
                ):
                    embedding_text = prefix + chunk_text
                    token_count = len(
                        tokenizer.encode(
                            embedding_text,
                            add_special_tokens=True,
                        )
                    )

                    if token_count > MAX_TOKENS:
                        raise ValueError(
                            f"Chunk too long: "
                            f"{page['document']} "
                            f"page {page['page']}: {token_count}"
                        )

                    item = {
                        "chunk_id": (
                            f"{page['document']}"
                            f"-p{page['page']:03d}"
                            f"-c{chunk_index:03d}"
                        ),
                        "document": page["document"],
                        "source_file": page["source_file"],
                        "page": page["page"],
                        "section": section,
                        "text": chunk_text,
                        "embedding_text": embedding_text,
                        "token_count": token_count,
                    }

                    dest.write(
                        json.dumps(item, ensure_ascii=False) + "\n"
                    )

                    chunk_index += 1
                    total += 1

    print(f"Chunking complete: {total} chunks")
    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
