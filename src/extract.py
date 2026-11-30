import json
import re
from pathlib import Path

import pymupdf


ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = ROOT / "data" / "policies"
OUTPUT_DIR = ROOT / "data" / "processed"




def clean_text(document_name: str, text: str) -> str:
    """
    Repairs known PDF font-encoding errors.
    
    """

    ligatures = {
        "ﬀ": "ff",
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
    }

    for old, new in ligatures.items():
        text = text.replace(old, new)

    replacements = {
        "academic_forgiveness": {
            "9": "tt",
            "@": "ti",
            ">": "ft",
        },
        "academic_standing": {
            "W": "tt",
            ";": "ti",
            "V": "ft",
        },
        "attendance": {
            "+": "ti",
            '"': "tt",
            "=": "tt",
            ";": "ti",
        },
        "grading": {
            ">": "ti",
            "X": "tt",
            "F": "ti",
        },
        "registration": {
            "=": "ti",
            "N": "tt",
            "W": "ft",
        },
        "syllabus": {
            "8": "ti",
            "R": "tt",
        },
        "withdrawal": {
            "9": "ti",
            "=": "ti",
            "L": "ft",
            "I": "tt",
        },
    }

    mapping = replacements.get(document_name)

    if mapping:
        symbols = re.escape("".join(mapping.keys()))

        # Replace runs of corrupted characters occurring
        # between letters or after hyphens.
        pattern = rf"(?<=[A-Za-z-])[{symbols}]+(?=[A-Za-z])"

        text = re.sub(
            pattern,
            lambda match: "".join(
                mapping[char] for char in match.group()
            ),
            text,
        )

    # Special cases identified from the documents.
    if document_name == "grading":
        text = re.sub(
            r"(?<![A-Za-z])>(?=me\b)",
            "ti",
            text,
        )
        text = re.sub(r"\bOCice\b", "Office", text)
        text = re.sub(r"\baker\b", "after", text)

    elif document_name == "academic_standing":
        text = re.sub(r"\bAIer\b", "After", text)

    return text




def extract_policies():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(POLICY_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError("No policy PDFs found.")

    output_path = OUTPUT_DIR / "pages.jsonl"
    total_pages = 0
    total_words = 0

    with output_path.open("w", encoding="utf-8") as output:
        for pdf_path in pdf_files:
            document_words = 0

            with pymupdf.open(pdf_path) as document:
                page_count = len(document)

                for page_number, page in enumerate(document, start=1):
                    text = clean_text(
                        pdf_path.stem,
                        page.get_text("text", sort=True).strip()
                    )

                    record = {
                        "document": pdf_path.stem,
                        "source_file": pdf_path.name,
                        "page": page_number,
                        "text": text,
                    }

                    output.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )

                    document_words += len(text.split())

                total_pages += page_count
                total_words += document_words

                print(
                    f"{pdf_path.name}: "
                    f"{page_count} pages, "
                    f"{document_words} words"
                )

    print("\nExtraction complete!")
    print(f"Documents: {len(pdf_files)}")
    print(f"Total pages: {total_pages}")
    print(f"Total words: {total_words:,}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    extract_policies()
