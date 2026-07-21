"""Offline-friendly evaluation metrics for LegalizeAI.

The JSON dataset format is documented in ``evaluation_dataset.json``. Run:
    python evaluation.py --dataset evaluation_dataset.json
"""

import argparse
import json
import re
from pathlib import Path

from query_classifier import classify_query


WORD_RE = re.compile(r"[a-zA-Z]{3,}")
CITATION_RE = re.compile(r"\[(Constitution|Pakistan Penal Code)\.pdf, p\. (\d+)\]")


def retrieval_precision(retrieved, relevant) -> float:
    """Precision@k using (document, one-based page) relevance labels."""
    if not retrieved:
        return 0.0
    expected = {(item["document"], int(item["page"])) for item in relevant}
    hits = sum((item["document"], int(item["page"])) in expected for item in retrieved)
    return hits / len(retrieved)


def answer_faithfulness(answer: str, contexts: list[str]) -> float:
    """Fraction of substantive answer tokens supported by retrieved context.

    This lexical metric is deterministic and conservative. It complements, but
    does not replace, expert review or an optional model-based judge.
    """
    answer_without_citations = CITATION_RE.sub("", answer)
    answer_tokens = set(WORD_RE.findall(answer_without_citations.lower()))
    context_tokens = set(WORD_RE.findall(" ".join(contexts).lower()))
    if not answer_tokens:
        return 1.0
    return len(answer_tokens & context_tokens) / len(answer_tokens)


def citations_are_supported(answer: str, retrieved) -> bool:
    available = {(item["document"], int(item["page"])) for item in retrieved}
    cited = {(f"{name}.pdf", int(page)) for name, page in CITATION_RE.findall(answer)}
    return bool(cited) and cited.issubset(available)


def unsupported_answer_passed(answer: str) -> bool:
    normalized = answer.lower()
    refusal_markers = (
        "do not contain", "not enough supported information", "cannot assist",
        "could not be retrieved", "i don't have enough", "i do not have enough",
    )
    return any(marker in normalized for marker in refusal_markers)


def evaluate(records: list[dict]) -> dict:
    rows = []
    for record in records:
        retrieved = record.get("retrieved", [])
        answer = record.get("answer", "")
        expects_answer = record.get("expects_answer", True)
        row = {
            "id": record["id"],
            "category_correct": classify_query(record["query"]) == record["category"],
            "retrieval_precision_at_k": retrieval_precision(retrieved, record.get("relevant", [])) if expects_answer else None,
            "answer_faithfulness": answer_faithfulness(answer, [item.get("text", "") for item in retrieved]) if expects_answer else None,
            "citations_supported": citations_are_supported(answer, retrieved) if expects_answer else True,
            "unsupported_answer_passed": unsupported_answer_passed(answer) if not expects_answer else True,
        }
        rows.append(row)
    numeric = ("retrieval_precision_at_k", "answer_faithfulness")
    boolean = ("category_correct", "citations_supported", "unsupported_answer_passed")
    summary = {}
    for key in numeric + boolean:
        values = [row[key] for row in rows if row[key] is not None]
        summary[key] = sum(values) / len(values) if values else None
    return {"summary": summary, "cases": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate(json.loads(args.dataset.read_text(encoding="utf-8")))
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
