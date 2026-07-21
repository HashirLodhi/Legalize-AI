"""Deterministic, auditable routing for supported query categories."""

import re

CATEGORY_TERMS = {
    "constitutional": ("constitution", "constitutional", "article", "fundamental right", "parliament", "president", "prime minister", "assembly", "election"),
    "criminal": ("penal code", "ppc", "crime", "criminal", "punishment", "offence", "offense", "theft", "murder", "assault", "fraud", "kidnap"),
    "procedural": ("procedure", "procedural", "arrest", "bail", "trial", "appeal", "warrant", "fir", "investigation", "evidence", "court process"),
}
PAKISTAN_LEGAL_TERMS = ("pakistan law", "pakistani law", "legal", "court", "judge", "lawyer", "rights", "statute", "section", "clause")


def classify_query(query: str) -> str:
    """Return constitutional, criminal, procedural, or out-of-scope."""
    normalized = re.sub(r"\s+", " ", query.lower()).strip()
    scores = {category: sum(term in normalized for term in terms) for category, terms in CATEGORY_TERMS.items()}
    best = max(scores, key=scores.get)
    if scores[best] > 0:
        return best
    if any(term in normalized for term in PAKISTAN_LEGAL_TERMS):
        return "procedural"
    return "out-of-scope"
