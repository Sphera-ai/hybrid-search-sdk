from __future__ import annotations

import re

from eval.queryset import ExportedChild

"""Pure span↔chunk text matching shared by the evidence-tier datasets
(Qasper, CUAD): no I/O, unit-testable without a backend.

Primary rule is exact containment after normalization (lowercase +
whitespace collapse); the fallback is a token-level overlap threshold
that handles spans cut by the chunking budget.
"""

# fallback overlap threshold: a span whose token-level overlap with a
# chunk reaches this fraction makes the chunk gold (handles spans cut by
# the chunking budget); primary rule is exact containment after
# normalization (lowercase + whitespace collapse)
CHUNK_OVERLAP_THRESHOLD = 0.5

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_text(text: str) -> str:
    """Lowercase + whitespace collapse: chunk texts are space-joined
    normalized sentences, so byte equality is never expected."""
    return _WHITESPACE_RE.sub(" ", text).strip().lower()


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def span_chunk_overlap(span: str, chunk_text: str) -> float:
    """|span tokens ∩ chunk tokens| / |span tokens|; 0.0 for empty spans."""
    span_tokens = set(tokenize(span))
    if not span_tokens:
        return 0.0
    chunk_tokens = set(tokenize(chunk_text))
    return len(span_tokens & chunk_tokens) / len(span_tokens)


def span_hits_child(span: str, child: ExportedChild) -> bool:
    normalized_span = normalize_text(span)
    if not normalized_span:
        return False
    if normalized_span in normalize_text(child.text):
        return True
    return span_chunk_overlap(span, child.text) >= CHUNK_OVERLAP_THRESHOLD
