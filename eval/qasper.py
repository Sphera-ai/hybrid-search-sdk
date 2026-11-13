from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import random
import tarfile
from dataclasses import dataclass
from pathlib import Path

import requests as req

from eval.corpus import CACHE_DIR, CorpusDoc
from eval.metrics import TIER_QASPER
from eval.queryset import ExportedChild, ExportedParent, ProxyQuery
from eval.textmatch import (
    CHUNK_OVERLAP_THRESHOLD,
    normalize_text,
    span_chunk_overlap,
    span_hits_child,
    tokenize,
)

# pure text-matching helpers live in eval.textmatch and are re-exported
# here (tests and gold mapping import them from this module)
__all__ = [
    "CHUNK_OVERLAP_THRESHOLD",
    "normalize_text",
    "span_chunk_overlap",
    "span_hits_child",
    "tokenize",
]

"""Qasper dev-split adapter: download-once cache, canonical parsing and
gold mapping between annotator evidence and indexed chunks.

Verified v0.3 structure (qasper-train-dev-v0.3.tgz ->
qasper-dev-v0.3.json, 11 MB): top-level dict ``paper_id -> paper`` with
arXiv-style paper ids; the dev split holds 281 papers, 1005 questions
and 1764 answers. Each paper is::

    {
      "title": str,
      "abstract": str,
      "full_text": [ {"section_name": str, "paragraphs": [str, ...]}, ... ],
      "qas": [ {"question": str, "question_id": hex,
                "answers": [ {"worker_id": str, "annotation_id": str,
                              "answer": {...}}, ... ] }, ... ],
      "figures_and_tables": [...],
    }

Each ``answer`` is::

    {
      "unanswerable": bool,
      "extractive_spans": [str, ...]   (possibly empty),
      "yes_no": bool | None,
      "free_form_answer": str,
      "evidence": [str, ...]           (verbatim paragraph texts),
      "highlighted_evidence": [str, ...] (verbatim sentence fragments),
    }

The parser also tolerates the known v0.3 variants: ``full_text`` as a
dict ``par_id -> {section_name, text}`` (paragraph order = numeric-aware
sort of par_id) or as a dict-of-lists with a ``paragraphs`` key; spans
as a single ``extractive_span`` string. Figure/table placeholders
("FLOAT SELECTED: ...") are dropped from the evidence chain.

Evidence chain per question (union over answerable annotators, to keep
every answerable question): extractive spans, else highlighted
evidence, else evidence paragraph texts.
"""

logger = logging.getLogger(__name__)

QASPER_TGZ_URL = (
    "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
)
QASPER_CACHE_DIR = CACHE_DIR / "qasper"
QASPER_TGZ = QASPER_CACHE_DIR / "qasper-train-dev-v0.3.tgz"
QASPER_DEV_JSON = QASPER_CACHE_DIR / "qasper-dev-v0.3.json"
QASPER_META_JSON = QASPER_CACHE_DIR / "meta.json"

DOWNLOAD_TIMEOUT_SECONDS = 120

_FLOAT_SELECTED_PREFIX = "float selected"


@dataclass
class QasperQa:
    question_id: str
    question: str
    spans: list[str]
    answerable: bool


@dataclass
class QasperPaper:
    paper_id: str
    title: str
    abstract: str
    paragraphs: list[str]
    qas: list[QasperQa]


# -- download / cache -----------------------------------------------------


def _sha1_of_file(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def _cached_sha1() -> str | None:
    if not QASPER_META_JSON.exists():
        return None
    try:
        return json.loads(QASPER_META_JSON.read_text(encoding="utf-8"))["sha1"]
    except (OSError, ValueError, KeyError):
        return None


def download_qasper_dev() -> tuple[Path, bool]:
    """Return (dev_json_path, cache_hit), downloading and extracting the
    archive once when the cache is missing or its sha1 diverges; a
    verification failure after the (single) re-download is fatal."""
    QASPER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if (
        QASPER_DEV_JSON.exists()
        and QASPER_TGZ.exists()
        and _sha1_of_file(QASPER_TGZ) == _cached_sha1()
    ):
        return QASPER_DEV_JSON, True

    response = req.get(QASPER_TGZ_URL, timeout=DOWNLOAD_TIMEOUT_SECONDS, stream=True)
    response.raise_for_status()
    payload = b"".join(chunk for chunk in response.iter_content(1 << 20))
    sha1 = hashlib.sha1(payload).hexdigest()

    dev_bytes: bytes | None = None
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for member in archive.getmembers():
            if member.name.endswith("qasper-dev-v0.3.json"):
                extracted = archive.extractfile(member)
                if extracted is not None:
                    dev_bytes = extracted.read()
                break
    if dev_bytes is None:
        raise RuntimeError(f"qasper-dev-v0.3.json not found inside {QASPER_TGZ_URL}")

    QASPER_TGZ.write_bytes(payload)
    QASPER_DEV_JSON.write_bytes(dev_bytes)
    QASPER_META_JSON.write_text(
        json.dumps({"url": QASPER_TGZ_URL, "sha1": sha1}), encoding="utf-8"
    )
    if _sha1_of_file(QASPER_TGZ) != _cached_sha1():
        raise RuntimeError(f"qasper cache verification failed ({QASPER_CACHE_DIR})")
    return QASPER_DEV_JSON, False


# -- canonical parsing ----------------------------------------------------


def _as_str_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    return []


def _clean_evidence_entry(text: str) -> str | None:
    stripped = text.strip()
    if not stripped or stripped.lower().startswith(_FLOAT_SELECTED_PREFIX):
        return None
    return stripped


def _annotator_spans(answer_entry: dict) -> list[str]:
    """Evidence chain for one annotator: extractive spans, else
    highlighted evidence, else evidence paragraph texts (each level
    counted only when something survives placeholder filtering)."""
    answer = answer_entry.get("answer") or {}
    for key in (
        "extractive_spans",
        "extractive_span",
        "highlighted_evidence",
        "evidence",
    ):
        cleaned = [
            entry
            for entry in (
                _clean_evidence_entry(e) for e in _as_str_list(answer.get(key))
            )
            if entry
        ]
        if cleaned:
            return cleaned
    return []


def _parse_qa(qa: dict) -> QasperQa:
    answers = qa.get("answers") or []
    answerable = any(
        not (entry.get("answer") or {}).get("unanswerable") for entry in answers
    )
    spans: list[str] = []
    if answerable:
        for entry in answers:
            if (entry.get("answer") or {}).get("unanswerable"):
                continue
            for span in _annotator_spans(entry):
                if span not in spans:
                    spans.append(span)
    return QasperQa(
        question_id=str(qa.get("question_id") or ""),
        question=str(qa.get("question") or "").strip(),
        spans=spans,
        answerable=answerable,
    )


def _par_id_key(pid: str) -> tuple[int, int, str]:
    if str(pid).isdigit():
        return (0, int(pid), "")
    return (1, 0, str(pid))


def _paragraphs_from_full_text(full_text) -> list[str]:
    """Flatten any known v0.3 full_text shape to a deterministic
    paragraph list (list order, or numeric-aware par_id order)."""
    if isinstance(full_text, list):
        paragraphs: list[str] = []
        for entry in full_text:
            if isinstance(entry, dict):
                paragraphs.extend(_as_str_list(entry.get("paragraphs")))
        return paragraphs
    if isinstance(full_text, dict):
        if "paragraphs" in full_text:
            paragraphs: list[str] = []
            for group in full_text.get("paragraphs") or []:
                if isinstance(group, list):
                    paragraphs.extend(_as_str_list(group))
                elif isinstance(group, str):
                    paragraphs.append(group)
            return paragraphs
        paragraphs = []
        for pid in sorted(full_text, key=_par_id_key):
            entry = full_text[pid]
            if not isinstance(entry, dict):
                continue
            text = entry.get("text")
            if isinstance(text, str):
                paragraphs.append(text)
            else:
                paragraphs.extend(_as_str_list(entry.get("paragraphs")))
        return paragraphs
    return []


def parse_qasper_dev(raw: dict) -> list[QasperPaper]:
    """Canonical papers sorted by paper_id (deterministic base for the
    seeded sampling and the query ordering)."""
    papers: list[QasperPaper] = []
    for paper_id in sorted(raw):
        paper = raw[paper_id]
        if not isinstance(paper, dict):
            continue
        papers.append(
            QasperPaper(
                paper_id=paper_id,
                title=str(paper.get("title") or "").strip(),
                abstract=str(paper.get("abstract") or "").strip(),
                paragraphs=_paragraphs_from_full_text(paper.get("full_text")),
                qas=[_parse_qa(qa) for qa in paper.get("qas") or []],
            )
        )
    return papers


def _sample_paper_ids(paper_ids: list[str], n_papers: int, seed: int) -> list[str]:
    if n_papers >= len(paper_ids):
        if n_papers > len(paper_ids):
            logger.warning(
                "qasper dev split has %d papers; capping --qasper-papers",
                len(paper_ids),
            )
        return paper_ids
    rng = random.Random(seed)
    return sorted(rng.sample(paper_ids, n_papers))


def load_qasper_papers(n_papers: int, seed: int) -> tuple[list[QasperPaper], bool]:
    """Parsed canonical papers for the seeded sample; papers without
    answerable questions stay in (distractors for retrieval)."""
    path, cache_hit = download_qasper_dev()
    papers = parse_qasper_dev(json.loads(path.read_text(encoding="utf-8")))
    chosen = set(
        _sample_paper_ids([paper.paper_id for paper in papers], n_papers, seed)
    )
    return [paper for paper in papers if paper.paper_id in chosen], cache_hit


def paper_to_corpus_doc(paper: QasperPaper, *, cache_hit: bool = False) -> CorpusDoc:
    """Deterministic full text (title + abstract + paragraphs joined by
    blank lines) as a plain-text data: URI document."""
    full_text = "\n\n".join(
        part for part in (paper.title, paper.abstract, *paper.paragraphs) if part
    )
    data = full_text.encode("utf-8")
    return CorpusDoc(
        file_id=paper.paper_id,
        url=f"https://arxiv.org/abs/{paper.paper_id}",
        mime="text/plain",
        data_uri=f"data:text/plain;base64,{base64.b64encode(data).decode('ascii')}",
        cache_hit=cache_hit,
        nbytes=len(data),
        sha1=hashlib.sha1(data).hexdigest(),
    )


def load_qasper_docs(n_papers: int, seed: int) -> tuple[list[CorpusDoc], list[str]]:
    """Same shape as corpus.load_corpus; a download failure raises (the
    dataset cannot degrade to a partial split), so failed is always []."""
    papers, cache_hit = load_qasper_papers(n_papers, seed)
    docs = [paper_to_corpus_doc(paper, cache_hit=cache_hit) for paper in papers]
    logger.info("qasper corpus ready: %d papers (cache hit: %s)", len(docs), cache_hit)
    return docs, []


# -- pure gold mapping (no I/O, unit-testable) -----------------------------


def gold_chunks_for_qa(
    qa: QasperQa, children: list[ExportedChild]
) -> list[ExportedChild]:
    """Children reached by ANY span (union over annotators): exact
    containment after normalization, else token overlap >= threshold."""
    return [
        child
        for child in children
        if any(span_hits_child(span, child) for span in qa.spans)
    ]


def gold_parents_for_qa(qa: QasperQa, children: list[ExportedChild]) -> list[str]:
    """Section parents with at least one gold child, via the
    parent_chunk_id links of the tree export; encounter order."""
    parents: list[str] = []
    for child in gold_chunks_for_qa(qa, children):
        if child.parent_id and child.parent_id not in parents:
            parents.append(child.parent_id)
    return parents


def build_qasper_queries(
    papers: list[QasperPaper],
    children_by_file: dict[str, list[ExportedChild]],
    parents_by_file: dict[str, list[ExportedParent]] | None = None,
    *,
    include_unanswerable: bool = False,
) -> tuple[list[ProxyQuery], dict]:
    """Deterministic query set (paper_id, question_id order) with
    evidence-level gold; unanswerable questions are skipped unless
    ``include_unanswerable`` (they stay out of the aggregation either
    way: their gold is empty). Returns (queries, gold_coverage stats).

    Parent ids come from the children's export links; parents_by_file is
    accepted for signature symmetry with the demo query builder."""
    queries: list[ProxyQuery] = []
    stats: dict = {
        "n_papers": len(papers),
        "n_questions_total": 0,
        "n_answerable": 0,
        "n_unanswerable_included": 0,
        "n_unanswerable_excluded": 0,
        "n_queries_with_gold": 0,
        "n_queries_without_gold": 0,
        "n_spans_total": 0,
        "n_spans_without_match": 0,
    }
    for paper in sorted(papers, key=lambda item: item.paper_id):
        children = children_by_file.get(paper.paper_id, [])
        for qa in sorted(paper.qas, key=lambda item: item.question_id):
            stats["n_questions_total"] += 1
            if not qa.answerable:
                if not include_unanswerable:
                    stats["n_unanswerable_excluded"] += 1
                    continue
                stats["n_unanswerable_included"] += 1
                queries.append(
                    ProxyQuery(
                        query_id=f"qasper-{paper.paper_id}-{qa.question_id}",
                        tier=TIER_QASPER,
                        query=qa.question,
                        file_id=paper.paper_id,
                        target_chunk_key=None,
                        target_section_id=None,
                        relevant_child_keys=[],
                        gold_parent_ids=[],
                    )
                )
                continue

            stats["n_answerable"] += 1
            gold_children = gold_chunks_for_qa(qa, children)
            gold_parents = gold_parents_for_qa(qa, children)
            stats["n_spans_total"] += len(qa.spans)
            stats["n_spans_without_match"] += sum(
                1
                for span in qa.spans
                if not any(span_hits_child(span, child) for child in children)
            )
            if gold_children:
                stats["n_queries_with_gold"] += 1
            else:
                stats["n_queries_without_gold"] += 1
            queries.append(
                ProxyQuery(
                    query_id=f"qasper-{paper.paper_id}-{qa.question_id}",
                    tier=TIER_QASPER,
                    query=qa.question,
                    file_id=paper.paper_id,
                    target_chunk_key=None,
                    target_section_id=None,
                    relevant_child_keys=[
                        child.canonical_key for child in gold_children
                    ],
                    gold_parent_ids=gold_parents,
                )
            )
    return queries, stats
