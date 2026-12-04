from __future__ import annotations

import base64
import hashlib
import json
import logging
import random
import re
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path

import requests as req

from eval.corpus import CACHE_DIR, CorpusDoc
from eval.metrics import TIER_TECHQA
from eval.queryset import ExportedChild, ExportedParent, ProxyQuery
from eval.textmatch import span_hits_child

"""TechQA adapter (PrimeQA/TechQA, CDLA-Permissive 1.0): download-once
cache, canonical parsing and gold mapping between annotator answer
spans and indexed chunks.

Verified structure (TechQA.tar.gz from the Hugging Face dataset repo,
~2.96 GB single tarball, sha1 161aada927a43cbd0508ffc395106c57d72be4b7;
the HF card ships no per-split files and an empty README): the tar holds
the raw corpus (technote_corpus HTML/text dumps and the validation/
files, all ignored) plus the training_and_dev RC files used here::

    training_Q_A.json / dev_Q_A.json: lists of maps (600 + 310 = 910
    questions, unique QUESTION_ID like TRAIN_Q000 / DEV_Q000)

        {
          "QUESTION_ID": str,    ("TRAIN_Q000")
          "QUESTION_TITLE": str, (summary/intro of the user question)
          "QUESTION_TEXT": str,  (the question body; 1 entry is empty,
                                  99 duplicate the title)
          "DOC_IDS": [str, ...], (50 candidate documents per question)
          "ANSWERABLE": "Y"|"N", (610 Y / 300 N; the N entries carry no
                                  gold document: DOCUMENT="-")
          "DOCUMENT": str,       (gold document id, answerable only)
          "ANSWER": str,         (verbatim span of the document text)
          "START_OFFSET"/"END_OFFSET": str (zero-based, into the doc's
                                            "text" field)
        }

    training_dev_technotes.json: map document id -> document (28,482
    entries, all ids matching [A-Za-z0-9_-]+)

        {"id": str, "content": str (html), "title": str,
         "text": str, "metadata": {...}}

Verified annotations: ANSWER == text[START_OFFSET:END_OFFSET] for 599
of the 610 answerable questions (the remaining 11 fail even a raw
substring check: single-annotator noise, surfaced by
``n_spans_without_match``). The candidate pools (DOC_IDS) union to
~28k documents, so the indexed corpus is the 496 documents referenced
as gold by the merged train+dev questions (the full official eval
corpus for this split); the seeded --techqa-docs sample caps there.
Questions attach to their gold document's TechQa list (no grouping:
TechQA questions are one-off real user questions, not repeated
templates); non-answerable questions reference no document and stay
out of the query set.
"""

logger = logging.getLogger(__name__)

TECHQA_TGZ_URL = (
    "https://huggingface.co/datasets/PrimeQA/TechQA/resolve/main/TechQA.tar.gz"
)
# constant provenance label for the corpus docs (the dataset file itself
# is downloaded from TECHQA_TGZ_URL above)
TECHQA_DATASET_URL = "https://huggingface.co/datasets/PrimeQA/TechQA"

TECHQA_CACHE_DIR = CACHE_DIR / "techqa"
TECHQA_TGZ = TECHQA_CACHE_DIR / "TechQA.tar.gz"
TECHQA_TECHNOTES_JSON = TECHQA_CACHE_DIR / "training_dev_technotes.json"
TECHQA_TRAIN_QA_JSON = TECHQA_CACHE_DIR / "training_Q_A.json"
TECHQA_DEV_QA_JSON = TECHQA_CACHE_DIR / "dev_Q_A.json"
TECHQA_META_JSON = TECHQA_CACHE_DIR / "meta.json"

DOWNLOAD_TIMEOUT_SECONDS = 120

# RC member names inside the tarball (verified in Task 0) mapped to
# their flat cache paths; every other member (raw corpus, validation
# files) is ignored. Insertion order = returned paths order.
_RC_MEMBER_TARGETS: dict[str, Path] = {
    "training_and_dev/training_dev_technotes.json": TECHQA_TECHNOTES_JSON,
    "training_and_dev/training_Q_A.json": TECHQA_TRAIN_QA_JSON,
    "training_and_dev/dev_Q_A.json": TECHQA_DEV_QA_JSON,
}

_SLUG_INVALID_RE = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass
class TechQa:
    question_id: str
    question: str
    spans: list[str]
    answerable: bool


@dataclass
class TechDoc:
    doc_id: str
    title: str
    text: str
    qas: list[TechQa]


# -- download / cache -----------------------------------------------------


def _sha1_of_file(path: Path) -> str:
    sha1 = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha1.update(chunk)
    return sha1.hexdigest()


def _cached_sha1() -> str | None:
    if not TECHQA_META_JSON.exists():
        return None
    try:
        return json.loads(TECHQA_META_JSON.read_text(encoding="utf-8"))["sha1"]
    except (OSError, ValueError, KeyError):
        return None


def _download_tarball() -> None:
    """Stream the ~2.96 GB tarball to a temp file with incremental sha1
    (qasper loads the whole archive in memory; too big here), then move
    it into place and record the digest. A verification failure after
    the (single) re-download is fatal: no partial corpus."""
    part = TECHQA_TGZ.with_name(TECHQA_TGZ.name + ".part")
    sha1 = hashlib.sha1()
    response = req.get(TECHQA_TGZ_URL, timeout=DOWNLOAD_TIMEOUT_SECONDS, stream=True)
    response.raise_for_status()
    with part.open("wb") as handle:
        for chunk in response.iter_content(1 << 20):
            handle.write(chunk)
            sha1.update(chunk)
    shutil.move(str(part), str(TECHQA_TGZ))
    TECHQA_META_JSON.write_text(
        json.dumps({"url": TECHQA_TGZ_URL, "sha1": sha1.hexdigest()}),
        encoding="utf-8",
    )
    if _sha1_of_file(TECHQA_TGZ) != _cached_sha1():
        raise RuntimeError(f"techqa cache verification failed ({TECHQA_CACHE_DIR})")


def _extract_rc_jsons() -> None:
    """Extract ONLY the training_and_dev RC files (members are read in
    place, never archive.extract) to their flat cache paths."""
    with tarfile.open(TECHQA_TGZ, mode="r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            target = next(
                (
                    path
                    for suffix, path in _RC_MEMBER_TARGETS.items()
                    if member.name.endswith(suffix)
                ),
                None,
            )
            if target is None:
                continue
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            target.write_bytes(extracted.read())


def download_techqa_rc() -> tuple[list[Path], bool]:
    """Return ([technotes, train_qa, dev_qa] paths, cache_hit),
    downloading and extracting the tarball once when the cache is
    missing or its sha1 diverges. A tarball with a matching sha1 but
    missing extracts is re-extracted without re-downloading."""
    TECHQA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if (
        all(path.exists() for path in _RC_MEMBER_TARGETS.values())
        and TECHQA_TGZ.exists()
        and _sha1_of_file(TECHQA_TGZ) == _cached_sha1()
    ):
        return list(_RC_MEMBER_TARGETS.values()), True

    if not (TECHQA_TGZ.exists() and _sha1_of_file(TECHQA_TGZ) == _cached_sha1()):
        _download_tarball()
    _extract_rc_jsons()
    missing = [path.name for path in _RC_MEMBER_TARGETS.values() if not path.exists()]
    if missing:
        raise RuntimeError(
            f"techqa RC files not found inside {TECHQA_TGZ_URL}: {missing}"
        )
    return list(_RC_MEMBER_TARGETS.values()), False


# -- canonical parsing ----------------------------------------------------


def _answer_spans(entry: dict) -> list[str]:
    """The verbatim answer span (single annotator: at most one), only
    for ANSWERABLE=='Y' entries; the '-' placeholder of non-answerable
    questions yields no span."""
    if str(entry.get("ANSWERABLE") or "").strip().upper() != "Y":
        return []
    answer = entry.get("ANSWER")
    if not isinstance(answer, str):
        return []
    stripped = answer.strip()
    if not stripped or stripped == "-":
        return []
    return [stripped]


def _question_text(entry: dict) -> str:
    """The question as the user asked it (title + body, no rewriting);
    the body is dropped when empty or identical to the title."""
    title = str(entry.get("QUESTION_TITLE") or "").strip()
    text = str(entry.get("QUESTION_TEXT") or "").strip()
    parts = [title]
    if text and text != title:
        parts.append(text)
    return " ".join(part for part in parts if part)


def _parse_qa(entry: dict) -> TechQa:
    spans = _answer_spans(entry)
    return TechQa(
        question_id=str(entry.get("QUESTION_ID") or ""),
        question=_question_text(entry),
        spans=spans,
        answerable=bool(spans),
    )


def _doc_id(raw_id: str, used: set[str]) -> str:
    """Defensive slug: characters outside [A-Za-z0-9_-] collapsed to _
    (verified ids like swg21691370 pass through unchanged); collisions
    resolved with a counter suffix in raw-list order."""
    slug = _SLUG_INVALID_RE.sub("_", raw_id.strip()) or "doc"
    candidate = slug
    counter = 2
    while candidate in used:
        candidate = f"{slug}-{counter}"
        counter += 1
    used.add(candidate)
    return candidate


def parse_techqa(technotes_raw: dict, qa_entries: list) -> list[TechDoc]:
    """Canonical documents referenced as gold by the merged train+dev
    questions, sorted by doc_id (deterministic base for the seeded
    sampling and the query ordering). One TechQa per raw question
    entry, attached to its gold document; the ~28k candidate-pool
    documents and the non-answerable questions (DOCUMENT="-") are not
    part of the canonical corpus."""
    documents = technotes_raw if isinstance(technotes_raw, dict) else {}
    attached: dict[str, list[TechQa]] = {}
    for entry in qa_entries:
        if not isinstance(entry, dict):
            continue
        qa = _parse_qa(entry)
        doc_id = str(entry.get("DOCUMENT") or "").strip()
        if not qa.answerable or not doc_id or doc_id not in documents:
            continue
        attached.setdefault(doc_id, []).append(qa)

    docs: list[TechDoc] = []
    used: set[str] = set()
    for doc_id in sorted(attached):
        raw = documents[doc_id]
        if not isinstance(raw, dict):
            continue
        text = raw.get("text")
        docs.append(
            TechDoc(
                doc_id=_doc_id(str(raw.get("id") or doc_id), used),
                title=str(raw.get("title") or "").strip(),
                text=text if isinstance(text, str) else "",
                qas=attached[doc_id],
            )
        )
    return docs


def _load_raw(paths: list[Path]) -> tuple[dict, list]:
    """Split the downloaded RC files into the technotes map and the
    merged train+dev question entries (a bare top-level list is
    tolerated too)."""
    technotes_raw: dict = {}
    qa_entries: list = []
    for path in paths:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            technotes_raw = raw
        elif isinstance(raw, list):
            qa_entries.extend(raw)
    return technotes_raw, qa_entries


def _sample_techqa_doc_ids(doc_ids: list[str], n_docs: int, seed: int) -> list[str]:
    if n_docs >= len(doc_ids):
        if n_docs > len(doc_ids):
            logger.warning(
                "techqa corpus has %d docs; capping --techqa-docs", len(doc_ids)
            )
        return doc_ids
    rng = random.Random(seed)
    return sorted(rng.sample(doc_ids, n_docs))


def load_techqa_docs_contracts(
    n_docs: int, seed: int, offset: int | None = None
) -> tuple[list[TechDoc], bool]:
    """Parsed canonical documents for the seeded sample; every canonical
    document carries at least one answerable question (the distractors
    are the other gold documents of the corpus-level regime).

    With offset=None (default) the selection is the seeded sample of
    n_docs. With an integer offset the selection is the deterministic
    window [offset, offset+n_docs) of the ordered corpus EXCLUDING the
    seed sample of 200 documents (the paired 200-doc arms): a sibling
    collection for multi-collection probing must be disjoint from the
    arms' golds, and no contiguous window of the full corpus is (every
    100-doc window shares >=32 documents with that sample)."""
    paths, cache_hit = download_techqa_rc()
    technotes_raw, qa_entries = _load_raw(paths)
    docs = parse_techqa(technotes_raw, qa_entries)
    doc_ids = [doc.doc_id for doc in docs]
    if offset is None:
        chosen = set(_sample_techqa_doc_ids(doc_ids, n_docs, seed))
    else:
        arms_sample = set(_sample_techqa_doc_ids(doc_ids, 200, seed))
        complement = [d for d in doc_ids if d not in arms_sample]
        window = complement[offset : offset + n_docs]
        if len(window) < n_docs:
            logger.warning(
                "techqa sibling window short: %d/%d docs after offset %d",
                len(window),
                n_docs,
                offset,
            )
        if not window:
            raise RuntimeError(
                f"techqa sibling window empty: offset {offset} beyond the "
                f"{len(complement)} non-sampled docs"
            )
        chosen = set(window)
    return [doc for doc in docs if doc.doc_id in chosen], cache_hit


def techqa_to_corpus_doc(doc: TechDoc, *, cache_hit: bool = False) -> CorpusDoc:
    """Deterministic full text (title + document text joined by blank
    lines) as a plain-text data: URI document."""
    full_text = "\n\n".join(part for part in (doc.title, doc.text) if part)
    data = full_text.encode("utf-8")
    return CorpusDoc(
        file_id=doc.doc_id,
        url=TECHQA_DATASET_URL,
        mime="text/plain",
        data_uri=f"data:text/plain;base64,{base64.b64encode(data).decode('ascii')}",
        cache_hit=cache_hit,
        nbytes=len(data),
        sha1=hashlib.sha1(data).hexdigest(),
    )


def load_techqa_docs(
    n_docs: int, seed: int, offset: int | None = None
) -> tuple[list[CorpusDoc], list[str]]:
    """Same shape as corpus.load_corpus; a download failure raises (the
    dataset cannot degrade to a partial split), so failed is always []."""
    tech_docs, cache_hit = load_techqa_docs_contracts(n_docs, seed, offset=offset)
    docs = [
        techqa_to_corpus_doc(tech_doc, cache_hit=cache_hit) for tech_doc in tech_docs
    ]
    logger.info("techqa corpus ready: %d docs (cache hit: %s)", len(docs), cache_hit)
    return docs, []


# -- pure gold mapping (no I/O, unit-testable) -----------------------------


def gold_chunks_for_qa(
    qa: TechQa, children: list[ExportedChild]
) -> list[ExportedChild]:
    """Children reached by ANY span (single annotator: usually one):
    exact containment after normalization, else token overlap >=
    threshold."""
    return [
        child
        for child in children
        if any(span_hits_child(span, child) for span in qa.spans)
    ]


def gold_parents_for_qa(qa: TechQa, children: list[ExportedChild]) -> list[str]:
    """Section parents with at least one gold child, via the
    parent_chunk_id links of the tree export; encounter order."""
    parents: list[str] = []
    for child in gold_chunks_for_qa(qa, children):
        if child.parent_id and child.parent_id not in parents:
            parents.append(child.parent_id)
    return parents


def build_techqa_queries(
    docs: list[TechDoc],
    children_by_file: dict[str, list[ExportedChild]],
    parents_by_file: dict[str, list[ExportedParent]] | None = None,
) -> tuple[list[ProxyQuery], dict]:
    """Deterministic query set (doc_id, question_id order) with
    evidence-level gold; non-answerable questions (no answer span) are
    skipped — they stay out of the aggregation either way: their gold
    would be empty. Returns (queries, gold_coverage stats).

    The query text is the raw forum question, without any rewriting.
    Parent ids come from the children's export links; parents_by_file is
    accepted for signature symmetry with the demo query builder."""
    queries: list[ProxyQuery] = []
    stats: dict = {
        "n_docs": len(docs),
        "n_questions_total": 0,
        "n_answerable": 0,
        "n_spans_total": 0,
        "n_spans_without_match": 0,
        "n_queries_with_gold": 0,
        "n_queries_without_gold": 0,
    }
    for doc in sorted(docs, key=lambda item: item.doc_id):
        children = children_by_file.get(doc.doc_id, [])
        for qa_index, qa in enumerate(
            sorted(doc.qas, key=lambda item: item.question_id)
        ):
            stats["n_questions_total"] += 1
            if not qa.answerable:
                continue

            stats["n_answerable"] += 1
            question_id = qa.question_id or str(qa_index)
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
                    query_id=f"techqa-{doc.doc_id}-{question_id}",
                    tier=TIER_TECHQA,
                    query=qa.question,
                    file_id=doc.doc_id,
                    target_chunk_key=None,
                    target_section_id=None,
                    relevant_child_keys=[
                        child.canonical_key for child in gold_children
                    ],
                    gold_parent_ids=gold_parents,
                )
            )
    return queries, stats
