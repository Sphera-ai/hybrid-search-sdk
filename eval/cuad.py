from __future__ import annotations

import base64
import hashlib
import json
import logging
import random
import re
from dataclasses import dataclass
from pathlib import Path

import requests as req

from eval.corpus import CACHE_DIR, CorpusDoc
from eval.metrics import TIER_CUAD
from eval.queryset import ExportedChild, ExportedParent, ProxyQuery
from eval.textmatch import span_hits_child

"""CUAD v1 adapter: download-once cache, canonical parsing and gold
mapping between clause-type evidence spans and indexed chunks.

Verified v1 structure (CUAD_v1.json from the official Atticus Project
mirror, 40 MB, MIT license): top-level dict ``{"version": ..., "data":
[...]}`` with 510 contracts; the data list holds one entry per contract::

    {
      "title": str,                  (contract filename, may contain
                                      dots/underscores/spaces)
      "paragraphs": [                (exactly one entry per contract)
        {"context": str,             (full contract text)
         "qas": [ {"question": str,  (fixed clause-type template, 41
                                    distinct types across the dataset)
                   "id": str,
                   "answers": [ {"text": str, "answer_start": int}, ... ],
                   "is_impossible": bool},     (absent clause "None" when
                                                true: no answers)
                  ... 41 per contract ]
        }, ...
      ]
    }

Annotations are verbatim substrings of ``context`` (``answer_start``
verified correct); one qas entry may carry several answers (multiple
annotators/occurrences of the same clause type). The parser groups the
raw qas entries by exact ``question`` text so it tolerates both "one
entry per type" and "one entry per (type, annotator)"; spans are the
ordered union (first-encounter, no duplicates) of the group's answer
texts and ``clause_idx`` is the minimum original index of the group
(deterministic query ids).
"""

logger = logging.getLogger(__name__)

CUAD_JSON_URL = (
    "https://huggingface.co/datasets/theatticusproject/cuad/resolve/main/"
    "CUAD_v1/CUAD_v1.json"
)
# constant provenance label for the corpus docs (the dataset file itself
# is downloaded from CUAD_JSON_URL above)
CUAD_DATASET_URL = "https://huggingface.co/datasets/theatticusproject/cuad"

CUAD_CACHE_DIR = CACHE_DIR / "cuad"
CUAD_JSON = CUAD_CACHE_DIR / "CUAD_v1.json"
CUAD_META_JSON = CUAD_CACHE_DIR / "meta.json"

DOWNLOAD_TIMEOUT_SECONDS = 120

_EXTENSION_RE = re.compile(r"\.[A-Za-z0-9]{1,5}\Z")
_SLUG_INVALID_RE = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass
class CuadClause:
    clause_idx: int  # original index in the raw clauses list (min of the group)
    question: str  # clause-type template (the dedup key)
    spans: list[str]
    present: bool


@dataclass
class CuadContract:
    contract_id: str
    title: str
    text: str
    clauses: list[CuadClause]


# -- download / cache -----------------------------------------------------


def _sha1_of_file(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def _cached_sha1() -> str | None:
    if not CUAD_META_JSON.exists():
        return None
    try:
        return json.loads(CUAD_META_JSON.read_text(encoding="utf-8"))["sha1"]
    except (OSError, ValueError, KeyError):
        return None


def download_cuad_json() -> tuple[Path, bool]:
    """Return (json_path, cache_hit), downloading the dataset once when
    the cache is missing or its sha1 diverges; a verification failure
    after the (single) re-download is fatal."""
    CUAD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if CUAD_JSON.exists() and _sha1_of_file(CUAD_JSON) == _cached_sha1():
        return CUAD_JSON, True

    response = req.get(CUAD_JSON_URL, timeout=DOWNLOAD_TIMEOUT_SECONDS, stream=True)
    response.raise_for_status()
    payload = b"".join(chunk for chunk in response.iter_content(1 << 20))
    sha1 = hashlib.sha1(payload).hexdigest()

    CUAD_JSON.write_bytes(payload)
    CUAD_META_JSON.write_text(
        json.dumps({"url": CUAD_JSON_URL, "sha1": sha1}), encoding="utf-8"
    )
    if _sha1_of_file(CUAD_JSON) != _cached_sha1():
        raise RuntimeError(f"cuad cache verification failed ({CUAD_CACHE_DIR})")
    return CUAD_JSON, False


# -- canonical parsing ----------------------------------------------------


def _clause_spans(clause_entry: dict) -> list[str]:
    """Ordered union of the entry's annotation texts (first-encounter,
    no duplicates); tolerates a bare string or a single dict instead of
    the answers list."""
    answers = clause_entry.get("answers")
    if isinstance(answers, dict):
        answers = [answers]
    if not isinstance(answers, list):
        return []
    spans: list[str] = []
    for answer in answers:
        if isinstance(answer, str):
            candidates = [answer]
        elif isinstance(answer, dict):
            candidates = [answer.get("text")]
        else:
            candidates = []
        for text in candidates:
            if not isinstance(text, str):
                continue
            stripped = text.strip()
            if stripped and stripped not in spans:
                spans.append(stripped)
    return spans


def _clause_present(clause_entry: dict) -> bool:
    if clause_entry.get("is_impossible"):
        return False
    return bool(_clause_spans(clause_entry))


def _group_clauses(clause_entries: list[dict]) -> list[CuadClause]:
    """One clause per distinct question template (the template is the
    clause-type key): spans are the ordered union of the group's
    annotations, clause_idx the minimum original index of the group."""
    groups: dict[str, list] = {}  # question -> [min_idx, spans, present]
    for index, entry in enumerate(clause_entries):
        question = str(entry.get("question") or "").strip()
        spans = _clause_spans(entry)
        present = not entry.get("is_impossible") and bool(spans)
        if question not in groups:
            groups[question] = [index, spans, present]
            continue
        group = groups[question]
        group[0] = min(group[0], index)
        group[2] = group[2] or present
        for span in spans:
            if span not in group[1]:
                group[1].append(span)
    return [
        CuadClause(
            clause_idx=group[0], question=question, spans=group[1], present=group[2]
        )
        for question, group in groups.items()
    ]


def _context_and_clauses(entry: dict) -> tuple[str, list[dict]]:
    """Flatten the SQuAD-shaped paragraphs to (full text, qas entries in
    raw order); real contracts carry exactly one paragraph entry."""
    contexts: list[str] = []
    clause_entries: list[dict] = []
    for paragraph in entry.get("paragraphs") or []:
        if not isinstance(paragraph, dict):
            continue
        context = paragraph.get("context")
        if isinstance(context, str) and context.strip():
            contexts.append(context)
        clause_entries.extend(
            qa for qa in paragraph.get("qas") or [] if isinstance(qa, dict)
        )
    return "\n\n".join(contexts), clause_entries


def _contract_id(title: str, used: set[str]) -> str:
    """Deterministic slug: extension stripped, characters outside
    [A-Za-z0-9_-] collapsed to _; collisions resolved with a counter
    suffix in raw-list order."""
    stem = _EXTENSION_RE.sub("", title.strip())
    slug = _SLUG_INVALID_RE.sub("_", stem) or "contract"
    candidate = slug
    counter = 2
    while candidate in used:
        candidate = f"{slug}-{counter}"
        counter += 1
    used.add(candidate)
    return candidate


def parse_cuad(raw: dict) -> list[CuadContract]:
    """Canonical contracts sorted by contract_id (deterministic base for
    the seeded sampling and the query ordering)."""
    data = raw.get("data") if isinstance(raw, dict) else raw
    if not isinstance(data, list):
        return []
    contracts: list[CuadContract] = []
    used: set[str] = set()
    for entry in data:
        if not isinstance(entry, dict):
            continue
        title = str(entry.get("title") or "").strip()
        text, clause_entries = _context_and_clauses(entry)
        contracts.append(
            CuadContract(
                contract_id=_contract_id(title or "contract", used),
                title=title,
                text=text,
                clauses=_group_clauses(clause_entries),
            )
        )
    return sorted(contracts, key=lambda contract: contract.contract_id)


def _sample_contract_ids(
    contract_ids: list[str], n_contracts: int, seed: int
) -> list[str]:
    if n_contracts >= len(contract_ids):
        if n_contracts > len(contract_ids):
            logger.warning(
                "cuad v1 has %d contracts; capping --cuad-contracts",
                len(contract_ids),
            )
        return contract_ids
    rng = random.Random(seed)
    return sorted(rng.sample(contract_ids, n_contracts))


def load_cuad_contracts(n_contracts: int, seed: int) -> tuple[list[CuadContract], bool]:
    """Parsed canonical contracts for the seeded sample; contracts
    without present clauses stay in (distractors for retrieval)."""
    path, cache_hit = download_cuad_json()
    contracts = parse_cuad(json.loads(path.read_text(encoding="utf-8")))
    chosen = set(
        _sample_contract_ids(
            [contract.contract_id for contract in contracts], n_contracts, seed
        )
    )
    return [contract for contract in contracts if contract.contract_id in chosen], (
        cache_hit
    )


def contract_to_corpus_doc(
    contract: CuadContract, *, cache_hit: bool = False
) -> CorpusDoc:
    """Deterministic full text (title + contract text joined by blank
    lines) as a plain-text data: URI document."""
    full_text = "\n\n".join(part for part in (contract.title, contract.text) if part)
    data = full_text.encode("utf-8")
    return CorpusDoc(
        file_id=contract.contract_id,
        url=CUAD_DATASET_URL,
        mime="text/plain",
        data_uri=f"data:text/plain;base64,{base64.b64encode(data).decode('ascii')}",
        cache_hit=cache_hit,
        nbytes=len(data),
        sha1=hashlib.sha1(data).hexdigest(),
    )


def load_cuad_docs(n_contracts: int, seed: int) -> tuple[list[CorpusDoc], list[str]]:
    """Same shape as corpus.load_corpus; a download failure raises (the
    dataset cannot degrade to a partial split), so failed is always []."""
    contracts, cache_hit = load_cuad_contracts(n_contracts, seed)
    docs = [
        contract_to_corpus_doc(contract, cache_hit=cache_hit) for contract in contracts
    ]
    logger.info("cuad corpus ready: %d contracts (cache hit: %s)", len(docs), cache_hit)
    return docs, []


# -- pure gold mapping (no I/O, unit-testable) -----------------------------


# Natural-language phrasing of every CUAD v1 clause type (the type is the
# quoted string inside the fixed template). Used by the cuad-natural
# dataset variant: the template is a lawyer instruction repeated verbatim
# for all contracts, while these are the questions a reviewer would ask.
_CLAUSE_TYPE_RE = re.compile(r'related to "([^"]+)"')

_CLAUSE_NATURAL_QUESTIONS: dict[str, str] = {
    "Affiliate License-Licensee": (
        "What licenses does this agreement grant to a party's affiliates?"
    ),
    "Affiliate License-Licensor": (
        "What licenses are granted through a party's affiliates under this agreement?"
    ),
    "Agreement Date": "On what date was this agreement entered into?",
    "Anti-Assignment": (
        "How does this agreement restrict assigning it to someone else?"
    ),
    "Audit Rights": (
        "What rights to audit the other party's records does this agreement grant?"
    ),
    "Cap On Liability": (
        "What limit on how much one party owes the other does this agreement set?"
    ),
    "Change Of Control": (
        "What happens to this agreement when ownership or control of a party changes?"
    ),
    "Competitive Restriction Exception": (
        "What exceptions to the non-compete restrictions does this agreement allow?"
    ),
    "Covenant Not To Sue": (
        "What promises does this agreement contain about not suing the other party?"
    ),
    "Document Name": "What is this document called?",
    "Effective Date": "When does this agreement become effective?",
    "Exclusivity": "What exclusivity obligations does this agreement impose?",
    "Expiration Date": "When does this agreement expire?",
    "Governing Law": "Whose laws govern this agreement?",
    "Insurance": "What insurance must a party carry under this agreement?",
    "Ip Ownership Assignment": (
        "How does this agreement assign ownership of intellectual property?"
    ),
    "Irrevocable Or Perpetual License": (
        "Which licenses under this agreement are irrevocable or perpetual?"
    ),
    "Joint Ip Ownership": (
        "What intellectual property do the parties own jointly under this agreement?"
    ),
    "License Grant": "What licenses does this agreement grant?",
    "Liquidated Damages": (
        "What fixed or liquidated damages does this agreement provide for?"
    ),
    "Minimum Commitment": (
        "What minimum quantities or spend does this agreement commit a party to?"
    ),
    "Most Favored Nation": (
        "What most-favored-nation treatment does this agreement promise?"
    ),
    "No-Solicit Of Customers": (
        "How does this agreement restrict soliciting the other party's customers?"
    ),
    "No-Solicit Of Employees": (
        "How does this agreement restrict soliciting the other party's employees?"
    ),
    "Non-Compete": "What competing activities does this agreement prohibit?",
    "Non-Disparagement": (
        "What does this agreement say about speaking badly of the other party?"
    ),
    "Non-Transferable License": (
        "Which licenses under this agreement cannot be transferred?"
    ),
    "Notice Period To Terminate Renewal": (
        "How much notice is needed to stop this agreement from renewing?"
    ),
    "Parties": "Who are the parties signing this agreement?",
    "Post-Termination Services": "What services continue after this agreement ends?",
    "Price Restrictions": "How does this agreement restrict prices?",
    "Renewal Term": "How does this agreement renew after its initial term?",
    "Revenue/Profit Sharing": (
        "How do the parties share revenue or profits under this agreement?"
    ),
    "Rofr/Rofo/Rofn": (
        "What rights of first refusal, offer or negotiation does this agreement grant?"
    ),
    "Source Code Escrow": (
        "What source code escrow arrangements does this agreement make?"
    ),
    "Termination For Convenience": (
        "When can a party terminate this agreement just because it wants to?"
    ),
    "Third Party Beneficiary": (
        "Who benefits from this agreement without being a party to it?"
    ),
    "Uncapped Liability": (
        "What money damages under this agreement have no upper limit?"
    ),
    "Unlimited/All-You-Can-Eat-License": (
        "What unlimited usage licenses does this agreement grant?"
    ),
    "Volume Restriction": (
        "What limits on sales volume or quantity does this agreement impose?"
    ),
    "Warranty Duration": "How long do the warranties in this agreement last?",
}


def natural_query(question: str) -> str:
    """Rewrite the fixed clause-type template as a natural question.

    The clause type is the quoted string of the template; unknown types
    keep a natural phrasing with the type inline (defensive: the dataset
    is frozen at 41 known types)."""
    match = _CLAUSE_TYPE_RE.search(question or "")
    if not match:
        return question
    clause_type = match.group(1)
    natural = _CLAUSE_NATURAL_QUESTIONS.get(clause_type)
    if natural is None:
        natural = f'What parts of this contract relate to "{clause_type}"?'
    return natural


def gold_chunks_for_clause(
    spans: list[str], children: list[ExportedChild]
) -> list[ExportedChild]:
    """Children reached by ANY span of the clause: exact containment
    after normalization, else token overlap >= threshold."""
    return [
        child
        for child in children
        if any(span_hits_child(span, child) for span in spans)
    ]


def gold_parents_for_clause(
    spans: list[str], children: list[ExportedChild]
) -> list[str]:
    """Section parents with at least one gold child, via the
    parent_chunk_id links of the tree export; encounter order."""
    parents: list[str] = []
    for child in gold_chunks_for_clause(spans, children):
        if child.parent_id and child.parent_id not in parents:
            parents.append(child.parent_id)
    return parents


def build_cuad_queries(
    contracts: list[CuadContract],
    children_by_file: dict[str, list[ExportedChild]],
    parents_by_file: dict[str, list[ExportedParent]] | None = None,
    *,
    include_absent: bool = False,
    natural_queries: bool = False,
) -> tuple[list[ProxyQuery], dict]:
    """Deterministic query set (contract_id, clause_idx order) with
    evidence-level gold; absent clauses ("None") are skipped unless
    ``include_absent`` (they stay out of the aggregation either way:
    their gold is empty). Returns (queries, gold_coverage stats).

    The query text is the pure clause-type template, without any
    enrichment; with ``natural_queries`` the template is rewritten as the
    natural-language question of that clause type (cuad-natural variant).
    Parent ids come from the children's export links; parents_by_file is
    accepted for signature symmetry with the demo query builder."""
    queries: list[ProxyQuery] = []
    stats: dict = {
        "n_contracts": len(contracts),
        "n_clauses_total": 0,
        "n_present": 0,
        "n_absent_included": 0,
        "n_absent_excluded": 0,
        "n_queries_with_gold": 0,
        "n_queries_without_gold": 0,
        "n_spans_total": 0,
        "n_spans_without_match": 0,
    }
    for contract in sorted(contracts, key=lambda item: item.contract_id):
        children = children_by_file.get(contract.contract_id, [])
        for clause in sorted(contract.clauses, key=lambda item: item.clause_idx):
            stats["n_clauses_total"] += 1
            query_id = f"cuad-{contract.contract_id}-{clause.clause_idx}"
            query_text = (
                natural_query(clause.question) if natural_queries else clause.question
            )
            if not clause.present:
                if not include_absent:
                    stats["n_absent_excluded"] += 1
                    continue
                stats["n_absent_included"] += 1
                queries.append(
                    ProxyQuery(
                        query_id=query_id,
                        tier=TIER_CUAD,
                        query=query_text,
                        file_id=contract.contract_id,
                        target_chunk_key=None,
                        target_section_id=None,
                        relevant_child_keys=[],
                        gold_parent_ids=[],
                    )
                )
                continue

            stats["n_present"] += 1
            gold_children = gold_chunks_for_clause(clause.spans, children)
            gold_parents = gold_parents_for_clause(clause.spans, children)
            stats["n_spans_total"] += len(clause.spans)
            stats["n_spans_without_match"] += sum(
                1
                for span in clause.spans
                if not any(span_hits_child(span, child) for child in children)
            )
            if gold_children:
                stats["n_queries_with_gold"] += 1
            else:
                stats["n_queries_without_gold"] += 1
            queries.append(
                ProxyQuery(
                    query_id=query_id,
                    tier=TIER_CUAD,
                    query=query_text,
                    file_id=contract.contract_id,
                    target_chunk_key=None,
                    target_section_id=None,
                    relevant_child_keys=[
                        child.canonical_key for child in gold_children
                    ],
                    gold_parent_ids=gold_parents,
                )
            )
    return queries, stats
