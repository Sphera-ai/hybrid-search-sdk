from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

"""Pure retrieval metrics for the chunk-tree vs flat eval.

No service, no network, no third-party imports: every function works on
plain lists/sets so the unit tests in tests/test_eval_metrics.py run in
the normal pytest suite without a live backend.

Rankings are expressed over comparable keys (for this tool: canonical
``(file_id, sha1(text))`` keys for chunks, ``{file_id}_p{g}`` ids for
section parents); the metrics are agnostic to what the keys mean.
"""

TIER_CHUNK = "chunk"
TIER_GOLDEN = "golden"
TIER_SECTION = "section"
TIER_QASPER = "qasper"
TIER_CUAD = "cuad"
TIER_TECHQA = "techqa"

MODE_FLAT = "flat"
MODE_FLAT_SEM = "flat-sem"
MODE_TREE_CHUNK = "tree-chunk"
MODE_TREE_SECTION = "tree-section"

# evidence tiers: gold comes from dataset annotations (spans) rather
# than from the query construction itself
EVIDENCE_TIERS = frozenset({TIER_QASPER, TIER_CUAD, TIER_TECHQA})

# metrics reported per (tier, mode); the section-only metrics are
# applicable to a single mode each, everything else to all tiers
_TIER_MODES: dict[str, tuple[str, ...]] = {
    TIER_CHUNK: (MODE_FLAT, MODE_FLAT_SEM, MODE_TREE_CHUNK),
    TIER_GOLDEN: (MODE_FLAT, MODE_FLAT_SEM, MODE_TREE_CHUNK, MODE_TREE_SECTION),
    TIER_SECTION: (MODE_FLAT, MODE_FLAT_SEM, MODE_TREE_CHUNK, MODE_TREE_SECTION),
    TIER_QASPER: (MODE_FLAT, MODE_FLAT_SEM, MODE_TREE_CHUNK, MODE_TREE_SECTION),
    TIER_CUAD: (MODE_FLAT, MODE_FLAT_SEM, MODE_TREE_CHUNK, MODE_TREE_SECTION),
    TIER_TECHQA: (MODE_FLAT, MODE_FLAT_SEM, MODE_TREE_CHUNK, MODE_TREE_SECTION),
}


def mean(values: Sequence[float]) -> float | None:
    """Arithmetic mean; None for an empty sequence (rendered as null/-)."""
    if not values:
        return None
    return sum(values) / len(values)


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Linear-interpolated percentile; values need not be pre-sorted."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * pct / 100.0
    lower = math.floor(rank)
    upper = min(lower + 1, len(ordered) - 1)
    frac = rank - lower
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * frac)


def hit_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> bool:
    """True when at least one relevant key appears in the top-k."""
    return any(key in relevant for key in ranked[:k])


def reciprocal_rank(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """1/rank of the first relevant key within the top-k, else 0.0."""
    for position, key in enumerate(ranked[:k], start=1):
        if key in relevant:
            return 1.0 / position
    return 0.0


def precision_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """|relevant ∩ top-k| / k."""
    if k <= 0:
        return 0.0
    found = sum(1 for key in ranked[:k] if key in relevant)
    return found / k


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """nDCG@k with binary gains; IDCG from min(|relevant|, k) positions."""
    if k <= 0 or not relevant:
        return 0.0
    dcg = sum(
        1.0 / math.log2(position + 1)
        for position, key in enumerate(ranked[:k], start=1)
        if key in relevant
    )
    ideal_length = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(position + 1) for position in range(1, ideal_length + 1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def jaccard_overlap(a: Sequence[str], b: Sequence[str], k: int) -> float | None:
    """|top-k(a) ∩ top-k(b)| / |union|; None only when both top-k are empty."""
    set_a = set(a[:k])
    set_b = set(b[:k])
    union = set_a | set_b
    if not union:
        return None
    return len(set_a & set_b) / len(union)


@dataclass
class QueryEval:
    """One query evaluated under one search mode.

    ranked is ordered best-first; parents[i] is the section parent id of
    ranked[i] when known (tree child hits), else None. For tree-section
    searches ranked holds parent ids directly. summary_flags[i] is True
    when ranked[i] is a document-summary entry (a pointer to the right
    document, not an answer by itself); empty when the run cannot know
    (skip-ingest) or the index holds no summaries.
    """

    query_id: str
    tier: str
    mode: str
    file_id: str
    ranked: list[str]
    relevant: set[str]
    parents: list[str | None] = field(default_factory=list)
    summary_flags: list[bool] = field(default_factory=list)
    target_section: str | None = None
    # evidence tiers only: section parents containing at least one gold
    # chunk; empty for the demo tiers (expansion falls back to
    # target_section, keeping the demo behaviour unchanged)
    gold_parents: set[str] = field(default_factory=set)


def first_relevant_rank(ranked: Sequence[str], relevant: set[str]) -> int | None:
    """1-based rank of the first relevant key, None when absent."""
    for position, key in enumerate(ranked, start=1):
        if key in relevant:
            return position
    return None


def evaluate_query(qe: QueryEval, k: int) -> dict[str, float | None]:
    """Metric values applicable to this (tier, mode) at one cutoff."""
    values: dict[str, float | None] = {
        "hit": float(hit_at_k(qe.ranked, qe.relevant, k)),
        "mrr": reciprocal_rank(qe.ranked, qe.relevant, k),
        "ndcg": ndcg_at_k(qe.ranked, qe.relevant, k),
        "precision": None,
        "coverage": None,
        "expansion": None,
        "direct": None,
        "hit_answer_ready": None,
        "mrr_answer_ready": None,
        "hit_doc_routed": None,
    }
    if qe.tier == TIER_SECTION or qe.tier in EVIDENCE_TIERS:
        values["precision"] = precision_at_k(qe.ranked, qe.relevant, k)
        # relevant holds the target section's child keys (chunk modes) or
        # the target parent id itself (tree-section): a top-k hit is in
        # both cases "the right section surfaced"; the evidence tiers use
        # the gold evidence chunks / gold parents instead
        values["coverage"] = float(hit_at_k(qe.ranked, qe.relevant, k))
        if qe.mode == MODE_TREE_CHUNK:
            # a top-k child hit counts as expansion when its parent is
            # the target section (demo) or a gold parent (evidence tiers)
            if qe.gold_parents:
                expansion_target: set[str] = qe.gold_parents
            elif qe.target_section is not None:
                expansion_target = {qe.target_section}
            else:
                expansion_target = set()
            values["expansion"] = float(
                any(parent in expansion_target for parent in qe.parents[:k])
            )
        elif qe.mode == MODE_TREE_SECTION:
            values["direct"] = float(hit_at_k(qe.ranked, qe.relevant, k))
    if qe.summary_flags:
        # summary-pointer decomposition: a summary entry routes to the
        # right document but does not answer by itself, so the
        # answer-ready metrics skip summary positions and the doc-routed
        # metric counts the queries whose first gold IS the summary (the
        # ones that need the summary -> chunk expansion to answer)
        ready_rank = next(
            (
                position
                for position, (key, is_summary) in enumerate(
                    zip(qe.ranked, qe.summary_flags), start=1
                )
                if not is_summary and key in qe.relevant
            ),
            None,
        )
        values["hit_answer_ready"] = float(ready_rank is not None and ready_rank <= k)
        values["mrr_answer_ready"] = (
            1.0 / ready_rank if ready_rank is not None and ready_rank <= k else None
        )
        first = first_relevant_rank(qe.ranked, qe.relevant)
        values["hit_doc_routed"] = float(
            first is not None and first <= k and qe.summary_flags[first - 1]
        )
    return values


def aggregate(per_query: Sequence[QueryEval], k_list: Sequence[int]) -> dict:
    """Average every metric per (tier, mode, k); None averages render as null.

    Structure: {tier: {mode: {"<k>": {metric: value}}}} containing only the
    tier/mode pairs that were actually evaluated.
    """
    report: dict[str, dict[str, dict[str, dict[str, float | None]]]] = {}
    for qe in per_query:
        tier_report = report.setdefault(qe.tier, {})
        mode_report = tier_report.setdefault(qe.mode, {})
        for k in k_list:
            values = evaluate_query(qe, k)
            k_report = mode_report.setdefault(str(k), {m: [] for m in values})
            for metric, value in values.items():
                if value is not None:
                    k_report[metric].append(value)

    averaged: dict[str, dict[str, dict[str, dict[str, float | None]]]] = {}
    for tier, tier_report in report.items():
        averaged[tier] = {}
        for mode, mode_report in tier_report.items():
            averaged[tier][mode] = {}
            for k_str, collected in mode_report.items():
                averaged[tier][mode][k_str] = {
                    metric: mean(values) for metric, values in collected.items()
                }
    return averaged


def aggregate_jaccard(
    per_query: Sequence[QueryEval],
    mode_a: str,
    mode_b: str,
    k_list: Sequence[int],
) -> dict[str, float | None]:
    """Mean pairwise JaccardOverlap@k between two modes, over all queries."""
    by_query_a = {qe.query_id: qe for qe in per_query if qe.mode == mode_a}
    by_query_b = {qe.query_id: qe for qe in per_query if qe.mode == mode_b}
    shared_ids = sorted(set(by_query_a) & set(by_query_b))
    result: dict[str, float | None] = {}
    for k in k_list:
        overlaps = [
            jaccard_overlap(by_query_a[qid].ranked, by_query_b[qid].ranked, k)
            for qid in shared_ids
        ]
        defined = [value for value in overlaps if value is not None]
        result[str(k)] = mean(defined)
    return result


def check_quality_equal(prev: dict, curr: dict) -> list[str]:
    """Divergences between two `quality` sections; [] means identical."""
    divergences: list[str] = []

    def _walk(prev_value, curr_value, path: str) -> None:
        if isinstance(prev_value, dict) and isinstance(curr_value, dict):
            for key in sorted(set(prev_value) | set(curr_value)):
                if key not in prev_value:
                    divergences.append(f"{path}.{key}: missing in previous report")
                elif key not in curr_value:
                    divergences.append(f"{path}.{key}: missing in current report")
                else:
                    _walk(prev_value[key], curr_value[key], f"{path}.{key}")
            return
        prev_number = _as_float(prev_value)
        curr_number = _as_float(curr_value)
        if prev_number is None and curr_number is None:
            return
        if prev_number is None or curr_number is None or prev_number != curr_number:
            divergences.append(f"{path}: {prev_value!r} != {curr_value!r}")

    _walk(prev, curr, "quality")
    return divergences


def _as_float(value) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None
