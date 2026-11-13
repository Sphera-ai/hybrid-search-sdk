from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

"""Seeded proxy query generation plus the hand-written golden set.

Three tiers, all derived without any LLM:
- chunk: the query is a sentence of one indexed chunk; the exact chunk is
  the only relevant result.
- section: the query is a sentence of one section parent with at least 2
  children; every child of that parent is relevant.
- golden: natural-language queries written by hand in
  data/golden_queries.json; relevance is at file level.
"""

logger = logging.getLogger(__name__)

GOLDEN_PATH = Path(__file__).resolve().parent / "data" / "golden_queries.json"

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_MIN_QUERY_CHARS = 60
_FALLBACK_CHARS = 150

CHUNK_QUOTA = 0.5
SECTION_QUOTA = 0.3

# a parent must have at least this many children to back a section query
MIN_SECTION_CHILDREN = 2


@dataclass
class ProxyQuery:
    query_id: str
    tier: str
    query: str
    file_id: str
    # chunk tier only: canonical key of the target chunk
    target_chunk_key: str | None
    # section tier only: id of the target parent ({file_id}_p{g})
    target_section_id: str | None
    # canonical keys of all relevant children of the target section
    relevant_child_keys: list[str]
    # qasper tier only: section parents containing at least one gold
    # chunk (default keeps old queries.json files loadable)
    gold_parent_ids: list[str] = field(default_factory=list)


@dataclass
class ExportedChild:
    chunk_id: str
    canonical_key: str
    text: str
    parent_id: str | None
    # raw file_id from the export (chunk ids are service-sanitized
    # prefixes, not the raw file_id); empty means "derive from chunk_id"
    file_id: str = ""


@dataclass
class ExportedParent:
    chunk_id: str
    text: str
    child_keys: list[str]
    file_id: str = ""


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def first_sentence_query(text: str) -> str | None:
    """First sentence of at least _MIN_QUERY_CHARS chars, else a cut of
    the first _FALLBACK_CHARS characters; None for empty text."""
    for sentence in sentences(text):
        if len(sentence) >= _MIN_QUERY_CHARS:
            return sentence
    stripped = text.strip()
    if not stripped:
        return None
    return stripped[:_FALLBACK_CHARS]


def build_query_set(
    children_by_file: dict[str, list[ExportedChild]],
    parents_by_file: dict[str, list[ExportedParent]],
    golden: list[dict],
    total: int,
    seed: int,
) -> list[ProxyQuery]:
    """Deterministic (given seed and corpus) query set of ~total entries.

    Quotas: 50% chunk, 30% section, remainder golden (capped by the
    golden file size, the rest redistributed to chunk/section). Each
    quota is spread across documents round-robin and sampled equispaced
    within each document; the final list is shuffled with the same rng.
    """
    rng = random.Random(seed)

    n_chunk = round(total * CHUNK_QUOTA)
    n_section = round(total * SECTION_QUOTA)
    n_golden = total - n_chunk - n_section
    if n_golden > len(golden):
        overflow = n_golden - len(golden)
        n_golden = len(golden)
        n_chunk += overflow - overflow // 2
        n_section += overflow // 2
    elif n_golden < 0:
        n_chunk = max(0, n_chunk + n_golden // 2)
        n_section = max(0, n_section + (n_golden - n_golden // 2))
        n_golden = 0

    queries: list[ProxyQuery] = []
    queries.extend(_chunk_queries(children_by_file, n_chunk, rng))
    queries.extend(_section_queries(parents_by_file, n_section, rng))
    queries.extend(_golden_queries(golden, n_golden, rng, children_by_file))

    rng.shuffle(queries)
    return queries


def _chunk_queries(
    children_by_file: dict[str, list[ExportedChild]], quota: int, rng: random.Random
) -> list[ProxyQuery]:
    eligible = {
        fid: [c for c in children if c.text.strip()]
        for fid, children in children_by_file.items()
    }
    allocation = _spread_over(quota, {fid: len(ch) for fid, ch in eligible.items()})
    queries: list[ProxyQuery] = []
    for fid, count in allocation.items():
        pool = eligible[fid]
        if not pool or count <= 0:
            continue
        indexes = _equispaced(len(pool), count, rng)
        for idx in indexes:
            child = pool[idx]
            query = first_sentence_query(child.text)
            if not query:
                continue
            queries.append(
                ProxyQuery(
                    query_id=f"chunk-{fid}-{idx}",
                    tier="chunk",
                    query=query,
                    file_id=fid,
                    target_chunk_key=child.canonical_key,
                    target_section_id=None,
                    relevant_child_keys=[child.canonical_key],
                )
            )
    return queries


def _section_queries(
    parents_by_file: dict[str, list[ExportedParent]], quota: int, rng: random.Random
) -> list[ProxyQuery]:
    eligible = {
        fid: [p for p in parents if len(p.child_keys) >= MIN_SECTION_CHILDREN]
        for fid, parents in parents_by_file.items()
    }
    allocation = _spread_over(quota, {fid: len(p) for fid, p in eligible.items()})
    queries: list[ProxyQuery] = []
    for fid, count in allocation.items():
        pool = eligible[fid]
        if not pool or count <= 0:
            continue
        indexes = _equispaced(len(pool), count, rng)
        for idx in indexes:
            parent = pool[idx]
            query = first_sentence_query(parent.text)
            if not query:
                continue
            queries.append(
                ProxyQuery(
                    query_id=f"section-{fid}-{parent.chunk_id}",
                    tier="section",
                    query=query,
                    file_id=fid,
                    target_chunk_key=None,
                    target_section_id=parent.chunk_id,
                    relevant_child_keys=list(parent.child_keys),
                )
            )
    return queries


def _golden_queries(
    golden: list[dict], count: int, rng: random.Random, children_by_file: dict
) -> list[ProxyQuery]:
    if count <= 0 or not golden:
        return []
    chosen = golden if len(golden) <= count else rng.sample(golden, count)
    queries: list[ProxyQuery] = []
    for index, entry in enumerate(chosen):
        fid = entry["file_id"]
        relevant = [child.canonical_key for child in children_by_file.get(fid, [])]
        queries.append(
            ProxyQuery(
                query_id=f"golden-{index}-{fid}",
                tier="golden",
                query=entry["query"],
                file_id=fid,
                target_chunk_key=None,
                target_section_id=entry.get("section_hint"),
                relevant_child_keys=relevant,
            )
        )
    return queries


def _equispaced(pool_size: int, count: int, rng: random.Random) -> list[int]:
    """count indices spread across the pool, deterministic for a given
    rng state and always capped at pool_size."""
    count = min(count, pool_size)
    if count <= 0:
        return []
    indexes = [idx * pool_size // count for idx in range(count)]
    if count < pool_size:
        for position in range(count):
            base = indexes[position]
            window_end = min(
                indexes[position + 1] if position + 1 < count else pool_size,
                pool_size,
            )
            if window_end > base:
                indexes[position] = rng.randrange(base, window_end)
    return indexes


def _spread_over(quota: int, pool_sizes: dict[str, int]) -> dict[str, int]:
    """Distribute quota across documents round-robin, never exceeding a
    document's pool size; leftover quota (documents too small) is spread
    to the others."""
    allocation = {fid: 0 for fid in pool_sizes}
    remaining = quota
    while remaining > 0:
        progressed = False
        for fid, size in pool_sizes.items():
            if remaining == 0:
                break
            if allocation[fid] < size:
                allocation[fid] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return allocation


def load_golden(path: Path | None = None) -> list[dict]:
    path = path or GOLDEN_PATH
    entries = json.loads(path.read_text(encoding="utf-8"))
    for entry in entries:
        if "query" not in entry or "file_id" not in entry:
            raise ValueError(f"golden query missing query/file_id: {entry}")
    return entries


def queries_to_json(queries: list[ProxyQuery]) -> list[dict]:
    return [asdict(q) for q in queries]


def queries_from_json(entries: list[dict]) -> list[ProxyQuery]:
    return [ProxyQuery(**entry) for entry in entries]
