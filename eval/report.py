from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from eval.metrics import (
    MODE_FLAT,
    MODE_FLAT_SEM,
    MODE_TREE_CHUNK,
    MODE_TREE_SECTION,
    TIER_CHUNK,
    TIER_CUAD,
    TIER_GOLDEN,
    TIER_QASPER,
    TIER_SECTION,
    TIER_TECHQA,
)
from eval.runner import RunResult

"""Report writers: report.json (complete data) and report.md (compact
comparative tables)."""

_MODE_TITLES = {
    MODE_FLAT: "flat",
    MODE_FLAT_SEM: "flat-sem",
    MODE_TREE_CHUNK: "tree-chunk",
    MODE_TREE_SECTION: "tree-section",
}

_TIER_TITLES = {
    TIER_CHUNK: "chunk (exact chunk)",
    TIER_GOLDEN: "golden (file level)",
    TIER_SECTION: "section (children of parent)",
    TIER_QASPER: "qasper (gold evidence)",
    TIER_CUAD: "cuad (gold evidence)",
    TIER_TECHQA: "techqa (gold evidence)",
}

# display rows: (tier, metric key) shown in the quality table in this order
_QUALITY_ROWS = [
    (TIER_CHUNK, "hit"),
    (TIER_CHUNK, "mrr"),
    (TIER_CHUNK, "ndcg"),
    (TIER_CHUNK, "hit_answer_ready"),
    (TIER_CHUNK, "mrr_answer_ready"),
    (TIER_CHUNK, "hit_doc_routed"),
    (TIER_GOLDEN, "hit"),
    (TIER_GOLDEN, "mrr"),
    (TIER_SECTION, "precision"),
    (TIER_SECTION, "ndcg"),
    (TIER_SECTION, "coverage"),
    (TIER_SECTION, "expansion"),
    (TIER_SECTION, "direct"),
    (TIER_QASPER, "hit"),
    (TIER_QASPER, "mrr"),
    (TIER_QASPER, "ndcg"),
    (TIER_QASPER, "precision"),
    (TIER_QASPER, "coverage"),
    (TIER_QASPER, "expansion"),
    (TIER_QASPER, "direct"),
    (TIER_CUAD, "hit"),
    (TIER_CUAD, "mrr"),
    (TIER_CUAD, "ndcg"),
    (TIER_CUAD, "precision"),
    (TIER_CUAD, "coverage"),
    (TIER_CUAD, "expansion"),
    (TIER_CUAD, "direct"),
    (TIER_TECHQA, "hit"),
    (TIER_TECHQA, "mrr"),
    (TIER_TECHQA, "ndcg"),
    (TIER_TECHQA, "precision"),
    (TIER_TECHQA, "coverage"),
    (TIER_TECHQA, "expansion"),
    (TIER_TECHQA, "direct"),
]

_METRIC_TITLES = {
    "hit": "Hit@k",
    "mrr": "MRR@k",
    "ndcg": "nDCG@k",
    "precision": "P@k",
    "coverage": "SectionCoverage@k",
    "expansion": "SectionHitExpansion@k",
    "direct": "SectionHitDirect@k",
    "hit_answer_ready": "Hit@k (answer-ready)",
    "mrr_answer_ready": "MRR@k (answer-ready)",
    "hit_doc_routed": "Hit@k (doc-routed)",
}

# per-dataset note appended to the cost notes (the gold-relevance rule
# of the evidence tiers); a dataset missing here adds no note
DATASET_COST_NOTES = {
    "qasper": (
        "qasper gold chunks: containment after whitespace/case "
        "normalization, else token-level overlap >= 0.5 with the "
        "extractive span (evidence chain: spans, else highlighted "
        "evidence, else evidence paragraphs; FLOAT SELECTED "
        "figure/table placeholders dropped)"
    ),
    "cuad": (
        "cuad gold chunks: clause-type template as the query (pure "
        "benchmark text, no enrichment), evidence spans joined to the "
        "clause; a chunk is gold on containment after whitespace/case "
        "normalization, else token-level overlap >= 0.5 (English legal "
        "domain: SEC filings contracts, 41 clause types)"
    ),
    "cuad-natural": (
        "cuad-natural gold chunks: same contract sample, spans and gold "
        "mapping as cuad, with each clause-type template rewritten as a "
        "natural-language question (query phrasing variant only)"
    ),
    "techqa": (
        "techqa gold chunks: verbatim answer span of each answerable "
        "support-forum question; a chunk is gold on containment after "
        "whitespace/case normalization, else token-level overlap >= 0.5 "
        "(enterprise IT domain: IBM support technotes, English)"
    ),
}

# appended to the cost notes when --with-summary is active
WITH_SUMMARY_COST_NOTE = (
    "with-summary: one extra LLM call per document for the summary "
    "(model reused from --contextual config, temperature 0), cached on "
    "disk by sha1(file); independent of the contextual flag; the entry "
    "is indexed as a regular searchable document in both collections"
)

# appended to the cost notes when --with-questions is active
WITH_QUESTIONS_COST_NOTE = (
    "with-questions: one extra LLM call per document for the synthetic "
    "questions (inverse-HyDE; model reused from --contextual config, "
    "temperature 0), cached on disk by sha1(file); independent of the "
    "other flags; the entry is indexed as a regular searchable document "
    "in both collections"
)

# appended to the cost notes when --with-questions-chunk is active
WITH_QUESTIONS_CHUNK_COST_NOTE = (
    "with-questions-chunk: one extra LLM call per chunk for the synthetic "
    "questions (inverse-HyDE chunk variant, generated after the ingest), "
    "cached on disk by sha1(chunk key); a hit on an entry is scored as a "
    "hit on its parent chunk"
)

# appended to the cost notes when --with-questions-merged is active
WITH_QUESTIONS_MERGED_COST_NOTE = (
    "with-questions-merged: one extra LLM call per chunk for the synthetic "
    "questions (inverse-HyDE merged variant, generated after the ingest), "
    "cached on disk by sha1(chunk key); the questions are appended to the "
    "chunk text itself (one object per chunk, no extra entries), so the "
    "original chunk is replaced by a rewritten entry"
)

# appended to the cost notes when the searches run in a thread pool
# (QUERY_CONCURRENCY > 1); formatted with the pool size
QUERY_POOL_COST_NOTE = (
    "queries searched in a {}-thread pool (QUERY_CONCURRENCY): per-call "
    "p50/p95 latencies may inflate from client-side contention and "
    "queueing; the quality metrics are unaffected"
)

# appended to the cost notes when the ingests run in a thread pool
# (INGEST_CONCURRENCY > 1); formatted with the pool size
INGEST_POOL_COST_NOTE = (
    "documents ingested in a {}-thread pool (INGEST_CONCURRENCY): the "
    "per_file_seconds measured in the workers may inflate from "
    "server-side contention; the indexed content and the quality "
    "metrics are unaffected"
)


def build_report(
    run: RunResult,
    *,
    seed: int,
    section_window: int,
    k_list: list[int],
    embedding_model: str,
    rerank: bool,
    service_url: str,
    sdk_version: str,
    num_queries: int,
    out_dir: str,
    dataset: str = "demo",
    indexing: str = "both",
    modes: list[str] | None = None,
    repeats: int | None = None,
    skip_ingest: bool = False,
    keep_collections: bool = False,
    qasper_papers: int | None = None,
    cuad_contracts: int | None = None,
    techqa_docs: int | None = None,
    contextual: bool = False,
    with_summary: bool = False,
    with_questions: bool = False,
    with_questions_chunk: bool = False,
    with_questions_merged: bool = False,
    query_pool: int = 1,
    ingest_pool: int = 1,
) -> dict:
    corpus_meta: dict[str, dict] = {}
    tree_by_file: dict[str, int] = {}
    for child in run.tree_children:
        fid = child.file_id or child.chunk_id.rsplit("_c", 1)[0]
        tree_by_file[fid] = tree_by_file.get(fid, 0) + 1
    sections_by_file: dict[str, int] = {}
    for parent in run.tree_parents:
        fid = parent.file_id or parent.chunk_id.rsplit("_p", 1)[0]
        sections_by_file[fid] = sections_by_file.get(fid, 0) + 1
    for doc in run.corpus:
        corpus_meta[doc.file_id] = {
            "url": doc.url,
            "mime": doc.mime,
            "bytes": doc.nbytes,
            "sha1": doc.sha1,
            "cache_hit": doc.cache_hit,
            "n_chunks_tree": tree_by_file.get(doc.file_id, 0),
            "n_sections_tree": sections_by_file.get(doc.file_id, 0),
        }

    flat_chars = sum(len(child.text) for child in run.flat_children)
    tree_chars = sum(len(child.text) for child in run.tree_children) + sum(
        len(parent.text) for parent in run.tree_parents
    )
    flat_docs = run.flat.num_documents
    tree_docs = run.tree.num_documents
    # the memory overhead is a flat-vs-tree comparison: undefined when one
    # of the two collections was not built (--indexing flat/tree)
    overhead_pct = (
        (tree_docs - flat_docs) / flat_docs * 100.0 if flat_docs and tree_docs else None
    )

    cost_notes = [
        "token estimate applies to remote embedding mode only "
        "(builtin model runs server-side inside Typesense)",
        "with remote collections the service always reranks "
        "(bge-m3-reranker) and caches query embeddings (LRU 256): "
        "p50 latency is the warm-cache latency",
    ]
    note = DATASET_COST_NOTES.get(dataset)
    if note:
        cost_notes.append(note)
    if with_summary:
        cost_notes.append(WITH_SUMMARY_COST_NOTE)
    if with_questions:
        cost_notes.append(WITH_QUESTIONS_COST_NOTE)
    if with_questions_chunk:
        cost_notes.append(WITH_QUESTIONS_CHUNK_COST_NOTE)
    if with_questions_merged:
        cost_notes.append(WITH_QUESTIONS_MERGED_COST_NOTE)
    if query_pool > 1:
        cost_notes.append(QUERY_POOL_COST_NOTE.format(query_pool))
    if ingest_pool > 1:
        cost_notes.append(INGEST_POOL_COST_NOTE.format(ingest_pool))

    return {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "dataset": dataset,
            "indexing": indexing,
            "modes": modes or [],
            "repeats": repeats,
            "skip_ingest": skip_ingest,
            "keep_collections": keep_collections,
            "qasper_papers": qasper_papers,
            "cuad_contracts": cuad_contracts,
            "techqa_docs": techqa_docs,
            "section_window": section_window,
            "k_list": k_list,
            "num_queries": num_queries,
            "embedding_model": embedding_model,
            "reranker": (
                "bge-m3-reranker"
                if rerank or embedding_model.startswith("remote/")
                else "none"
            ),
            "rerank_requested": rerank,
            "query_pool": query_pool,
            "ingest_pool": ingest_pool,
            "contextual": contextual,
            "with_summary": with_summary,
            "with_questions": with_questions,
            "with_questions_chunk": with_questions_chunk,
            "with_questions_merged": with_questions_merged,
            "service_url": service_url,
            "sdk_version": sdk_version,
            "run_duration_seconds": round(run.duration_seconds, 3),
            "out_dir": out_dir,
        },
        "corpus": corpus_meta,
        "collections": {
            "flat": {
                "name": run.flat.collection_name,
                "num_documents": run.flat.num_documents,
                "ingest_seconds": run.flat.total_seconds,
                "per_file_seconds": run.flat.per_file_seconds,
            },
            "tree": {
                "name": run.tree.collection_name,
                "num_documents": run.tree.num_documents,
                "ingest_seconds": run.tree.total_seconds,
                "per_file_seconds": run.tree.per_file_seconds,
            },
        },
        "query_set": {
            "by_tier": _tier_counts(run.queries),
            "n_total": len(run.queries),
        },
        "quality": run.quality,
        "rank_distribution": run.rank_distribution,
        "quality_by_paper_size": run.quality_by_paper_size,
        # gold coverage is evidence-tier-specific: demo runs produce an
        # empty dict, never rendered
        "gold_coverage": run.gold_coverage,
        "jaccard_overlap": run.jaccard,
        "latency": run.latency,
        "cost": {
            "flat": {
                "num_documents": flat_docs,
                "embedded_texts": flat_docs,
                "ingest_characters": flat_chars,
                "tokens_estimate_chars_over_4": round(flat_chars / 4),
            },
            "tree": {
                "num_documents": tree_docs,
                "embedded_texts": tree_docs,
                "ingest_characters": tree_chars,
                "tokens_estimate_chars_over_4": round(tree_chars / 4),
            },
            "memory_overhead_pct": round(overhead_pct, 2)
            if overhead_pct is not None
            else None,
            "child_key_mismatches": run.child_key_mismatches,
            "notes": cost_notes,
        },
        "per_query": run.per_query,
    }


def _tier_counts(queries) -> dict[str, int]:
    counts: dict[str, int] = {}
    for query in queries:
        counts[query.tier] = counts.get(query.tier, 0) + 1
    return counts


def write_json(report: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def _fmt(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}"


def write_markdown(report: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "report.md"

    k_list = report["meta"]["k_list"]
    modes = sorted(
        {mode for tier in report["quality"].values() for mode in tier},
        key=_mode_order,
    )

    lines: list[str] = []
    lines.append("# Chunk tree vs flat retrieval — eval report")
    lines.append("")
    meta = report["meta"]
    lines.append(
        f"generated {meta['generated_at']} · seed {meta['seed']} · "
        f"section window K={meta['section_window']} · k={k_list} · "
        f"embedding `{meta['embedding_model']}` · "
        f"rerank requested: {meta['rerank_requested']}"
    )
    lines.append("")

    lines.append("## Quality")
    lines.append("")
    header = "| tier / metric | " + " | ".join(
        f"{_MODE_TITLES[m]} k={k}" for m in modes for k in k_list
    )
    lines.append(header + " |")
    lines.append("|---|" + "---|" * (len(modes) * len(k_list)))
    for tier, metric in _QUALITY_ROWS:
        row_values: list[str] = []
        for mode in modes:
            for k in k_list:
                value = (
                    report["quality"]
                    .get(tier, {})
                    .get(mode, {})
                    .get(str(k), {})
                    .get(metric)
                )
                row_values.append(_fmt(value))
        label = f"{_TIER_TITLES[tier]} · {_METRIC_TITLES[metric]}"
        lines.append(f"| {label} | " + " | ".join(row_values) + " |")
    for pair, per_k in report.get("jaccard_overlap", {}).items():
        row_values = [_fmt(per_k.get(str(k))) for k in k_list]
        lines.append(
            f"| all tiers · JaccardOverlap@k ({pair}) | "
            + " | ".join(row_values)
            + " |"
        )
    lines.append("")

    lines.extend(_rank_distribution_lines(report))
    lines.extend(_paper_size_lines(report))

    lines.append("## Latency (per-query medians, client-side)")
    lines.append("")
    lines.append("| mode | n | p50 (s) | p95 (s) | mean (s) |")
    lines.append("|---|---|---|---|---|")
    for mode, stats in report["latency"].items():
        lines.append(
            f"| {_MODE_TITLES.get(mode, mode)} | {stats['n']} "
            f"| {_fmt(stats['p50_seconds'])} | {_fmt(stats['p95_seconds'])} "
            f"| {_fmt(stats['mean_seconds'])} |"
        )
    lines.append("")

    lines.append("## Cost")
    lines.append("")
    flat_cost = report["cost"]["flat"]
    tree_cost = report["cost"]["tree"]
    overhead = report["cost"]["memory_overhead_pct"]
    tree_built = bool(report["collections"]["tree"]["name"])
    if tree_built:
        lines.append("| | flat | tree |")
        lines.append("|---|---|---|")
        tree_docs_cell = (
            f"{tree_cost['num_documents']} (overhead {overhead}%)"
            if overhead is not None
            else str(tree_cost["num_documents"])
        )
        lines.append(
            f"| documents indexed | {flat_cost['num_documents']} | {tree_docs_cell} |"
        )
        lines.append(
            f"| embedded texts | {flat_cost['embedded_texts']} "
            f"| {tree_cost['embedded_texts']} |"
        )
        lines.append(
            f"| ingest characters | {flat_cost['ingest_characters']} "
            f"| {tree_cost['ingest_characters']} |"
        )
        lines.append(
            f"| token estimate (chars/4) | {flat_cost['tokens_estimate_chars_over_4']} "
            f"| {tree_cost['tokens_estimate_chars_over_4']} |"
        )
        ingest_flat = report["collections"]["flat"]["ingest_seconds"]
        ingest_tree = report["collections"]["tree"]["ingest_seconds"]
        lines.append(
            f"| ingest wall-clock (s) | {_fmt(ingest_flat)} | {_fmt(ingest_tree)} |"
        )
    else:
        lines.append("| | flat |")
        lines.append("|---|---|")
        lines.append(f"| documents indexed | {flat_cost['num_documents']} |")
        lines.append(f"| embedded texts | {flat_cost['embedded_texts']} |")
        lines.append(f"| ingest characters | {flat_cost['ingest_characters']} |")
        lines.append(
            f"| token estimate (chars/4) | {flat_cost['tokens_estimate_chars_over_4']} |"
        )
        ingest_flat = report["collections"]["flat"]["ingest_seconds"]
        lines.append(f"| ingest wall-clock (s) | {_fmt(ingest_flat)} |")
    lines.append("")

    lines.extend(_comparison_lines(report))
    lines.extend(f"> {note}" for note in report["cost"]["notes"])
    lines.append("")

    lines.extend(_gold_coverage_lines(report))

    lines.append("## Corpus")
    lines.append("")
    lines.append("| file_id | chunks (tree) | sections (tree) | bytes | cache hit |")
    lines.append("|---|---|---|---|---|")
    for fid, info in report["corpus"].items():
        lines.append(
            f"| {fid} | {info['n_chunks_tree']} | {info['n_sections_tree']} "
            f"| {info['bytes']} | {info['cache_hit']} |"
        )
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _mode_order(mode: str) -> int:
    order = [MODE_FLAT, MODE_FLAT_SEM, MODE_TREE_CHUNK, MODE_TREE_SECTION]
    return order.index(mode) if mode in order else len(order)


def _rank_distribution_lines(report: dict) -> list[str]:
    """Histogram of the first relevant rank per mode (chunk-level
    rankings only; tree-section ranks sections, not chunks)."""
    distribution = report.get("rank_distribution") or {}
    if not distribution:
        return []
    k_list = report["meta"]["k_list"]
    k_max = max(k_list)
    bin_names = [str(k) for k in range(1, k_max + 1)] + [f">{k_max}"]
    lines: list[str] = []
    lines.append("## First relevant rank")
    lines.append("")
    lines.append(
        "Rank of the first relevant chunk per mode "
        "(tree-section excluded: it ranks section ids, not chunks)."
    )
    lines.append("")
    lines.append("| mode | n | " + " | ".join(bin_names) + " | mean | median |")
    lines.append("|---|" + "---|" * (len(bin_names) + 4))
    for mode in sorted(distribution, key=_mode_order):
        stats = distribution[mode]
        row = [str(stats.get("n_queries", 0))]
        row.extend(str(stats.get("histogram", {}).get(name, 0)) for name in bin_names)
        row.append(_fmt(stats.get("mean_rank")))
        row.append(_fmt(stats.get("median_rank")))
        lines.append(f"| {_MODE_TITLES.get(mode, mode)} | " + " | ".join(row) + " |")
    lines.append("")
    return lines


def _paper_size_lines(report: dict) -> list[str]:
    """Quality (Hit/MRR) per document-size bucket (terciles of indexed
    chunk count); buckets hold the full aggregate nesting
    (tier → mode → k → metric)."""
    size_quality = report.get("quality_by_paper_size") or {}
    if not size_quality:
        return []
    k_list = report["meta"]["k_list"]
    modes = sorted(
        {
            mode
            for tier_report in size_quality.values()
            for mode_report in tier_report.values()
            for mode in mode_report
        },
        key=_mode_order,
    )
    lines: list[str] = []
    lines.append("## Breakdown by document size")
    lines.append("")
    lines.append(
        "Terciles of indexed chunk count per document "
        "(short/medium/long); Hit@k and MRR@k per bucket."
    )
    lines.append("")
    header = "| bucket / metric | " + " | ".join(
        f"{_MODE_TITLES[m]} k={k}" for m in modes for k in k_list
    )
    lines.append(header + " |")
    lines.append("|---|" + "---|" * (len(modes) * len(k_list)))
    for bucket in ("short", "medium", "long"):
        bucket_quality = size_quality.get(bucket)
        if not bucket_quality:
            continue
        for tier, tier_quality in sorted(bucket_quality.items()):
            tier_label = _TIER_TITLES.get(tier, tier)
            for metric in ("hit", "mrr"):
                row_values: list[str] = []
                for mode in modes:
                    for k in k_list:
                        value = tier_quality.get(mode, {}).get(str(k), {}).get(metric)
                        row_values.append(_fmt(value))
                lines.append(
                    f"| {bucket} · {tier_label} · {_METRIC_TITLES[metric]} | "
                    + " | ".join(row_values)
                    + " |"
                )
    lines.append("")
    return lines


_GOLD_COVERAGE_TITLES = {
    "qasper": "## Qasper gold coverage",
    "cuad": "## Cuad gold coverage",
    "techqa": "## TechQA gold coverage",
}

_GOLD_COVERAGE_NOTES = {
    "qasper": (
        "> Dataset: Qasper dev split (AllenAI) — 281 English NLP papers, "
        "real annotator questions with evidence-level relevance "
        "(extractive spans, else highlighted evidence, else evidence "
        "paragraphs; 'FLOAT SELECTED' figure/table placeholders dropped). "
        "Questions without gold (unanswerable, or evidence matching no "
        "indexed chunk) stay in queries.json but are excluded from the "
        "quality aggregation. A chunk is gold when the normalized span "
        "is contained in it or the token-level overlap reaches 0.5."
    ),
    "cuad": (
        "> Dataset: CUAD v1 (The Atticus Project, MIT license) — 510 "
        "English legal contracts from SEC filings, 41 clause-type "
        "templates (non-natural wording by design: the query is the "
        "published template, with no enrichment). Relevance is "
        "evidence-level: the annotated spans of each present clause "
        "type, mapped to chunks by normalized containment or "
        "token-level overlap reaching 0.5. Absent clauses ('None') and "
        "clauses whose spans match no indexed chunk stay in queries.json "
        "but are excluded from the quality aggregation."
    ),
    "techqa": (
        "> Dataset: TechQA (IBM, CDLA-Permissive 1.0) — real user "
        "questions from the IBM support forum (910 in train+dev, 610 "
        "answerable) over IBM enterprise IT technotes; the indexed "
        "corpus is the 496 documents referenced as gold by those "
        "questions (the ~28k candidate-pool documents are not indexed). "
        "Relevance is evidence-level: one verbatim answer span per "
        "answerable question from a single annotator (a few spans fail "
        "even a raw substring check against the document), mapped to "
        "chunks by normalized containment or token-level overlap "
        "reaching 0.5 — noisier gold than qasper/cuad, so these "
        "coverage stats are binding. Questions without a gold document "
        "(ANSWERABLE=N) or whose spans match no indexed chunk stay in "
        "queries.json but are excluded from the quality aggregation."
    ),
}


def _gold_coverage_lines(report: dict) -> list[str]:
    gold = report.get("gold_coverage") or {}
    if not gold:
        return []
    dataset = (report.get("meta") or {}).get("dataset") or "qasper"
    lines: list[str] = []
    lines.append(_GOLD_COVERAGE_TITLES.get(dataset, "## Gold coverage"))
    lines.append("")
    for key, value in gold.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    # dataset variants (e.g. cuad-natural) inherit the base dataset note
    note = _GOLD_COVERAGE_NOTES.get(dataset)
    if note is None:
        dataset = "cuad" if dataset.startswith("cuad") else "qasper"
        note = _GOLD_COVERAGE_NOTES[dataset]
    lines.append(note)
    lines.append(
        "> Nota stabilità: a parità di punteggio il motore può ordinare i "
        "chunk in modo diverso tra run (tie-break su id Typesense, massimi "
        "su flat-sem); le metriche possono derivare di poche millesimi "
        "tra run identiche."
    )
    lines.append("")
    return lines


def _comparison_lines(report: dict) -> list[str]:
    k_list = report["meta"]["k_list"]
    quality = report["quality"]
    lines: list[str] = []

    def _mean_for(tier: str, metric: str, mode: str) -> float | None:
        per_k = quality.get(tier, {}).get(mode, {})
        values = [(per_k.get(str(k)) or {}).get(metric) for k in k_list]
        defined = [v for v in values if v is not None]
        if not defined:
            return None
        return sum(defined) / len(defined)

    def _delta(tier: str, metric: str, tree_mode: str) -> float | None:
        flat_mean = _mean_for(tier, metric, MODE_FLAT)
        tree_mean = _mean_for(tier, metric, tree_mode)
        if flat_mean is None or tree_mean is None:
            return None
        return tree_mean - flat_mean

    d_mrr = _delta(TIER_CHUNK, "mrr", MODE_TREE_CHUNK)
    if d_mrr is not None:
        lines.append(
            f"- ΔMRR (chunk tier, tree-chunk − flat, mean over k={k_list}): "
            f"{d_mrr:+.3f}"
        )
    d_ndcg = _delta(TIER_CHUNK, "ndcg", MODE_TREE_CHUNK)
    if d_ndcg is not None:
        lines.append(
            f"- ΔnDCG (chunk tier, tree-chunk − flat, mean over k={k_list}): "
            f"{d_ndcg:+.3f}"
        )
    overhead = report["cost"]["memory_overhead_pct"]
    if overhead is not None:
        lines.append(
            f"- tree memory overhead: {overhead:+.2f}% documents "
            f"({report['cost']['tree']['num_documents']} vs "
            f"{report['cost']['flat']['num_documents']})"
        )
    d_cov = _delta(TIER_SECTION, "coverage", MODE_TREE_CHUNK)
    if d_cov is not None:
        lines.append(
            f"- ΔSectionCoverage (tree-chunk − flat, mean over k={k_list}): "
            f"{d_cov:+.3f}"
        )
    exp_mean = _mean_for(TIER_SECTION, "expansion", MODE_TREE_CHUNK)
    if exp_mean is not None:
        lines.append(
            f"- SectionHitExpansion (tree-chunk, mean over k={k_list}): {exp_mean:.3f}"
        )
    return lines
