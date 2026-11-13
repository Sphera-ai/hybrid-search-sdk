from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests as req

from eval.corpus import MIN_CORPUS_SIZE, CorpusDoc, canonical_key
from eval.datasets import DATASET_DEMO, DATASETS
from eval.metrics import (
    EVIDENCE_TIERS,
    MODE_FLAT,
    MODE_FLAT_SEM,
    MODE_TREE_CHUNK,
    MODE_TREE_SECTION,
    TIER_CHUNK,
    TIER_GOLDEN,
    TIER_SECTION,
    QueryEval,
    aggregate,
    aggregate_jaccard,
    first_relevant_rank,
    mean,
    percentile,
)
from eval.queryset import (
    ExportedChild,
    ExportedParent,
    ProxyQuery,
    queries_to_json,
)
from hybridsearch import (
    ChunkMod,
    Document,
    DocumentInformations,
    HybridSearch,
    Preprocessing,
)
from hybridsearch.models import Filter, Operator

"""Twin-collection runner: creates one flat and one tree collection over
the same corpus, ingests with timing, exports the indexed chunks from
Typesense, executes the query set in every search mode with client-side
timing and assembles the raw (pre-report) results.
"""

logger = logging.getLogger(__name__)

EXPORT_FIELDS = "id,text,file_id,chunk_level,parent_chunk_id"

ALL_MODES = [MODE_FLAT, MODE_FLAT_SEM, MODE_TREE_CHUNK, MODE_TREE_SECTION]

PAPER_SIZE_BUCKETS = ("short", "medium", "long")


class EvalError(RuntimeError):
    pass


@dataclass
class IngestStats:
    collection_name: str
    per_file_seconds: dict[str, float] = field(default_factory=dict)
    num_documents: int = 0
    total_seconds: float | None = None


@dataclass
class RunResult:
    corpus: list[CorpusDoc]
    flat: IngestStats
    tree: IngestStats
    flat_children: list[ExportedChild]
    tree_children: list[ExportedChild]
    tree_parents: list[ExportedParent]
    child_key_mismatches: int
    queries: list[ProxyQuery]
    quality: dict
    jaccard: dict
    latency: dict
    per_query: list[dict]
    duration_seconds: float
    rank_distribution: dict = field(default_factory=dict)
    quality_by_paper_size: dict = field(default_factory=dict)
    gold_coverage: dict = field(default_factory=dict)


def typesense_export(
    typesense_url: str, api_key: str, collection_name: str
) -> list[dict]:
    """Direct read-only Typesense export (the SDK does not expose it)."""
    response = req.get(
        f"{typesense_url}/collections/{collection_name}/documents/export",
        headers={"X-TYPESENSE-API-KEY": api_key},
        params={"include_fields": EXPORT_FIELDS},
        timeout=120,
    )
    if response.status_code != 200:
        raise EvalError(
            f"export failed for {collection_name}: "
            f"HTTP {response.status_code} {response.text[:200]}"
        )
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def _documents(
    docs: list[CorpusDoc], build_tree: bool, section_window: int
) -> list[Document]:
    return [
        Document(
            preprocessing=Preprocessing(
                chunk_mode=ChunkMod.SENTENCE,
                chunk_size=100,
                overlap_size=20,
                build_tree=build_tree,
                section_window=section_window,
            ),
            default_fields=DocumentInformations(file_id=doc.file_id),
            file=doc.data_uri,
            fields={},
        )
        for doc in docs
    ]


def _split_export(docs: list[dict]) -> tuple[list[ExportedChild], list[ExportedParent]]:
    children: list[ExportedChild] = []
    parents: list[ExportedParent] = []
    for doc in docs:
        if doc.get("chunk_level", 0) == 1:
            parents.append(
                ExportedParent(
                    chunk_id=doc["id"],
                    text=doc.get("text", ""),
                    child_keys=[],
                    file_id=doc.get("file_id", ""),
                )
            )
        else:
            children.append(
                ExportedChild(
                    chunk_id=doc["id"],
                    canonical_key=canonical_key(doc["file_id"], doc["text"]),
                    text=doc["text"],
                    parent_id=doc.get("parent_chunk_id"),
                    file_id=doc.get("file_id", ""),
                )
            )
    return children, parents


def _attach_children(
    parents: list[ExportedParent], children: list[ExportedChild]
) -> None:
    by_parent: dict[str, list[str]] = {}
    for child in children:
        if child.parent_id:
            by_parent.setdefault(child.parent_id, []).append(child.canonical_key)
    for parent in parents:
        parent.child_keys = by_parent.get(parent.chunk_id, [])


def _group_by_file(items: list, marker: str) -> dict[str, list]:
    """Group exported chunks by their raw file_id (the field from the
    export; chunk ids hold a service-sanitized prefix that diverges as
    soon as the file_id contains characters like dots), keeping the
    id-suffix order within each file."""
    grouped: dict[str, list] = {}
    for item in items:
        fid = item.file_id or item.chunk_id.rsplit(marker, 1)[0]
        grouped.setdefault(fid, []).append(item)

    def _suffix(item) -> int:
        return int(item.chunk_id.rsplit(marker, 1)[1])

    for value in grouped.values():
        value.sort(key=_suffix)
    return grouped


def _tier_mode_applicable(tier: str, mode: str) -> bool:
    # tree-section returns parents, never children: chunk-tier metrics are
    # meaningless for it
    return not (tier == TIER_CHUNK and mode == MODE_TREE_SECTION)


class Runner:
    def __init__(
        self,
        hs: HybridSearch,
        typesense_url: str,
        api_key: str,
        out_dir: Path,
        *,
        corpus_ids: list[str],
        num_queries: int,
        seed: int,
        section_window: int,
        embedding_model,
        k_list: list[int],
        repeats: int,
        rerank: bool,
        modes: list[str],
        keep_collections: bool,
        skip_ingest: bool = False,
        existing_collections: tuple[str, str] | None = None,
        dataset: str = DATASET_DEMO,
        qasper_papers: int = 150,
        qasper_include_unanswerable: bool = False,
        cuad_contracts: int = 100,
        cuad_include_absent: bool = False,
    ):
        self.hs = hs
        self.typesense_url = typesense_url
        self.api_key = api_key
        self.out_dir = out_dir
        self.corpus_ids = corpus_ids
        self.num_queries = num_queries
        self.seed = seed
        self.section_window = section_window
        self.embedding_model = embedding_model
        self.k_list = sorted(k_list)
        self.repeats = repeats
        self.rerank = rerank
        self.modes = modes
        self.keep_collections = keep_collections
        self.skip_ingest = skip_ingest
        self.existing_collections = existing_collections
        self.dataset = dataset
        self.qasper_papers = qasper_papers
        self.qasper_include_unanswerable = qasper_include_unanswerable
        self.cuad_contracts = cuad_contracts
        self.cuad_include_absent = cuad_include_absent
        self._created: list[str] = []
        self._flat_name = ""
        self._tree_name = ""
        self._parents_by_file: dict[str, list[ExportedParent]] = {}

    # -- ingest ----------------------------------------------------------

    def _load_docs(self) -> tuple[list[CorpusDoc], list[str]]:
        """Corpus for the selected dataset (per-dataset wiring lives in
        eval.datasets): demo docs (cached downloads) or the seeded
        sample of Qasper papers / CUAD contracts, deterministic for a
        given seed."""
        return DATASETS[self.dataset].load_docs(self)

    def _make_document(self, doc: CorpusDoc, build_tree: bool) -> Document:
        return Document(
            preprocessing=Preprocessing(
                chunk_mode=ChunkMod.SENTENCE,
                chunk_size=100,
                overlap_size=20,
                build_tree=build_tree,
                section_window=self.section_window,
            ),
            default_fields=DocumentInformations(file_id=doc.file_id),
            file=doc.data_uri,
            fields={},
        )

    def _create_collections(
        self, stamp: str
    ) -> tuple[IngestStats, IngestStats, list[CorpusDoc]]:
        docs, failed = self._load_docs()
        logger.info(
            "corpus ready: %d docs (%s), download failures: %s",
            len(docs),
            ", ".join(d.file_id for d in docs),
            failed or "none",
        )

        self._flat_name = f"eval_flat_{stamp}"
        self._tree_name = f"eval_tree_{stamp}"
        self._created = [self._flat_name, self._tree_name]
        self.hs.create_collection(self._flat_name, model_name=self.embedding_model)
        self.hs.create_collection(self._tree_name, model_name=self.embedding_model)

        flat_times: dict[str, float] = {}
        tree_times: dict[str, float] = {}
        ingested: list[CorpusDoc] = []
        for doc in docs:
            try:
                start = time.perf_counter()
                self.hs.create_document(
                    self._flat_name, self._make_document(doc, build_tree=False)
                )
                flat_times[doc.file_id] = time.perf_counter() - start
            except Exception as exc:
                logger.warning("flat ingest failed for %s: %s", doc.file_id, exc)
                continue
            # a tree-only failure would break the pairing: fatal, since the
            # flat copy cannot be un-ingested
            try:
                start = time.perf_counter()
                self.hs.create_document(
                    self._tree_name, self._make_document(doc, build_tree=True)
                )
                tree_times[doc.file_id] = time.perf_counter() - start
            except Exception as exc:
                raise EvalError(
                    f"tree ingest failed for {doc.file_id} (flat succeeded): {exc}"
                ) from exc
            ingested.append(doc)

        if len(ingested) < min(MIN_CORPUS_SIZE, len(docs)):
            raise EvalError(
                f"only {len(ingested)} of {len(docs)} corpus documents ingested "
                f"(need {min(MIN_CORPUS_SIZE, len(docs))}); aborting"
            )
        if len(ingested) < len(docs):
            logger.warning(
                "continuing with %d of %d documents", len(ingested), len(docs)
            )

        flat_stats = IngestStats(
            collection_name=self._flat_name,
            per_file_seconds=flat_times,
            num_documents=self.hs.get_collection(self._flat_name)["num_documents"],
            total_seconds=sum(flat_times.values()),
        )
        tree_stats = IngestStats(
            collection_name=self._tree_name,
            per_file_seconds=tree_times,
            num_documents=self.hs.get_collection(self._tree_name)["num_documents"],
            total_seconds=sum(tree_times.values()),
        )
        return flat_stats, tree_stats, ingested

    # -- search ----------------------------------------------------------

    def _search(self, mode: str, query: str, num_results: int) -> list[dict]:
        if mode == MODE_FLAT:
            hits = self.hs.hybrid_search(
                collection_name=self._flat_name,
                query=query,
                num_results=num_results,
                ft_search_field="text",
                rerank=self.rerank,
            )
        elif mode == MODE_FLAT_SEM:
            hits = self.hs.semantic_search(
                collection_name=self._flat_name,
                query=query,
                num_results=num_results,
                rerank=self.rerank,
            )
        elif mode == MODE_TREE_CHUNK:
            hits = self.hs.hybrid_search(
                collection_name=self._tree_name,
                query=query,
                num_results=num_results,
                ft_search_field="text",
                rerank=self.rerank,
            )
        elif mode == MODE_TREE_SECTION:
            hits = self.hs.hybrid_search(
                collection_name=self._tree_name,
                query=query,
                num_results=num_results,
                ft_search_field="text",
                rerank=self.rerank,
                filters=[Filter(field="chunk_level", operator=Operator.EQUAL, value=1)],
                include_sections=True,
            )
        else:
            raise EvalError(f"unknown mode {mode}")
        return hits or []

    def _query_eval(self, query: ProxyQuery, mode: str, hits: list[dict]) -> QueryEval:
        ranked: list[str] = []
        parents: list[str | None] = []
        if mode == MODE_TREE_SECTION:
            for hit in hits:
                ranked.append(hit["document"]["id"])
                parents.append(None)
        else:
            for hit in hits:
                doc = hit["document"]
                ranked.append(canonical_key(doc["file_id"], doc.get("text", "")))
                parents.append(doc.get("parent_chunk_id"))

        if query.tier == TIER_SECTION:
            if mode == MODE_TREE_SECTION:
                relevant = {query.target_section_id}
            else:
                relevant = set(query.relevant_child_keys)
        elif query.tier == TIER_GOLDEN and mode == MODE_TREE_SECTION:
            relevant = {
                parent.chunk_id
                for parent in self._parents_by_file.get(query.file_id, [])
            }
        elif query.tier in EVIDENCE_TIERS:
            # chunk modes: gold evidence chunks; tree-section: the
            # parents containing at least one gold chunk
            relevant = (
                set(query.gold_parent_ids)
                if mode == MODE_TREE_SECTION
                else set(query.relevant_child_keys)
            )
        else:
            relevant = set(query.relevant_child_keys)

        return QueryEval(
            query_id=query.query_id,
            tier=query.tier,
            mode=mode,
            file_id=query.file_id,
            ranked=ranked,
            relevant=relevant,
            parents=parents,
            target_section=query.target_section_id,
            gold_parents=set(query.gold_parent_ids),
        )

    # -- main ------------------------------------------------------------

    def run(self, stamp: str, queries: list[ProxyQuery] | None = None) -> RunResult:
        start = time.perf_counter()

        if self.skip_ingest and self.existing_collections:
            self._flat_name, self._tree_name = self.existing_collections
            docs, _ = self._load_docs()
            flat_stats = IngestStats(
                collection_name=self._flat_name,
                num_documents=self.hs.get_collection(self._flat_name)["num_documents"],
            )
            tree_stats = IngestStats(
                collection_name=self._tree_name,
                num_documents=self.hs.get_collection(self._tree_name)["num_documents"],
            )
        else:
            flat_stats, tree_stats, docs = self._create_collections(stamp)

        flat_children, _ = _split_export(
            typesense_export(
                self.typesense_url, self.api_key, flat_stats.collection_name
            )
        )
        tree_children, tree_parents = _split_export(
            typesense_export(
                self.typesense_url, self.api_key, tree_stats.collection_name
            )
        )
        _attach_children(tree_parents, tree_children)
        self._parents_by_file = _group_by_file(tree_parents, "_p")

        children_by_file: dict[str, list[ExportedChild]] = _group_by_file(
            tree_children, "_c"
        )

        flat_keys = {child.canonical_key for child in flat_children}
        tree_keys = {child.canonical_key for child in tree_children}
        child_key_mismatches = len(flat_keys ^ tree_keys)
        if child_key_mismatches:
            logger.warning(
                "flat/tree child texts differ for %d canonical keys: "
                "cross-collection comparisons are degraded",
                child_key_mismatches,
            )

        gold_coverage: dict = {}
        if queries is None:
            queries, gold_coverage = DATASETS[self.dataset].build_queries(
                self, children_by_file, self._parents_by_file
            )
        logger.info("query set ready: %d queries", len(queries))

        num_results = max(self.k_list)
        per_query_records: list[dict] = []
        evals: list[QueryEval] = []
        skipped_no_gold = 0
        for index, query in enumerate(queries):
            # evidence-tier queries whose gold matches no indexed chunk
            # (and absent/unanswerable ones, when included) would only
            # produce all-zero metrics: they stay in queries.json but
            # are kept out of the search and the quality aggregation
            if query.tier in EVIDENCE_TIERS and not query.relevant_child_keys:
                skipped_no_gold += 1
                continue
            record: dict = {
                "query_id": query.query_id,
                "tier": query.tier,
                "file_id": query.file_id,
                "target_section": query.target_section_id,
                "modes": {},
            }
            for mode in self.modes:
                if not _tier_mode_applicable(query.tier, mode):
                    continue
                times: list[float] = []
                first_hits: list[dict] = []
                for _ in range(self.repeats):
                    t0 = time.perf_counter()
                    hits = self._search(mode, query.query, num_results)
                    times.append(time.perf_counter() - t0)
                    if not first_hits:
                        first_hits = hits
                qe = self._query_eval(query, mode, first_hits)
                evals.append(qe)
                record["modes"][mode] = {
                    "times": times,
                    "median": median(times),
                    "ranked": qe.ranked,
                    "parents": qe.parents,
                }
            per_query_records.append(record)
            if (index + 1) % 10 == 0:
                logger.info("searched %d/%d queries", index + 1, len(queries))

        quality = aggregate(evals, self.k_list)
        if DATASETS[self.dataset].tier in EVIDENCE_TIERS:
            gold_coverage["n_queries_skipped_no_gold"] = skipped_no_gold
        rank_distribution = _rank_distribution(evals, self.modes, self.k_list)
        size_buckets = _size_buckets(
            {fid: len(children) for fid, children in children_by_file.items()}
        )
        quality_by_paper_size: dict[str, dict] = {}
        for bucket in PAPER_SIZE_BUCKETS:
            subset = [qe for qe in evals if size_buckets.get(qe.file_id) == bucket]
            if subset:
                quality_by_paper_size[bucket] = aggregate(subset, self.k_list)
        jaccard: dict[str, dict] = {}
        for mode_a in (MODE_FLAT, MODE_FLAT_SEM):
            if mode_a in self.modes and MODE_TREE_CHUNK in self.modes:
                jaccard[f"{mode_a}|{MODE_TREE_CHUNK}"] = aggregate_jaccard(
                    evals, mode_a, MODE_TREE_CHUNK, self.k_list
                )

        latency: dict[str, dict] = {}
        for mode in self.modes:
            medians = [
                record["modes"][mode]["median"]
                for record in per_query_records
                if mode in record["modes"]
            ]
            samples = [
                t
                for record in per_query_records
                if mode in record["modes"]
                for t in record["modes"][mode]["times"]
            ]
            latency[mode] = {
                "n": len(medians),
                "p50_seconds": percentile(medians, 50),
                "p95_seconds": percentile(medians, 95),
                "mean_seconds": mean(medians),
                "all_samples_n": len(samples),
            }

        duration = time.perf_counter() - start
        return RunResult(
            corpus=docs,
            flat=flat_stats,
            tree=tree_stats,
            flat_children=flat_children,
            tree_children=tree_children,
            tree_parents=tree_parents,
            child_key_mismatches=child_key_mismatches,
            queries=queries,
            quality=quality,
            jaccard=jaccard,
            latency=latency,
            per_query=per_query_records,
            duration_seconds=duration,
            rank_distribution=rank_distribution,
            quality_by_paper_size=quality_by_paper_size,
            gold_coverage=gold_coverage,
        )

    # -- persistence / teardown -------------------------------------------

    def save_run_files(self, run: RunResult) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "collections.json").write_text(
            json.dumps(
                {"flat": run.flat.collection_name, "tree": run.tree.collection_name},
                indent=2,
            ),
            encoding="utf-8",
        )
        (self.out_dir / "queries.json").write_text(
            json.dumps(queries_to_json(run.queries), indent=2), encoding="utf-8"
        )

    def teardown(self) -> None:
        for name in self._created:
            if not name.startswith("eval_"):
                # never touch anything the tool did not create
                continue
            try:
                self.hs.delete_collection(name)
                logger.info("deleted collection %s", name)
            except Exception as exc:
                logger.warning("could not delete %s: %s", name, exc)


def _rank_bin_key(name: str) -> tuple[int, int]:
    if name.startswith(">"):
        return (1, 0)
    return (0, int(name))


def _rank_distribution(
    evals: list[QueryEval], modes: list[str], k_list: list[int]
) -> dict[str, dict]:
    """Histogram of the first-relevant-rank per chunk-level mode
    (tree-section rankings are section ids, not chunk ranks); queries
    with no relevant hit bin beyond max(k)."""
    k_max = max(k_list)
    distribution: dict[str, dict] = {}
    for mode in modes:
        if mode == MODE_TREE_SECTION:
            continue
        ranks = [
            first_relevant_rank(qe.ranked, qe.relevant)
            for qe in evals
            if qe.mode == mode
        ]
        if not ranks:
            continue
        histogram: dict[str, int] = {}
        found: list[int] = []
        for rank in ranks:
            if rank is None or rank > k_max:
                bin_name = f">{k_max}"
            else:
                bin_name = str(rank)
                found.append(rank)
            histogram[bin_name] = histogram.get(bin_name, 0) + 1
        distribution[mode] = {
            "n_queries": len(ranks),
            "histogram": {
                key: histogram[key] for key in sorted(histogram, key=_rank_bin_key)
            },
            "mean_rank": mean(found),
            "median_rank": percentile(found, 50),
        }
    return distribution


def _size_buckets(counts: dict[str, int]) -> dict[str, str]:
    """short/medium/long terciles by indexed-chunk count (ties broken by
    file id, deterministic)."""
    ordered = sorted(counts, key=lambda fid: (counts[fid], fid))
    if not ordered:
        return {}
    buckets: dict[str, str] = {}
    for position, fid in enumerate(ordered):
        tercile = min(position * 3 // len(ordered), 2)
        buckets[fid] = PAPER_SIZE_BUCKETS[tercile]
    return buckets


def median(values: list[float]) -> float:
    """Median of a non-empty list (no third-party deps)."""
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2
