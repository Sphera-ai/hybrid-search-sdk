from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from eval.questions import (
    QuestionsGenerationError,
    generate_questions,
    questions_entry_text,
)
from eval.summary import (
    SummaryGenerationError,
    document_text,
    generate_summary,
    summary_entry_fields,
)
from hybridsearch import (
    ChunkMod,
    Document,
    DocumentInformations,
    Entry,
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

# per-chunk synthetic questions generated concurrently within one document
# set (I/O-bound calls on the LLM provider): bounded so provider rate limits
# are absorbed by the retry backoff instead of failing chunks
QUESTIONS_CONCURRENCY = int(os.getenv("QUESTIONS_CONCURRENCY", "8"))

# document-level LLM generations (summary + per-document questions) run in a
# bounded thread pool in the pre-generation pass: 1 keeps the sequential
# behavior
SUMMARY_CONCURRENCY = int(os.getenv("SUMMARY_CONCURRENCY", "1"))

# per-document ingests (flat + tree create_document and the entry uploads,
# I/O-bound calls on the hybrid-search service) run in a bounded thread
# pool in _create_collections: 1 keeps the sequential behavior; with a pool
# > 1 the per-file latencies may inflate from server-side contention, the
# indexed content and the quality metrics are unaffected
INGEST_CONCURRENCY = int(os.getenv("INGEST_CONCURRENCY", "4"))

# query searches (one _search call per query/mode/repeat, I/O-bound on the
# hybrid-search service) run in a bounded thread pool in run(): 1 keeps the
# sequential behavior; with a pool > 1 the per-call latencies may inflate
# from client-side contention, the quality metrics are unaffected
QUERY_CONCURRENCY = int(os.getenv("QUERY_CONCURRENCY", "8"))

# merged-variant chunk rewrites (one delete_entries + create_entry pair per
# chunk, I/O-bound on the hybrid-search service and on the remote embedding)
# run in a bounded thread pool in _merge_questions_into_chunks: the tasks
# touch distinct documents, so the resulting index is identical to the
# sequential flow; 1 keeps the sequential behavior
QUESTIONS_MERGE_CONCURRENCY = int(os.getenv("QUESTIONS_MERGE_CONCURRENCY", "4"))

ALL_MODES = [MODE_FLAT, MODE_FLAT_SEM, MODE_TREE_CHUNK, MODE_TREE_SECTION]

# --indexing: which collections to build (the modes backed by a missing
# collection are skipped at search time)
INDEXING_BOTH = "both"
INDEXING_FLAT = "flat"
INDEXING_TREE = "tree"
INDEXING_CHOICES = (INDEXING_BOTH, INDEXING_FLAT, INDEXING_TREE)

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
class _IngestOutcome:
    """Per-document result of one pooled ingest task: tasks never raise
    and never log, failures travel in the outcome and are handled by the
    main thread in the original document order."""

    doc: CorpusDoc
    flat_seconds: float | None = None
    tree_seconds: float | None = None
    skip_warning: str | None = None
    fatal: EvalError | None = None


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
    query_pool: int = 1
    ingest_pool: int = 1


def typesense_export(
    typesense_url: str,
    api_key: str,
    collection_name: str,
    include_fields: str | None = EXPORT_FIELDS,
) -> list[dict]:
    """Direct read-only Typesense export (the SDK does not expose it)."""
    params: dict = {}
    if include_fields is not None:
        params["include_fields"] = include_fields
    response = req.get(
        f"{typesense_url}/collections/{collection_name}/documents/export",
        headers={"X-TYPESENSE-API-KEY": api_key},
        params=params,
        timeout=120,
    )
    if response.status_code != 200:
        raise EvalError(
            f"export failed for {collection_name}: "
            f"HTTP {response.status_code} {response.text[:200]}"
        )
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def _summary_entry_keys(docs: list[dict]) -> set[str]:
    """Canonical keys of the summary entries in a full export: the summary
    entries carry the zero page/sentence fingerprint with empty prev/next
    chain links (verified: exactly one per file_id)."""
    keys: set[str] = set()
    for doc in docs:
        if (
            doc.get("start_page") == 0
            and doc.get("end_page") == 0
            and doc.get("start_sentence") == 0
            and doc.get("end_sentence") == 0
            and not doc.get("prev_chunk")
            and not doc.get("next_chunk")
        ):
            keys.add(canonical_key(doc["file_id"], doc["text"]))
    return keys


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
    id-suffix order within each file. Ids without a <marker><n> suffix
    (summary entries, from --with-summary) sort after the chunks."""
    grouped: dict[str, list] = {}
    for item in items:
        fid = item.file_id or item.chunk_id.rsplit(marker, 1)[0]
        grouped.setdefault(fid, []).append(item)

    def _suffix(item) -> tuple[int, int]:
        parts = item.chunk_id.rsplit(marker, 1)
        if len(parts) == 2 and parts[1].isdigit():
            return (0, int(parts[1]))
        # ids without a <marker><n> suffix (summary entries carry a
        # Typesense-assigned id) keep export order after the chunks
        return (1, 0)

    for value in grouped.values():
        value.sort(key=_suffix)
    return grouped


def subsample_queries(
    queries: list[ProxyQuery], num_queries: int, seed: int
) -> list[ProxyQuery]:
    """Deterministic seeded subsample of a dataset query set (--queries on
    the full-corpus datasets, whose built query set is otherwise fixed):
    same seed and corpus, same queries. A num_queries that covers the
    whole set is a no-op."""
    if num_queries >= len(queries):
        return queries
    rng = random.Random(seed)
    return sorted(rng.sample(queries, num_queries), key=lambda q: q.query_id)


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
        indexing: str = INDEXING_BOTH,
        keep_collections: bool,
        skip_ingest: bool = False,
        existing_collections: tuple[str, str] | None = None,
        dataset: str = DATASET_DEMO,
        qasper_papers: int = 150,
        qasper_include_unanswerable: bool = False,
        cuad_contracts: int = 100,
        cuad_include_absent: bool = False,
        techqa_docs: int = 550,
        techqa_doc_offset: int | None = None,
        contextual: bool = False,
        with_summary: bool = False,
        with_questions: bool = False,
        with_questions_chunk: bool = False,
        with_questions_merged: bool = False,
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
        if indexing not in INDEXING_CHOICES:
            raise EvalError(
                f"unknown indexing {indexing!r}; valid: {', '.join(INDEXING_CHOICES)}"
            )
        self.indexing = indexing
        self.keep_collections = keep_collections
        self.skip_ingest = skip_ingest
        self.existing_collections = existing_collections
        self.dataset = dataset
        self.qasper_papers = qasper_papers
        self.qasper_include_unanswerable = qasper_include_unanswerable
        self.cuad_contracts = cuad_contracts
        self.cuad_include_absent = cuad_include_absent
        self.techqa_docs = techqa_docs
        self.techqa_doc_offset = techqa_doc_offset
        # applied to BOTH collections: queries/gold are rebuilt from the
        # tree export, so the flat and tree texts must stay aligned
        self.contextual = contextual
        # applied to BOTH collections: one LLM-generated summary entry per
        # document alongside the chunks (AVA production behavior); the
        # collections are created with prev_next_chunks=True like AVA
        self.with_summary = with_summary
        # applied to BOTH collections: one LLM-generated synthetic-questions
        # entry per document alongside the chunks (inverse-HyDE);
        # independent of --contextual and --with-summary, it reuses the
        # summary entry schema, so prev_next_chunks applies to it too
        self.with_questions = with_questions
        # per-chunk variant of --with-questions: one questions entry per
        # EXPORTED chunk, generated after the ingest (chunk texts exist
        # only server-side); a hit on an entry is scored as a hit on its
        # parent chunk via _entry_chunk_map
        self.with_questions_chunk = with_questions_chunk
        # merged variant of the per-chunk questions: the questions are
        # appended to the chunk text itself (one object per chunk, no
        # extra entries); the rewritten chunk is scored on its original
        # canonical key via the same _entry_chunk_map
        self.with_questions_merged = with_questions_merged
        # entry text sha1 -> parent chunk canonical key (chunk variant)
        self._entry_chunk_map: dict[str, str] = {}
        # indexed summary texts (with_summary): excluded from the
        # merged-variant rewrite
        self._summary_texts: set[str] = set()
        # canonical keys of the indexed summary entries (with_summary):
        # empty when unknown (--skip-ingest) or when no summary was indexed
        self._summary_keys: set[str] = set()
        self._created: list[str] = []
        self._flat_name = ""
        self._tree_name = ""
        self._parents_by_file: dict[str, list[ExportedParent]] = {}
        # configured ingest pool size (INGEST_CONCURRENCY), read for the
        # report meta; 1 when no collection was built (--skip-ingest)
        self._ingest_pool = 1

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
                contextual=self.contextual,
            ),
            default_fields=DocumentInformations(file_id=doc.file_id),
            file=doc.data_uri,
            fields={},
        )

    def _create_chunk_entries(
        self, collection_name: str, children: list[ExportedChild]
    ) -> None:
        """Per-chunk synthetic questions (inverse-HyDE, chunk variant): one
        entry per exported chunk, generated after the ingest/export because
        the chunk texts exist only server-side. The cache key is the chunk
        canonical key (stable across runs); generations run in a bounded
        thread pool (I/O-bound calls on the LLM provider), while the entry
        creation stays sequential in canonical order so the index is
        identical to the sequential flow. A generation failure drops only
        that chunk's entry (warn-and-skip); an entry creation failure is
        fatal like the other entry failures."""
        generated, failed = self._generate_chunk_questions(children)
        for child in children:
            if child.chunk_id in failed:
                continue
            questions = generated.get(child.chunk_id)
            if not questions:
                # prompt variants may return an empty list for chunks with no
                # actionable content: skip the entry instead of indexing an
                # empty question text
                continue
            entry_text = questions_entry_text(questions)
            try:
                self.hs.create_entry(
                    collection_name,
                    Entry(fields=summary_entry_fields(child.file_id, entry_text)),
                )
            except Exception as exc:
                raise EvalError(
                    f"questions entry failed for {child.chunk_id} in "
                    f"{collection_name} (chunks indexed): {exc}"
                ) from exc
            self._entry_chunk_map[
                hashlib.sha1(entry_text.encode("utf-8")).hexdigest()
            ] = child.canonical_key

    def _generate_chunk_questions(
        self, children: list[ExportedChild]
    ) -> tuple[dict[str, list[str]], dict[str, str]]:
        """Concurrent questions generation for the per-chunk variants:
        returns the generated questions by chunk id plus the per-chunk
        failures (warn-and-skip semantics decided by the callers)."""
        workers = max(1, min(QUESTIONS_CONCURRENCY, len(children)))
        generated: dict[str, list[str]] = {}
        failed: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    generate_questions,
                    child.text,
                    child.chunk_id,
                    child.canonical_key,
                ): child.chunk_id
                for child in children
            }
            for future in as_completed(futures):
                chunk_id = futures[future]
                try:
                    generated[chunk_id] = future.result()
                except Exception as exc:
                    failed[chunk_id] = str(exc)
        for chunk_id, message in failed.items():
            logger.warning("chunk questions failed for %s: %s", chunk_id, message)
        return generated, failed

    def _merge_questions_into_chunks(
        self, collection_name: str, children: list[ExportedChild]
    ) -> None:
        """Merged variant of the per-chunk questions: the questions are
        appended to the chunk text itself, so the collection keeps ONE
        object per chunk (no duplicate result slots; the embedding and
        the lexical field both cover the question phrasings, doc2query
        style). The original chunk entry is replaced by a rewrite
        (delete + create) that clones the exported fields and embeds the
        augmented text; the canonical keys from the pre-rewrite export
        stay valid because _query_eval remaps a hit on the rewritten
        text to the original canonical key via _entry_chunk_map. A
        generation failure leaves that chunk untouched (warn-and-skip);
        a rewrite failure is fatal like the other entry failures. The
        rewrites run in a bounded thread pool (the tasks touch distinct
        documents, so the resulting index is identical to the sequential
        flow), with the map updates kept in the main thread."""
        fields_by_id = {
            doc["id"]: doc
            for doc in typesense_export(
                self.typesense_url,
                self.api_key,
                collection_name,
                include_fields=None,
            )
        }
        # summary entries (with_summary) appear as children in the export:
        # they are not chunks, so they are excluded before the questions
        # generation and never rewritten
        chunk_children = [
            child for child in children if child.text not in self._summary_texts
        ]
        if len(chunk_children) < len(children):
            logger.info(
                "merged questions: %d summary entries left untouched",
                len(children) - len(chunk_children),
            )
        generated, failed = self._generate_chunk_questions(chunk_children)
        pending: list[tuple[ExportedChild, dict]] = []
        for child in chunk_children:
            if child.chunk_id in failed:
                continue
            questions = generated.get(child.chunk_id)
            if not questions:
                # no actionable questions: the chunk stays exactly as indexed
                continue
            original = fields_by_id.get(child.chunk_id)
            if original is None:
                raise EvalError(
                    f"chunk {child.chunk_id} missing from the {collection_name} "
                    "export: cannot rewrite it with its questions"
                )
            merged_text = f"{child.text}\n{questions_entry_text(questions)}"
            fields = {
                key: value for key, value in original.items() if key != "embedding"
            }
            fields["text"] = merged_text
            pending.append((child, fields))

        def _rewrite_chunk(child: ExportedChild, fields: dict) -> None:
            self.hs.delete_entries(collection_name, entry_id=child.chunk_id)
            self.hs.create_entry(collection_name, Entry(fields=fields))

        workers = max(1, min(QUESTIONS_MERGE_CONCURRENCY, len(pending)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_rewrite_chunk, child, fields): (child, fields)
                for child, fields in pending
            }
            try:
                for future in as_completed(futures):
                    child, fields = futures[future]
                    try:
                        future.result()
                    except Exception as exc:
                        raise EvalError(
                            f"questions merge failed for {child.chunk_id} in "
                            f"{collection_name}: {exc}"
                        ) from exc
                    self._entry_chunk_map[
                        hashlib.sha1(fields["text"].encode("utf-8")).hexdigest()
                    ] = child.canonical_key
            except BaseException:
                # fail-fast like the search pool: cancel the rewrites not
                # started yet (the in-flight ones are independent per-chunk
                # replace operations), then re-raise
                for future in futures:
                    future.cancel()
                raise

    def _create_entry_fatal(
        self, kind: str, name: str, entry: Entry, file_id: str
    ) -> None:
        """Entry failures are fatal like the tree-ingest failure: the
        chunks are already indexed and an entry in one collection only
        would break the pairing."""
        try:
            self.hs.create_entry(name, entry)
        except Exception as exc:
            raise EvalError(
                f"{kind} entry failed for {file_id} in {name} (chunks indexed): {exc}"
            ) from exc

    def _pregenerate_llm_outputs(
        self, docs: list[CorpusDoc]
    ) -> tuple[dict[str, str], dict[str, list[str]], dict[str, str]]:
        """Pre-generation pass for with_summary/with_questions: every document
        is decoded once and its summary/questions are generated concurrently
        in a bounded thread pool (I/O-bound calls on the LLM provider, which
        releases the GIL during the network wait). The ingest loop then reads
        the pre-generated outputs with cache-first lookups, so the indexed
        content is identical to the sequential flow. Returns (summaries keyed
        by file_id, questions keyed by file_id, failure messages keyed by
        file_id): failed documents are skipped at ingest with the same
        warn-and-skip semantics as the sequential flow."""
        summaries: dict[str, str] = {}
        questions_by_doc: dict[str, list[str]] = {}
        failures: dict[str, str] = {}

        def _generate_for_doc(
            doc: CorpusDoc,
        ) -> tuple[str, str | None, list[str] | None]:
            doc_text = document_text(doc)
            summary = None
            questions = None
            if self.with_summary:
                try:
                    summary = generate_summary([doc_text], doc.file_id, doc.data_uri)
                except SummaryGenerationError as exc:
                    raise SummaryGenerationError(
                        f"summary failed for {doc.file_id}: {exc}"
                    ) from exc
            if self.with_questions:
                try:
                    questions = generate_questions(doc_text, doc.file_id, doc.data_uri)
                except QuestionsGenerationError as exc:
                    raise QuestionsGenerationError(
                        f"questions failed for {doc.file_id}: {exc}"
                    ) from exc
            return doc.file_id, summary, questions

        workers = max(1, min(SUMMARY_CONCURRENCY, len(docs)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_generate_for_doc, doc): doc for doc in docs}
            for future in as_completed(futures):
                doc = futures[future]
                try:
                    file_id, summary, questions = future.result()
                except Exception as exc:
                    failures[doc.file_id] = str(exc)
                    continue
                if summary is not None:
                    summaries[file_id] = summary
                if questions is not None:
                    questions_by_doc[file_id] = questions
        for file_id, message in failures.items():
            logger.warning("%s", message)
        return summaries, questions_by_doc, failures

    def _create_collections(
        self, stamp: str
    ) -> tuple[IngestStats, IngestStats, list[CorpusDoc]]:
        """Create the collections and ingest the corpus documents.

        Each document is one atomic ingest task (flat ingest, flat
        entries, tree ingest, tree entries) run in a bounded thread pool
        (INGEST_CONCURRENCY; 1 keeps the sequential behavior). Tasks
        never raise and never log: the main thread reconstructs the
        stats and logs the skip warnings in the original document order,
        then propagates the first fatal error in document order. On the
        first fatal outcome the not-yet-started tasks are cancelled and
        the in-flight ones drain, so with a pool > 1 a mid-run abort
        leaves more documents indexed than the sequential flow (the run
        aborts either way). Per-file timings are measured inside the
        workers and may inflate from server-side contention when the
        pool is > 1.
        """
        docs, failed = self._load_docs()
        logger.info(
            "corpus ready: %d docs (%s), download failures: %s",
            len(docs),
            ", ".join(d.file_id for d in docs),
            failed or "none",
        )

        build_flat = self.indexing in (INDEXING_BOTH, INDEXING_FLAT)
        build_tree = self.indexing in (INDEXING_BOTH, INDEXING_TREE)
        self._flat_name = f"eval_flat_{stamp}" if build_flat else ""
        self._tree_name = f"eval_tree_{stamp}" if build_tree else ""
        self._created = [name for name in (self._flat_name, self._tree_name) if name]
        # surrogate entries mirror AVA production: prev_chunk/next_chunk
        # are required by the summary entry fields (shared with the
        # questions entry)
        for name in self._created:
            self.hs.create_collection(
                name,
                model_name=self.embedding_model,
                prev_next_chunks=self.with_summary
                or self.with_questions
                or self.with_questions_chunk
                or self.with_questions_merged,
            )

        # pre-generation pass (outside the per-document timing windows, so
        # IngestStats keeps measuring ingest only): summaries and doc-level
        # questions are generated concurrently and read from the per-document
        # cache by the ingest loop; failed documents are skipped below with
        # the same warn-and-skip semantics as the sequential flow
        summaries: dict[str, str] = {}
        questions_by_doc: dict[str, list[str]] = {}
        generation_failures: dict[str, str] = {}
        if self.with_summary or self.with_questions:
            summaries, questions_by_doc, generation_failures = (
                self._pregenerate_llm_outputs(docs)
            )

        flat_times: dict[str, float] = {}
        tree_times: dict[str, float] = {}
        ingested: list[CorpusDoc] = []
        # read at run time so tests can monkeypatch it like
        # SUMMARY_CONCURRENCY; the ingest unit is one atomic task per
        # document (flat ingest → flat entries → tree ingest → tree
        # entries), so the flat/tree pairing logic stays local and
        # identical to the sequential flow
        ingest_pool = max(1, INGEST_CONCURRENCY)
        self._ingest_pool = ingest_pool

        # pre-submission (main thread, original order): the generation
        # failures are logged here as before, while the remaining
        # documents get their entries built and one ingest task submitted
        tasks: list[tuple[CorpusDoc, list[tuple[str, Entry]]]] = []
        for doc in docs:
            entries: list[tuple[str, Entry]] = []
            if doc.file_id in generation_failures:
                # the failure (decode, summary or questions) was already
                # logged by the pre-generation pass: the document is skipped
                # symmetrically between the arms, leaving zero orphan chunks
                # in the built collections
                logger.warning(
                    "skipping %s: %s", doc.file_id, generation_failures[doc.file_id]
                )
                continue
            if self.with_summary:
                # recorded so the merged-variant rewrite can leave the
                # summary entries untouched (they are indistinguishable
                # from chunks in the export: the service links them into
                # the prev/next chain); the canonical keys feed the
                # answer-ready / doc-routed metric decomposition
                self._summary_texts.add(summaries[doc.file_id])
                self._summary_keys.add(
                    canonical_key(doc.file_id, summaries[doc.file_id])
                )
                entries.append(
                    (
                        "summary",
                        Entry(
                            fields=summary_entry_fields(
                                doc.file_id, summaries[doc.file_id]
                            )
                        ),
                    )
                )
            if questions_by_doc.get(doc.file_id):
                entries.append(
                    (
                        "questions",
                        Entry(
                            fields=summary_entry_fields(
                                doc.file_id,
                                questions_entry_text(questions_by_doc[doc.file_id]),
                            )
                        ),
                    )
                )
            tasks.append((doc, entries))

        def _entry_outcome(
            kind: str, name: str, entry: Entry, doc: CorpusDoc
        ) -> _IngestOutcome | None:
            """Run one entry upload and wrap a failure in a fatal outcome
            (the exact sequential message is built by
            _create_entry_fatal)."""
            try:
                self._create_entry_fatal(kind, name, entry, doc.file_id)
            except EvalError as exc:
                return _IngestOutcome(doc=doc, fatal=exc)
            return None

        def _ingest_doc(
            doc: CorpusDoc,
            entries: list[tuple[str, Entry]],
            build_flat: bool,
            build_tree: bool,
        ) -> _IngestOutcome:
            """One atomic per-document ingest; never raises and never
            logs: fatal errors (entry failures, tree failure after a
            flat success) travel in the outcome with the exact
            sequential message."""
            ingested_flat = False
            flat_seconds: float | None = None
            tree_seconds: float | None = None
            if build_flat:
                try:
                    start = time.perf_counter()
                    self.hs.create_document(
                        self._flat_name, self._make_document(doc, build_tree=False)
                    )
                    flat_seconds = time.perf_counter() - start
                    ingested_flat = True
                except Exception as exc:
                    return _IngestOutcome(
                        doc=doc,
                        skip_warning=f"flat ingest failed for {doc.file_id}: {exc}",
                    )
                # entry failures are fatal like the tree-ingest failure: the
                # chunks are already indexed and an entry in one collection
                # only would break the pairing
                for kind, entry in entries:
                    failure = _entry_outcome(kind, self._flat_name, entry, doc)
                    if failure is not None:
                        return failure
            # a tree-only failure breaks the flat pairing when both are
            # built: fatal, since the flat copy cannot be un-ingested
            if build_tree:
                try:
                    start = time.perf_counter()
                    self.hs.create_document(
                        self._tree_name, self._make_document(doc, build_tree=True)
                    )
                    tree_seconds = time.perf_counter() - start
                except Exception as exc:
                    if ingested_flat:
                        return _IngestOutcome(
                            doc=doc,
                            fatal=EvalError(
                                f"tree ingest failed for {doc.file_id} "
                                f"(flat succeeded): {exc}"
                            ),
                        )
                    return _IngestOutcome(
                        doc=doc,
                        skip_warning=f"tree ingest failed for {doc.file_id}: {exc}",
                    )
                for kind, entry in entries:
                    failure = _entry_outcome(kind, self._tree_name, entry, doc)
                    if failure is not None:
                        return failure
            return _IngestOutcome(
                doc=doc, flat_seconds=flat_seconds, tree_seconds=tree_seconds
            )

        outcomes: list[_IngestOutcome] = []
        fatal_seen = False
        workers = max(1, min(ingest_pool, len(tasks)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_ingest_doc, doc, entries, build_flat, build_tree)
                for doc, entries in tasks
            ]
            for future in as_completed(futures):
                if future.cancelled():
                    # not started before the fatal cancellation: the run
                    # aborts anyway, nothing to collect
                    continue
                outcome = future.result()
                outcomes.append(outcome)
                if outcome.fatal is not None and not fatal_seen:
                    fatal_seen = True
                    for pending in futures:
                        # cancel_futures=True needs Python 3.9: cancel
                        # individually (in-flight ones are unaffected)
                        pending.cancel()

        # deterministic reconstruction in the original document order:
        # same warnings, same dict/list orders, same totals as the
        # sequential flow, then the first fatal in document order
        # propagates (like the sequential loop aborting mid-way)
        outcome_by_file = {outcome.doc.file_id: outcome for outcome in outcomes}
        for doc, _entries in tasks:
            outcome = outcome_by_file.get(doc.file_id)
            if outcome is None:
                continue
            # the sequential flow records a successful ingest time as
            # soon as it happens, even when the document is skipped or
            # aborts the run afterwards
            if outcome.flat_seconds is not None:
                flat_times[doc.file_id] = outcome.flat_seconds
            if outcome.tree_seconds is not None:
                tree_times[doc.file_id] = outcome.tree_seconds
            if outcome.skip_warning is not None:
                logger.warning("%s", outcome.skip_warning)
                continue
            if outcome.fatal is not None:
                raise outcome.fatal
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
            num_documents=self.hs.get_collection(self._flat_name)["num_documents"]
            if build_flat
            else 0,
            total_seconds=sum(flat_times.values()),
        )
        tree_stats = IngestStats(
            collection_name=self._tree_name,
            per_file_seconds=tree_times,
            num_documents=self.hs.get_collection(self._tree_name)["num_documents"]
            if build_tree
            else 0,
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
        summary_flags: list[bool] | None = None
        if mode == MODE_TREE_SECTION:
            for hit in hits:
                ranked.append(hit["document"]["id"])
                parents.append(None)
        else:
            if self._summary_keys:
                # known summary entries (non-skip run): the flags enable
                # the answer-ready / doc-routed decomposition in metrics
                summary_flags = []
            for hit in hits:
                doc = hit["document"]
                text = doc.get("text", "")
                # chunk variant: a hit on a questions entry is scored as a
                # hit on the chunk the questions were generated from
                chunk_key = self._entry_chunk_map.get(
                    hashlib.sha1(text.encode("utf-8")).hexdigest()
                )
                key = (
                    chunk_key
                    if chunk_key is not None
                    else canonical_key(doc["file_id"], text)
                )
                ranked.append(key)
                parents.append(doc.get("parent_chunk_id"))
                if summary_flags is not None:
                    summary_flags.append(key in self._summary_keys)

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
            summary_flags=summary_flags or [],
            target_section=query.target_section_id,
            gold_parents=set(query.gold_parent_ids),
        )

    # -- main ------------------------------------------------------------

    def _reuse_stats(self, collection_name: str) -> IngestStats:
        """Stats for a --skip-ingest collection; an empty name means the
        collection was not built (--indexing flat/tree)."""
        if not collection_name:
            return IngestStats(collection_name="")
        return IngestStats(
            collection_name=collection_name,
            num_documents=self.hs.get_collection(collection_name)["num_documents"],
        )

    def _available_modes(self) -> list[str]:
        """Requested modes whose backing collection was built: flat/flat-sem
        need the flat collection, tree-chunk/tree-section the tree one."""
        available: list[str] = []
        for mode in self.modes:
            needs_flat = mode in (MODE_FLAT, MODE_FLAT_SEM)
            needs_tree = mode in (MODE_TREE_CHUNK, MODE_TREE_SECTION)
            if (needs_flat and not self._flat_name) or (
                needs_tree and not self._tree_name
            ):
                logger.warning(
                    "mode %s skipped: its collection was not built (--indexing %s)",
                    mode,
                    self.indexing,
                )
                continue
            available.append(mode)
        return available

    def run(self, stamp: str, queries: list[ProxyQuery] | None = None) -> RunResult:
        start = time.perf_counter()

        if self.skip_ingest and self.existing_collections:
            self._flat_name, self._tree_name = self.existing_collections
            docs, _ = self._load_docs()
            flat_stats = self._reuse_stats(self._flat_name)
            tree_stats = self._reuse_stats(self._tree_name)
        else:
            flat_stats, tree_stats, docs = self._create_collections(stamp)

        modes = self._available_modes()

        flat_children: list[ExportedChild] = []
        tree_children: list[ExportedChild] = []
        tree_parents: list[ExportedParent] = []
        if flat_stats.collection_name:
            flat_children, _ = _split_export(
                typesense_export(
                    self.typesense_url, self.api_key, flat_stats.collection_name
                )
            )
            if self.skip_ingest and self.with_summary and not self._summary_keys:
                # the summary keys are only recorded at ingest time:
                # reconstruct them from the kept collection so the
                # answer-ready / doc-routed split works on re-runs
                self._summary_keys.update(
                    _summary_entry_keys(
                        typesense_export(
                            self.typesense_url,
                            self.api_key,
                            flat_stats.collection_name,
                            include_fields=None,
                        )
                    )
                )
                logger.info(
                    "summary keys reconstructed: %d", len(self._summary_keys)
                )
        if tree_stats.collection_name:
            tree_children, tree_parents = _split_export(
                typesense_export(
                    self.typesense_url, self.api_key, tree_stats.collection_name
                )
            )
            _attach_children(tree_parents, tree_children)
            self._parents_by_file = _group_by_file(tree_parents, "_p")

        if self.with_questions_chunk:
            # per-chunk questions need the exported chunk texts: generate
            # and index one entry per chunk, then hits on entries are
            # scored as hits on their parent chunk (see _query_eval)
            if flat_children:
                self._create_chunk_entries(self._flat_name, flat_children)
            if tree_children:
                self._create_chunk_entries(self._tree_name, tree_children)
            logger.info(
                "chunk questions ready: %d entries indexed", len(self._entry_chunk_map)
            )

        if self.with_questions_merged:
            # merged variant: the questions are appended to the chunk text
            # itself (one object per chunk), so a hit on a rewritten chunk
            # is scored on its original canonical key (see _query_eval);
            # the rewrite must happen after the export, whose canonical
            # keys feed the gold mapping
            if flat_children:
                self._merge_questions_into_chunks(self._flat_name, flat_children)
            if tree_children:
                self._merge_questions_into_chunks(self._tree_name, tree_children)
            logger.info(
                "chunk questions merged: %d chunks rewritten",
                len(self._entry_chunk_map),
            )

        # gold mapping and query building use the tree export when present
        # (canonical); flat-only runs fall back to the flat export, whose
        # chunks carry the same canonical keys
        children_by_file: dict[str, list[ExportedChild]] = _group_by_file(
            tree_children if tree_stats.collection_name else flat_children, "_c"
        )

        child_key_mismatches = 0
        if flat_stats.collection_name and tree_stats.collection_name:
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
            # --queries on the full-corpus datasets subsamples the built
            # query set deterministically: the gold is computed within-run
            # (before the subsample), so collections with rewritten texts
            # (contextual notes, merged questions) keep a valid gold
            if self.num_queries and len(queries) > self.num_queries:
                logger.info(
                    "query set subsampled: %d -> %d queries (--queries, seed %d)",
                    len(queries),
                    self.num_queries,
                    self.seed,
                )
                queries = subsample_queries(queries, self.num_queries, self.seed)
        logger.info("query set ready: %d queries", len(queries))

        num_results = max(self.k_list)
        # evidence-tier queries whose gold matches no indexed chunk
        # (and absent/unanswerable ones, when included) would only
        # produce all-zero metrics: they stay in queries.json but
        # are kept out of the search and the quality aggregation
        searchable: list[tuple[int, ProxyQuery]] = []
        skipped_no_gold = 0
        for index, query in enumerate(queries):
            if query.tier in EVIDENCE_TIERS and not query.relevant_child_keys:
                skipped_no_gold += 1
                continue
            searchable.append((index, query))

        # the searches are I/O-bound (the embedding wait happens service
        # side): one task per (query, mode) in a bounded thread pool, reads
        # at run time so tests can monkeypatch it like SUMMARY_CONCURRENCY.
        # The search is deterministic and the metrics are collected in the
        # original query order, so the quality is identical to the
        # sequential flow; with query_pool > 1 the per-call latencies may
        # inflate from client-side contention and queueing
        query_pool = max(1, QUERY_CONCURRENCY)
        tasks: list[tuple[int, ProxyQuery, str]] = [
            (index, query, mode)
            for index, query in searchable
            for mode in modes
            if _tier_mode_applicable(query.tier, mode)
        ]

        def _search_task(
            index: int, query: ProxyQuery, mode: str
        ) -> tuple[int, str, list[float], list[dict]]:
            times: list[float] = []
            first_hits: list[dict] = []
            for _ in range(self.repeats):
                t0 = time.perf_counter()
                hits = self._search(mode, query.query, num_results)
                times.append(time.perf_counter() - t0)
                if not first_hits:
                    first_hits = hits
            return index, mode, times, first_hits

        search_results: dict[tuple[int, str], tuple[list[float], list[dict]]] = {}
        workers = max(1, min(query_pool, len(tasks)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_search_task, index, query, mode)
                for index, query, mode in tasks
            ]
            completed = 0
            try:
                for future in as_completed(futures):
                    index, mode, times, first_hits = future.result()
                    search_results[(index, mode)] = (times, first_hits)
                    completed += 1
                    if completed % 10 == 0:
                        logger.info(
                            "searched %d/%d query-mode tasks", completed, len(tasks)
                        )
            except BaseException:
                # fail-fast like the sequential flow: cancel the futures not
                # started yet (the in-flight ones are read-only searches),
                # then re-raise the original exception
                for future in futures:
                    future.cancel()
                raise

        per_query_records: list[dict] = []
        evals: list[QueryEval] = []
        for index, query in searchable:
            record: dict = {
                "query_id": query.query_id,
                "tier": query.tier,
                "file_id": query.file_id,
                "target_section": query.target_section_id,
                "modes": {},
            }
            for mode in modes:
                if not _tier_mode_applicable(query.tier, mode):
                    continue
                times, first_hits = search_results[(index, mode)]
                qe = self._query_eval(query, mode, first_hits)
                evals.append(qe)
                record["modes"][mode] = {
                    "times": times,
                    "median": median(times),
                    "ranked": qe.ranked,
                    "parents": qe.parents,
                }
            per_query_records.append(record)

        quality = aggregate(evals, self.k_list)
        if DATASETS[self.dataset].tier in EVIDENCE_TIERS:
            gold_coverage["n_queries_skipped_no_gold"] = skipped_no_gold
        rank_distribution = _rank_distribution(evals, modes, self.k_list)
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
            if mode_a in modes and MODE_TREE_CHUNK in modes:
                jaccard[f"{mode_a}|{MODE_TREE_CHUNK}"] = aggregate_jaccard(
                    evals, mode_a, MODE_TREE_CHUNK, self.k_list
                )

        latency: dict[str, dict] = {}
        for mode in modes:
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
            query_pool=query_pool,
            ingest_pool=self._ingest_pool,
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
