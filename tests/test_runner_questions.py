from __future__ import annotations

import base64
import hashlib
import threading
import time
from pathlib import Path

import pytest

import eval.summary as summary_module
from eval.corpus import CorpusDoc
from eval.metrics import TIER_CHUNK
from eval.queryset import ProxyQuery
from eval.questions import QuestionsGenerationError
from eval.report import (
    DATASET_COST_NOTES,
    INGEST_POOL_COST_NOTE,
    WITH_QUESTIONS_CHUNK_COST_NOTE,
    WITH_QUESTIONS_COST_NOTE,
    WITH_QUESTIONS_MERGED_COST_NOTE,
    WITH_SUMMARY_COST_NOTE,
    build_report,
)
from eval.runner import EvalError, IngestStats, Runner, RunResult
from eval.summary import SummaryGenerationError, summary_entry_fields

# all tests run on synthetic fixtures: the pytest suite never touches the
# network, Typesense nor the LLM (the hs client is a recording fake)


# -- report ---------------------------------------------------------------------


def _run_result() -> RunResult:
    return RunResult(
        corpus=[],
        flat=IngestStats(collection_name="eval_flat_x"),
        tree=IngestStats(collection_name="eval_tree_x"),
        flat_children=[],
        tree_children=[],
        tree_parents=[],
        child_key_mismatches=0,
        queries=[],
        quality={},
        jaccard={},
        latency={},
        per_query=[],
        duration_seconds=0.0,
    )


def _report_kwargs() -> dict:
    return dict(
        seed=1,
        section_window=3,
        k_list=[2, 3, 5],
        embedding_model="builtin",
        rerank=False,
        service_url="http://localhost:8002",
        sdk_version="test",
        num_queries=0,
        out_dir="out",
    )


def test_build_report_with_questions_meta_and_cost_note():
    report = build_report(
        _run_result(), **_report_kwargs(), dataset="qasper", with_questions=True
    )
    assert report["meta"]["with_questions"] is True
    notes = report["cost"]["notes"]
    assert WITH_QUESTIONS_COST_NOTE in notes
    # the with-questions note comes after the dataset note, same style
    assert notes.index(DATASET_COST_NOTES["qasper"]) < notes.index(
        WITH_QUESTIONS_COST_NOTE
    )


def test_build_report_default_has_no_questions_note():
    report = build_report(_run_result(), **_report_kwargs(), dataset="demo")
    assert report["meta"]["with_questions"] is False
    assert not any("with-questions" in note for note in report["cost"]["notes"])


def test_build_report_both_notes_summary_before_questions():
    report = build_report(
        _run_result(),
        **_report_kwargs(),
        dataset="demo",
        with_summary=True,
        with_questions=True,
    )
    notes = report["cost"]["notes"]
    assert WITH_SUMMARY_COST_NOTE in notes
    assert WITH_QUESTIONS_COST_NOTE in notes
    assert notes.index(WITH_SUMMARY_COST_NOTE) < notes.index(WITH_QUESTIONS_COST_NOTE)


# -- Runner._create_collections with a fake hs -----------------------------------


class _FakeHS:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def create_collection(self, name, model_name=None, prev_next_chunks=False):
        self.calls.append(("create_collection", name, prev_next_chunks))

    def create_document(self, name, document):
        self.calls.append(("create_document", name, document))

    def create_entry(self, name, entry):
        self.calls.append(("create_entry", name, entry))

    def delete_entries(self, collection_name, entry_id=None, filter_by=None):
        self.calls.append(("delete_entries", collection_name, entry_id))

    def get_collection(self, name):
        return {"num_documents": 1}


def _doc(file_id: str) -> CorpusDoc:
    text = f"raw text of {file_id}"
    encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
    return CorpusDoc(
        file_id=file_id,
        url=f"file://{file_id}",
        mime="text/plain",
        data_uri=f"data:text/plain;base64,{encoded}",
        cache_hit=False,
        nbytes=len(text),
        sha1="sha",
    )


def _runner(
    hs,
    *,
    with_summary: bool = False,
    with_questions: bool = False,
    with_questions_chunk: bool = False,
    with_questions_merged: bool = False,
    indexing: str = "both",
) -> Runner:
    return Runner(
        hs,
        typesense_url="http://localhost:8108",
        api_key="test",
        out_dir=Path("/tmp/kilo/eval-out"),
        corpus_ids=["f1"],
        num_queries=1,
        seed=1,
        section_window=3,
        embedding_model=None,
        k_list=[2, 3, 5],
        repeats=1,
        rerank=False,
        modes=["flat"],
        indexing=indexing,
        keep_collections=False,
        with_summary=with_summary,
        with_questions=with_questions,
        with_questions_chunk=with_questions_chunk,
        with_questions_merged=with_questions_merged,
    )


def _patch_docs(monkeypatch, docs: list[CorpusDoc]) -> None:
    monkeypatch.setattr(Runner, "_load_docs", lambda self: (docs, []))


def test_create_collections_with_questions_indexes_entries(monkeypatch):
    doc = _doc("f1")
    _patch_docs(monkeypatch, [doc])
    question_calls: list[tuple[str, str, str]] = []

    def fake_generate_questions(text, file_id, file):
        question_calls.append((text, file_id, file))
        return ["Q1", "Q2"]

    monkeypatch.setattr("eval.runner.generate_questions", fake_generate_questions)

    hs = _FakeHS()
    runner = _runner(hs, with_questions=True)
    flat_stats, tree_stats, ingested = runner._create_collections("stamp")

    assert ingested == [doc]
    # collections created with prev_next_chunks=True, like the summary entries
    assert [call for call in hs.calls if call[0] == "create_collection"] == [
        ("create_collection", "eval_flat_stamp", True),
        ("create_collection", "eval_tree_stamp", True),
    ]
    # the document is ingested in both collections
    document_calls = [call for call in hs.calls if call[0] == "create_document"]
    assert [call[1] for call in document_calls] == [
        "eval_flat_stamp",
        "eval_tree_stamp",
    ]
    # one questions entry per document, generated from the raw decoded text
    assert question_calls == [("raw text of f1", "f1", doc.data_uri)]
    # one entry per collection, with the AVA fields minus context
    entry_calls = [call for call in hs.calls if call[0] == "create_entry"]
    assert [(call[1], call[2].fields) for call in entry_calls] == [
        ("eval_flat_stamp", summary_entry_fields("f1", "Q1\nQ2")),
        ("eval_tree_stamp", summary_entry_fields("f1", "Q1\nQ2")),
    ]


def test_create_collections_questions_off_never_generates(monkeypatch):
    doc = _doc("f1")
    _patch_docs(monkeypatch, [doc])

    def fail(*args):
        raise AssertionError("flag off must not generate questions")

    monkeypatch.setattr("eval.runner.generate_questions", fail)

    hs = _FakeHS()
    runner = _runner(hs, with_questions=False)
    flat_stats, tree_stats, ingested = runner._create_collections("stamp")

    assert ingested == [doc]
    # collections created with prev_next_chunks=False, identical to today
    assert [call for call in hs.calls if call[0] == "create_collection"] == [
        ("create_collection", "eval_flat_stamp", False),
        ("create_collection", "eval_tree_stamp", False),
    ]
    assert not [call for call in hs.calls if call[0] == "create_entry"]


def test_create_collections_questions_failure_skips_document(monkeypatch):
    docs = [_doc("bad"), _doc("good1"), _doc("good2"), _doc("good3")]
    _patch_docs(monkeypatch, docs)
    # the corpus-size guard would abort on 3 of 4 docs; lower it to focus
    # the test on the questions failure path
    monkeypatch.setattr("eval.runner.MIN_CORPUS_SIZE", 0)

    def failing_questions(text, file_id, file):
        if file_id == "bad":
            raise QuestionsGenerationError("boom")
        return ["Q1", "Q2"]

    monkeypatch.setattr("eval.runner.generate_questions", failing_questions)

    hs = _FakeHS()
    runner = _runner(hs, with_questions=True)
    _, _, ingested = runner._create_collections("stamp")

    # the doc with the failing questions is skipped symmetrically: no ingest,
    # no entry, no EvalError
    assert ingested == docs[1:]
    document_calls = [call for call in hs.calls if call[0] == "create_document"]
    assert all(call[2].default_fields.file_id != "bad" for call in document_calls)
    entry_calls = [call for call in hs.calls if call[0] == "create_entry"]
    assert len(entry_calls) == 3 * 2
    assert all(call[2].fields["file_id"] != "bad" for call in entry_calls)


def test_create_collections_questions_entry_failure_is_fatal(monkeypatch):
    doc = _doc("f1")
    _patch_docs(monkeypatch, [doc])
    monkeypatch.setattr(
        "eval.runner.generate_questions", lambda text, file_id, file: ["Q1"]
    )

    class _EntryFailHS(_FakeHS):
        def create_entry(self, name, entry):
            self.calls.append(("create_entry", name, entry))
            raise RuntimeError("typesense down")

    hs = _EntryFailHS()
    runner = _runner(hs, with_questions=True)
    with pytest.raises(EvalError, match="questions entry failed"):
        runner._create_collections("stamp")
    # the flat entry is attempted once; the tree ingest never happens
    entry_calls = [call for call in hs.calls if call[0] == "create_entry"]
    assert len(entry_calls) == 1
    assert entry_calls[0][1] == "eval_flat_stamp"
    assert not [
        call
        for call in hs.calls
        if call[0] == "create_document" and call[1] == "eval_tree_stamp"
    ]


def test_create_collections_both_flags_two_entries_one_decode(monkeypatch):
    doc = _doc("f1")
    _patch_docs(monkeypatch, [doc])
    decode_calls: list[str] = []
    real_document_text = summary_module.document_text

    def counting_document_text(d):
        decode_calls.append(d.file_id)
        return real_document_text(d)

    monkeypatch.setattr("eval.runner.document_text", counting_document_text)
    monkeypatch.setattr(
        "eval.runner.generate_summary", lambda chunk_texts, file_id, file: "SUMMARY"
    )
    monkeypatch.setattr(
        "eval.runner.generate_questions", lambda text, file_id, file: ["Q1", "Q2"]
    )

    hs = _FakeHS()
    runner = _runner(hs, with_summary=True, with_questions=True)
    _, _, ingested = runner._create_collections("stamp")

    assert ingested == [doc]
    # the document text is decoded once and shared by both generators
    assert decode_calls == ["f1"]
    entry_calls = [call for call in hs.calls if call[0] == "create_entry"]
    assert [(call[1], call[2].fields) for call in entry_calls] == [
        ("eval_flat_stamp", summary_entry_fields("f1", "SUMMARY")),
        ("eval_flat_stamp", summary_entry_fields("f1", "Q1\nQ2")),
        ("eval_tree_stamp", summary_entry_fields("f1", "SUMMARY")),
        ("eval_tree_stamp", summary_entry_fields("f1", "Q1\nQ2")),
    ]


def test_create_collections_flat_only_with_questions(monkeypatch):
    doc = _doc("f1")
    _patch_docs(monkeypatch, [doc])
    monkeypatch.setattr(
        "eval.runner.generate_questions", lambda text, file_id, file: ["Q1"]
    )

    hs = _FakeHS()
    runner = _runner(hs, with_questions=True, indexing="flat")
    flat_stats, tree_stats, ingested = runner._create_collections("stamp")

    assert ingested == [doc]
    assert [call for call in hs.calls if call[0] == "create_collection"] == [
        ("create_collection", "eval_flat_stamp", True)
    ]
    entry_calls = [call for call in hs.calls if call[0] == "create_entry"]
    assert [(call[1], call[2].fields) for call in entry_calls] == [
        ("eval_flat_stamp", summary_entry_fields("f1", "Q1"))
    ]
    assert runner._created == ["eval_flat_stamp"]


# -- ingest pool (INGEST_CONCURRENCY) ---------------------------------------------


def test_ingest_concurrency_executes_all_and_overlaps(monkeypatch):
    monkeypatch.setattr("eval.runner.INGEST_CONCURRENCY", 2)
    docs = [_doc(f"f{i}") for i in range(4)]
    _patch_docs(monkeypatch, docs)

    class _OverlapHS(_FakeHS):
        def __init__(self) -> None:
            super().__init__()
            self.barrier = threading.Barrier(2, timeout=10)
            self.lock = threading.Lock()
            self.current = 0
            self.max_concurrent = 0

        def create_document(self, name, document):
            with self.lock:
                self.current += 1
                self.max_concurrent = max(self.max_concurrent, self.current)
            try:
                # the pair releases only when two ingests are in flight:
                # a sequential pool breaks the barrier and fails the docs
                self.barrier.wait()
            finally:
                with self.lock:
                    self.current -= 1
            self.calls.append(("create_document", name, document))

    hs = _OverlapHS()
    runner = _runner(hs)
    _, _, ingested = runner._create_collections("stamp")

    # every document ingested, in the original order
    assert [doc.file_id for doc in ingested] == [doc.file_id for doc in docs]
    # real overlap: two create_document calls were in flight together
    assert hs.max_concurrent >= 2


def test_ingest_concurrency_preserves_order_and_stats(monkeypatch):
    monkeypatch.setattr("eval.runner.INGEST_CONCURRENCY", 4)
    docs = [_doc(f"f{i}") for i in range(4)]
    _patch_docs(monkeypatch, docs)

    class _SlowFlatHS(_FakeHS):
        def create_document(self, name, document):
            file_id = document.default_fields.file_id
            if name == "eval_flat_stamp":
                # completion order inverted with respect to the documents
                time.sleep(0.03 * (4 - int(file_id[1:])))
            self.calls.append(("create_document", name, document))

    hs = _SlowFlatHS()
    runner = _runner(hs)
    flat_stats, tree_stats, ingested = runner._create_collections("stamp")

    # completion order differs, reconstruction follows the document order
    assert [doc.file_id for doc in ingested] == ["f0", "f1", "f2", "f3"]
    assert list(flat_stats.per_file_seconds) == ["f0", "f1", "f2", "f3"]
    assert list(tree_stats.per_file_seconds) == ["f0", "f1", "f2", "f3"]


def test_ingest_concurrency_flat_failure_skips_doc_without_tree(monkeypatch):
    monkeypatch.setattr("eval.runner.INGEST_CONCURRENCY", 2)
    docs = [_doc("bad"), _doc("good1"), _doc("good2"), _doc("good3")]
    _patch_docs(monkeypatch, docs)
    monkeypatch.setattr("eval.runner.MIN_CORPUS_SIZE", 0)

    class _FlatFailHS(_FakeHS):
        def create_document(self, name, document):
            self.calls.append(("create_document", name, document))
            if name == "eval_flat_stamp" and document.default_fields.file_id == "bad":
                raise RuntimeError("typesense down")

    hs = _FlatFailHS()
    runner = _runner(hs)
    _, _, ingested = runner._create_collections("stamp")

    # warn-and-skip for the flat-failing document, no EvalError
    assert [doc.file_id for doc in ingested] == ["good1", "good2", "good3"]
    # the skipped document never reaches the tree collection
    assert not [
        call
        for call in hs.calls
        if call[0] == "create_document"
        and call[1] == "eval_tree_stamp"
        and call[2].default_fields.file_id == "bad"
    ]


def test_ingest_concurrency_tree_failure_after_flat_is_fatal(monkeypatch):
    monkeypatch.setattr("eval.runner.INGEST_CONCURRENCY", 2)
    docs = [_doc("good1"), _doc("bad"), _doc("good2"), _doc("good3")]
    _patch_docs(monkeypatch, docs)

    class _TreeFailHS(_FakeHS):
        def create_document(self, name, document):
            self.calls.append(("create_document", name, document))
            if name == "eval_tree_stamp" and document.default_fields.file_id == "bad":
                raise RuntimeError("typesense down")

    hs = _TreeFailHS()
    runner = _runner(hs)
    with pytest.raises(
        EvalError, match=r"tree ingest failed for bad \(flat succeeded\)"
    ):
        runner._create_collections("stamp")


def test_ingest_concurrency_fatal_cancels_queued(monkeypatch):
    monkeypatch.setattr("eval.runner.INGEST_CONCURRENCY", 1)
    docs = [_doc(f"f{i}") for i in range(10)]
    _patch_docs(monkeypatch, docs)

    class _FatalTreeHS(_FakeHS):
        def create_document(self, name, document):
            self.calls.append(("create_document", name, document))
            if name == "eval_tree_stamp" and document.default_fields.file_id == "f0":
                raise RuntimeError("typesense down")

    hs = _FatalTreeHS()
    runner = _runner(hs)
    with pytest.raises(
        EvalError, match=r"tree ingest failed for f0 \(flat succeeded\)"
    ):
        runner._create_collections("stamp")

    # with a single worker the queued documents never start: the first
    # fatal outcome cancels the queue deterministically, and beyond f0's
    # own failing tree attempt nothing else runs
    document_calls = [call for call in hs.calls if call[0] == "create_document"]
    assert [(call[1], call[2].default_fields.file_id) for call in document_calls] == [
        ("eval_flat_stamp", "f0"),
        ("eval_tree_stamp", "f0"),
    ]


def test_build_report_ingest_pool_meta_and_note():
    report = build_report(_run_result(), **_report_kwargs(), ingest_pool=2)
    assert report["meta"]["ingest_pool"] == 2
    notes = report["cost"]["notes"]
    assert INGEST_POOL_COST_NOTE.format(2) in notes

    report = build_report(_run_result(), **_report_kwargs())
    assert report["meta"]["ingest_pool"] == 1
    assert not any("INGEST_CONCURRENCY" in note for note in report["cost"]["notes"])


# -- chunk variant (--with-questions-chunk) --------------------------------------


def _child(chunk_id: str, file_id: str, text: str):
    from eval.queryset import ExportedChild

    return ExportedChild(
        chunk_id=chunk_id,
        canonical_key=f"{file_id}:{hashlib.sha1(text.encode('utf-8')).hexdigest()}",
        text=text,
        parent_id=None,
        file_id=file_id,
    )


def test_create_chunk_entries_indexes_and_maps(monkeypatch):
    child_a = _child("f1_c0", "f1", "text of chunk zero")
    child_b = _child("f1_c1", "f1", "text of chunk one")
    monkeypatch.setattr(
        "eval.runner.generate_questions",
        lambda text, file_id, file: [f"question about {text}", "generic?"],
    )

    hs = _FakeHS()
    runner = _runner(hs, with_questions_chunk=True)
    runner._create_chunk_entries("eval_flat_stamp", [child_a, child_b])

    entry_calls = [call for call in hs.calls if call[0] == "create_entry"]
    assert [call[1] for call in entry_calls] == ["eval_flat_stamp", "eval_flat_stamp"]
    # one entry per chunk, generated from the chunk text, cached by chunk key
    assert entry_calls[0][2].fields["text"] == (
        "question about text of chunk zero\ngeneric?"
    )
    # every entry text maps back to its parent chunk canonical key
    for child in (child_a, child_b):
        entry_text = (
            entry_calls[0][2].fields["text"]
            if child is child_a
            else (entry_calls[1][2].fields["text"])
        )
        digest = hashlib.sha1(entry_text.encode("utf-8")).hexdigest()
        assert runner._entry_chunk_map[digest] == child.canonical_key


def test_create_chunk_entries_generation_failure_skips_entry(monkeypatch):
    child_a = _child("f1_c0", "f1", "text zero")
    child_b = _child("f1_c1", "f1", "text one")

    def failing_questions(text, file_id, file):
        if file_id == "f1_c0":
            raise QuestionsGenerationError("boom")
        return ["Q1"]

    monkeypatch.setattr("eval.runner.generate_questions", failing_questions)

    hs = _FakeHS()
    runner = _runner(hs, with_questions_chunk=True)
    runner._create_chunk_entries("eval_flat_stamp", [child_a, child_b])

    # only the failing chunk's entry is dropped: no EvalError, no map entry
    entry_calls = [call for call in hs.calls if call[0] == "create_entry"]
    assert len(entry_calls) == 1
    assert list(runner._entry_chunk_map.values()) == [child_b.canonical_key]


def test_create_chunk_entries_entry_failure_is_fatal(monkeypatch):
    child = _child("f1_c0", "f1", "text zero")
    monkeypatch.setattr(
        "eval.runner.generate_questions", lambda text, file_id, file: ["Q1"]
    )

    class _EntryFailHS(_FakeHS):
        def create_entry(self, name, entry):
            raise RuntimeError("typesense down")

    hs = _EntryFailHS()
    runner = _runner(hs, with_questions_chunk=True)
    with pytest.raises(EvalError, match="questions entry failed"):
        runner._create_chunk_entries("eval_flat_stamp", [child])


def test_create_collections_chunk_mode_defers_generation(monkeypatch):
    doc = _doc("f1")
    _patch_docs(monkeypatch, [doc])

    def fail(*args):
        raise AssertionError("chunk questions must be generated after the export")

    monkeypatch.setattr("eval.runner.generate_questions", fail)

    hs = _FakeHS()
    runner = _runner(hs, with_questions_chunk=True)
    flat_stats, tree_stats, ingested = runner._create_collections("stamp")

    assert ingested == [doc]
    # entries need prev/next fields too
    assert [call for call in hs.calls if call[0] == "create_collection"] == [
        ("create_collection", "eval_flat_stamp", True),
        ("create_collection", "eval_tree_stamp", True),
    ]
    assert not [call for call in hs.calls if call[0] == "create_entry"]


def test_query_eval_scores_entry_hit_as_parent_chunk_hit():
    chunk_key = "f1:aaa"
    entry_text = "generated question one\ngenerated question two"
    hs = _FakeHS()
    runner = _runner(hs, with_questions_chunk=True)
    runner._entry_chunk_map[hashlib.sha1(entry_text.encode("utf-8")).hexdigest()] = (
        chunk_key
    )
    query = ProxyQuery(
        query_id="q1",
        tier=TIER_CHUNK,
        query="why?",
        file_id="f1",
        target_chunk_key=None,
        target_section_id=None,
        relevant_child_keys=[chunk_key],
        gold_parent_ids=[],
    )
    hits = [
        {"document": {"id": "entry1", "text": entry_text, "file_id": "f1"}},
        {"document": {"id": "c1", "text": "plain chunk", "file_id": "f1"}},
    ]

    qe = runner._query_eval(query, "flat", hits)

    # the entry hit is rewritten to its parent chunk canonical key, so it
    # counts as a chunk-level hit; the plain chunk keeps its own key
    assert qe.ranked[0] == chunk_key
    assert qe.ranked[1].endswith(hashlib.sha1(b"plain chunk").hexdigest())


def test_build_report_chunk_variant_meta_and_cost_note():
    report = build_report(
        _run_result(), **_report_kwargs(), dataset="demo", with_questions_chunk=True
    )
    assert report["meta"]["with_questions_chunk"] is True
    assert report["meta"]["with_questions"] is False
    assert WITH_QUESTIONS_CHUNK_COST_NOTE in report["cost"]["notes"]


# -- merged variant (--with-questions-merged) ------------------------------------


def test_merge_questions_into_chunks_rewrites_and_maps(monkeypatch):
    child_a = _child("f1_c0", "f1", "text of chunk zero")
    child_b = _child("f1_c1", "f1", "text of chunk one")
    monkeypatch.setattr(
        "eval.runner.generate_questions",
        lambda text, file_id, file: [f"question about {text}", "generic?"],
    )
    full_export = [
        {
            "id": child.chunk_id,
            "text": child.text,
            "file_id": "f1",
            "chunk_level": 0,
            "start_page": 0,
            "embedding": [0.1, 0.2],
        }
        for child in (child_a, child_b)
    ]
    monkeypatch.setattr(
        "eval.runner.typesense_export",
        lambda url, key, name, include_fields=None: full_export,
    )

    hs = _FakeHS()
    runner = _runner(hs, with_questions_merged=True)
    runner._merge_questions_into_chunks("eval_flat_stamp", [child_a, child_b])

    # the original entry is replaced, not duplicated: delete + create per
    # chunk (the pool may complete them in any order)
    assert sorted(
        (call[1], call[2]) for call in hs.calls if call[0] == "delete_entries"
    ) == [("eval_flat_stamp", "f1_c0"), ("eval_flat_stamp", "f1_c1")]
    entry_calls = [call for call in hs.calls if call[0] == "create_entry"]
    assert sorted(call[1] for call in entry_calls) == [
        "eval_flat_stamp",
        "eval_flat_stamp",
    ]
    by_id = {call[2].fields["id"]: call[2].fields for call in entry_calls}
    # the questions are appended to the chunk text and the stale embedding
    # is dropped (it must be recomputed on the merged text)
    merged_a = by_id["f1_c0"]
    assert merged_a["text"] == (
        "text of chunk zero\nquestion about text of chunk zero\ngeneric?"
    )
    assert "embedding" not in merged_a
    assert merged_a["file_id"] == "f1"
    # every rewritten text maps back to its chunk's original canonical key
    for child in (child_a, child_b):
        digest = hashlib.sha1(by_id[child.chunk_id]["text"].encode("utf-8")).hexdigest()
        assert runner._entry_chunk_map[digest] == child.canonical_key


def test_merge_questions_concurrency_overlaps(monkeypatch):
    children = [_child(f"f1_c{i}", "f1", f"text {i}") for i in range(4)]
    monkeypatch.setattr("eval.runner.QUESTIONS_MERGE_CONCURRENCY", 2)
    monkeypatch.setattr(
        "eval.runner.generate_questions", lambda text, file_id, file: ["Q1"]
    )
    monkeypatch.setattr(
        "eval.runner.typesense_export",
        lambda url, key, name, include_fields=None: [
            {"id": child.chunk_id, "text": child.text, "file_id": "f1"}
            for child in children
        ],
    )

    class _OverlapHS(_FakeHS):
        def __init__(self) -> None:
            super().__init__()
            self.barrier = threading.Barrier(2, timeout=10)
            self.lock = threading.Lock()
            self.current = 0
            self.max_concurrent = 0

        def _bump(self):
            with self.lock:
                self.current += 1
                self.max_concurrent = max(self.max_concurrent, self.current)
            try:
                self.barrier.wait()
            finally:
                with self.lock:
                    self.current -= 1

        def delete_entries(self, collection_name, entry_id=None, filter_by=None):
            self._bump()

        def create_entry(self, name, entry):
            self.calls.append(("create_entry", name, entry))

    hs = _OverlapHS()
    runner = _runner(hs, with_questions_merged=True)
    runner._merge_questions_into_chunks("eval_flat_stamp", children)

    # every chunk was rewritten and mapped
    assert len(runner._entry_chunk_map) == 4
    # real overlap: two rewrites were in flight together
    assert hs.max_concurrent >= 2


def test_merge_questions_generation_failure_leaves_chunk_untouched(monkeypatch):
    child_a = _child("f1_c0", "f1", "text zero")
    child_b = _child("f1_c1", "f1", "text one")

    def failing_questions(text, file_id, file):
        if file_id == "f1_c0":
            raise QuestionsGenerationError("boom")
        return ["Q1"]

    monkeypatch.setattr("eval.runner.generate_questions", failing_questions)
    monkeypatch.setattr(
        "eval.runner.typesense_export",
        lambda url, key, name, include_fields=None: [
            {"id": child.chunk_id, "text": child.text, "file_id": "f1"}
            for child in (child_a, child_b)
        ],
    )

    hs = _FakeHS()
    runner = _runner(hs, with_questions_merged=True)
    runner._merge_questions_into_chunks("eval_flat_stamp", [child_a, child_b])

    # only the failing chunk stays untouched: no delete, no rewrite
    assert [call[2] for call in hs.calls if call[0] == "delete_entries"] == ["f1_c1"]
    entry_calls = [call for call in hs.calls if call[0] == "create_entry"]
    assert len(entry_calls) == 1
    assert list(runner._entry_chunk_map.values()) == [child_b.canonical_key]


def test_merge_questions_leaves_summary_entries_untouched(monkeypatch):
    chunk = _child("f1_c0", "f1", "text of chunk zero")
    summary = _child("f1_s0", "f1", "SUMMARY TEXT")
    monkeypatch.setattr(
        "eval.runner.generate_questions", lambda text, file_id, file: ["Q1"]
    )
    monkeypatch.setattr(
        "eval.runner.typesense_export",
        lambda url, key, name, include_fields=None: [
            {"id": child.chunk_id, "text": child.text, "file_id": "f1"}
            for child in (chunk, summary)
        ],
    )

    hs = _FakeHS()
    runner = _runner(hs, with_summary=True, with_questions_merged=True)
    # the summary text was recorded at entry-creation time
    runner._summary_texts.add("SUMMARY TEXT")
    runner._merge_questions_into_chunks("eval_flat_stamp", [chunk, summary])

    # only the chunk is rewritten: the summary entry never gets questions
    # generated nor is it deleted/recreated
    assert [call[2] for call in hs.calls if call[0] == "delete_entries"] == ["f1_c0"]
    entry_calls = [call for call in hs.calls if call[0] == "create_entry"]
    assert len(entry_calls) == 1
    assert entry_calls[0][2].fields["id"] == "f1_c0"
    assert list(runner._entry_chunk_map.values()) == [chunk.canonical_key]


def test_merge_questions_rewrite_failure_is_fatal(monkeypatch):
    child = _child("f1_c0", "f1", "text zero")
    monkeypatch.setattr(
        "eval.runner.generate_questions", lambda text, file_id, file: ["Q1"]
    )
    monkeypatch.setattr(
        "eval.runner.typesense_export",
        lambda url, key, name, include_fields=None: [
            {"id": "f1_c0", "text": "text zero", "file_id": "f1"}
        ],
    )

    class _EntryFailHS(_FakeHS):
        def create_entry(self, name, entry):
            raise RuntimeError("typesense down")

    hs = _EntryFailHS()
    runner = _runner(hs, with_questions_merged=True)
    with pytest.raises(EvalError, match="questions merge failed"):
        runner._merge_questions_into_chunks("eval_flat_stamp", [child])


def test_create_collections_merged_mode_defers_generation(monkeypatch):
    doc = _doc("f1")
    _patch_docs(monkeypatch, [doc])

    def fail(*args):
        raise AssertionError("merged questions must be generated after the export")

    monkeypatch.setattr("eval.runner.generate_questions", fail)

    hs = _FakeHS()
    runner = _runner(hs, with_questions_merged=True)
    runner._create_collections("stamp")

    # entries need prev/next fields too
    assert [call for call in hs.calls if call[0] == "create_collection"] == [
        ("create_collection", "eval_flat_stamp", True),
        ("create_collection", "eval_tree_stamp", True),
    ]
    assert not [call for call in hs.calls if call[0] == "create_entry"]


def test_build_report_merged_variant_meta_and_cost_note():
    report = build_report(
        _run_result(), **_report_kwargs(), dataset="demo", with_questions_merged=True
    )
    assert report["meta"]["with_questions_merged"] is True
    assert report["meta"]["with_questions_chunk"] is False
    assert WITH_QUESTIONS_MERGED_COST_NOTE in report["cost"]["notes"]


def test_summary_pregeneration_failure_skips_document(monkeypatch):
    docs = [_doc("bad"), _doc("good1"), _doc("good2")]
    _patch_docs(monkeypatch, docs)
    monkeypatch.setattr("eval.runner.MIN_CORPUS_SIZE", 0)
    monkeypatch.setattr("eval.runner.SUMMARY_CONCURRENCY", 2)

    def failing_summary(chunk_texts, file_id, file):
        if file_id == "bad":
            raise SummaryGenerationError("boom")
        return "SUMMARY"

    monkeypatch.setattr("eval.runner.generate_summary", failing_summary)

    hs = _FakeHS()
    runner = _runner(hs, with_summary=True)
    _, _, ingested = runner._create_collections("stamp")

    # the doc with the failing summary is skipped symmetrically: no ingest,
    # no entry, no EvalError
    assert ingested == docs[1:]
    document_calls = [call for call in hs.calls if call[0] == "create_document"]
    assert all(call[2].default_fields.file_id != "bad" for call in document_calls)
    entry_calls = [call for call in hs.calls if call[0] == "create_entry"]
    assert len(entry_calls) == 2 * 2  # good1 + good2, flat + tree


def test_summary_pregeneration_decodes_once_per_doc(monkeypatch):
    docs = [_doc(f"f{i}") for i in range(4)]
    _patch_docs(monkeypatch, docs)
    monkeypatch.setattr("eval.runner.MIN_CORPUS_SIZE", 0)
    monkeypatch.setattr("eval.runner.SUMMARY_CONCURRENCY", 2)
    decode_calls: list[str] = []
    real_document_text = summary_module.document_text

    def counting_document_text(d):
        decode_calls.append(d.file_id)
        return real_document_text(d)

    monkeypatch.setattr("eval.runner.document_text", counting_document_text)
    monkeypatch.setattr(
        "eval.runner.generate_summary", lambda texts, file_id, file: "SUMMARY"
    )

    hs = _FakeHS()
    runner = _runner(hs, with_summary=True)
    runner._create_collections("stamp")

    # the document text is decoded exactly once per document by the
    # pre-generation pass
    assert sorted(decode_calls) == sorted(d.file_id for d in docs)


# -- answer-ready / doc-routed decomposition -------------------------------------


def test_evaluate_query_summary_pointer_decomposition():
    from eval.metrics import QueryEval, evaluate_query

    chunk_key = "f1:" + hashlib.sha1(b"answer chunk").hexdigest()
    summary_key = "f1:" + hashlib.sha1(b"summary text").hexdigest()
    qe = QueryEval(
        query_id="q1",
        tier="techqa",
        mode="flat",
        file_id="f1",
        ranked=[summary_key, "f1:nope", chunk_key, "f1:nope2"],
        relevant={summary_key, chunk_key},
        summary_flags=[True, False, False, False],
    )

    values = evaluate_query(qe, 5)

    # the summary routes to the right document (hit_doc_routed) but is not
    # an answer: the answer-ready metrics skip it and hit the chunk
    assert values["hit"] == 1.0
    assert values["hit_doc_routed"] == 1.0
    assert values["hit_answer_ready"] == 1.0
    assert values["mrr_answer_ready"] == 1.0 / 3

    # with k=2 the summary routes but no chunk surfaced yet: no answer
    values_k2 = evaluate_query(qe, 2)
    assert values_k2["hit"] == 1.0
    assert values_k2["hit_answer_ready"] == 0.0
    assert values_k2["mrr_answer_ready"] is None


def test_evaluate_query_no_summary_flags_no_decomposition():
    from eval.metrics import QueryEval, evaluate_query

    chunk_key = "f1:" + hashlib.sha1(b"answer chunk").hexdigest()
    qe = QueryEval(
        query_id="q1",
        tier="techqa",
        mode="flat",
        file_id="f1",
        ranked=[chunk_key],
        relevant={chunk_key},
        summary_flags=[],
    )

    values = evaluate_query(qe, 5)

    # unknown/no summaries: the decomposition stays out of the report
    assert values["hit_answer_ready"] is None
    assert values["hit_doc_routed"] is None


def test_query_eval_marks_summary_positions():
    summary_key = "f1:" + hashlib.sha1(b"summary text").hexdigest()
    chunk_key = "f1:" + hashlib.sha1(b"chunk text").hexdigest()
    hs = _FakeHS()
    runner = _runner(hs, with_summary=True)
    runner._summary_keys.add(summary_key)
    hits = [
        {"document": {"id": "s0", "text": "summary text", "file_id": "f1"}},
        {"document": {"id": "c1", "text": "chunk text", "file_id": "f1"}},
    ]

    qe = runner._query_eval(
        ProxyQuery(
            query_id="q1",
            tier=TIER_CHUNK,
            query="why?",
            file_id="f1",
            target_chunk_key=None,
            target_section_id=None,
            relevant_child_keys=[chunk_key],
            gold_parent_ids=[],
        ),
        "flat",
        hits,
    )

    assert qe.summary_flags == [True, False]
    assert qe.ranked == [summary_key, chunk_key]
