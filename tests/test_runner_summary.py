from __future__ import annotations

import base64
from pathlib import Path

import pytest

from eval.corpus import CorpusDoc
from eval.queryset import ExportedChild, ExportedParent
from eval.report import DATASET_COST_NOTES, WITH_SUMMARY_COST_NOTE, build_report
from eval.runner import EvalError, IngestStats, Runner, RunResult, _group_by_file
from eval.summary import SummaryGenerationError, summary_entry_fields

# all tests run on synthetic fixtures: the pytest suite never touches the
# network, Typesense nor the LLM (the hs client is a recording fake)


def _entry_child(chunk_id: str, file_id: str) -> ExportedChild:
    return ExportedChild(
        chunk_id=chunk_id,
        canonical_key=f"{chunk_id}-key",
        text=f"text of {chunk_id}",
        parent_id=None,
        file_id=file_id,
    )


# -- _group_by_file tolerance --------------------------------------------------


def test_group_by_file_tolerates_entry_ids_without_suffix():
    """Summary entries carry Typesense-assigned ids with no _c<n> suffix:
    grouping must not crash and entries sort after the chunks in export
    order."""
    children = [
        ExportedChild(
            chunk_id="1605_06083_e87d43aa_c1",
            canonical_key="k2",
            text="t2",
            parent_id=None,
            file_id="1605.06083",
        ),
        _entry_child("9a8b7c6d", "1605.06083"),
        ExportedChild(
            chunk_id="1605_06083_e87d43aa_c0",
            canonical_key="k1",
            text="t1",
            parent_id=None,
            file_id="1605.06083",
        ),
        _entry_child("1e2f3a4b", "1605.06083"),
    ]
    grouped = _group_by_file(children, "_c")
    assert list(grouped) == ["1605.06083"]
    assert [child.chunk_id for child in grouped["1605.06083"]] == [
        "1605_06083_e87d43aa_c0",
        "1605_06083_e87d43aa_c1",
        "9a8b7c6d",
        "1e2f3a4b",
    ]


def test_group_by_file_tolerates_entry_ids_for_parents_marker():
    parents = [
        ExportedParent(chunk_id="fid_p1", text="p1", child_keys=[], file_id="fid"),
        ExportedParent(chunk_id="aa11bb22", text="entry", child_keys=[], file_id="fid"),
        ExportedParent(chunk_id="fid_p0", text="p0", child_keys=[], file_id="fid"),
    ]
    grouped = _group_by_file(parents, "_p")
    assert [parent.chunk_id for parent in grouped["fid"]] == [
        "fid_p0",
        "fid_p1",
        "aa11bb22",
    ]


def test_group_by_file_id_ending_with_marker_but_no_index():
    # "_c" with no trailing number is not a chunk suffix either
    items = [
        _entry_child("some_entry_c", "fid"),
        ExportedChild(
            chunk_id="fid_c0",
            canonical_key="k",
            text="t",
            parent_id=None,
            file_id="fid",
        ),
    ]
    grouped = _group_by_file(items, "_c")
    assert [item.chunk_id for item in grouped["fid"]] == ["fid_c0", "some_entry_c"]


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


def test_build_report_with_summary_meta_and_cost_note():
    report = build_report(
        _run_result(), **_report_kwargs(), dataset="qasper", with_summary=True
    )
    assert report["meta"]["with_summary"] is True
    notes = report["cost"]["notes"]
    assert WITH_SUMMARY_COST_NOTE in notes
    # the with-summary note comes after the dataset note, same style
    assert notes.index(DATASET_COST_NOTES["qasper"]) < notes.index(
        WITH_SUMMARY_COST_NOTE
    )


def test_build_report_default_has_no_summary_note():
    report = build_report(_run_result(), **_report_kwargs(), dataset="demo")
    assert report["meta"]["with_summary"] is False
    assert not any("with-summary" in note for note in report["cost"]["notes"])


def test_build_report_indexing_meta_and_flat_only_overhead():
    report = build_report(
        _run_result(), **_report_kwargs(), dataset="demo", indexing="flat"
    )
    assert report["meta"]["indexing"] == "flat"

    flat_only = RunResult(
        corpus=[],
        flat=IngestStats(collection_name="eval_flat_x", num_documents=5),
        tree=IngestStats(collection_name="", num_documents=0),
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
    report = build_report(
        flat_only, **_report_kwargs(), dataset="demo", indexing="flat"
    )
    # the memory overhead is a flat-vs-tree comparison: undefined flat-only
    assert report["cost"]["memory_overhead_pct"] is None
    assert report["collections"]["tree"]["name"] == ""


def test_write_markdown_flat_only_cost_table(tmp_path):
    from eval.report import write_markdown

    flat_only = RunResult(
        corpus=[],
        flat=IngestStats(collection_name="eval_flat_x", num_documents=5),
        tree=IngestStats(collection_name="", num_documents=0),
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
    report = build_report(
        flat_only, **_report_kwargs(), dataset="demo", indexing="flat"
    )
    path = write_markdown(report, tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "| | flat |" in text
    assert "| documents indexed | 5 |" in text
    assert "overhead" not in text


def test_write_markdown_both_keeps_overhead_column(tmp_path):
    from eval.report import write_markdown

    report = build_report(_run_result(), **_report_kwargs(), dataset="demo")
    path = write_markdown(report, tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "| | flat | tree |" in text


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


def _runner(hs, *, with_summary: bool, indexing: str = "both") -> Runner:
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
    )


def _patch_docs(monkeypatch, docs: list[CorpusDoc]) -> None:
    monkeypatch.setattr(Runner, "_load_docs", lambda self: (docs, []))


def test_create_collections_with_summary_indexes_entries(monkeypatch):
    doc = _doc("f1")
    _patch_docs(monkeypatch, [doc])
    summary_calls: list[tuple[list[str], str, str]] = []

    def fake_generate_summary(chunk_texts, file_id, file):
        summary_calls.append((list(chunk_texts), file_id, file))
        return "SUMMARY"

    monkeypatch.setattr("eval.runner.generate_summary", fake_generate_summary)

    hs = _FakeHS()
    runner = _runner(hs, with_summary=True)
    flat_stats, tree_stats, ingested = runner._create_collections("stamp")

    assert ingested == [doc]
    # collections created with prev_next_chunks=True, like AVA production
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
    # one summary per document, generated from the raw decoded text
    assert summary_calls == [(["raw text of f1"], "f1", doc.data_uri)]
    # one entry per collection, with the AVA fields minus context
    entry_calls = [call for call in hs.calls if call[0] == "create_entry"]
    assert [(call[1], call[2].fields) for call in entry_calls] == [
        ("eval_flat_stamp", summary_entry_fields("f1", "SUMMARY")),
        ("eval_tree_stamp", summary_entry_fields("f1", "SUMMARY")),
    ]


def test_create_collections_summary_failure_skips_document(monkeypatch):
    docs = [_doc("bad"), _doc("good1"), _doc("good2"), _doc("good3")]
    _patch_docs(monkeypatch, docs)
    # the corpus-size guard would abort on 3 of 4 docs; lower it to focus
    # the test on the summary failure path
    monkeypatch.setattr("eval.runner.MIN_CORPUS_SIZE", 0)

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
    assert len(entry_calls) == 3 * 2
    assert all(call[2].fields["file_id"] != "bad" for call in entry_calls)


def test_create_collections_entry_failure_is_fatal(monkeypatch):
    doc = _doc("f1")
    _patch_docs(monkeypatch, [doc])
    monkeypatch.setattr(
        "eval.runner.generate_summary", lambda chunk_texts, file_id, file: "SUMMARY"
    )

    class _EntryFailHS(_FakeHS):
        def create_entry(self, name, entry):
            self.calls.append(("create_entry", name, entry))
            raise RuntimeError("typesense down")

    hs = _EntryFailHS()
    runner = _runner(hs, with_summary=True)
    with pytest.raises(EvalError, match="summary entry failed"):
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


def test_create_collections_flag_off_never_generates_summaries(monkeypatch):
    doc = _doc("f1")
    _patch_docs(monkeypatch, [doc])

    def fail(*args):
        raise AssertionError("flag off must not generate summaries")

    monkeypatch.setattr("eval.runner.generate_summary", fail)

    hs = _FakeHS()
    runner = _runner(hs, with_summary=False)
    flat_stats, tree_stats, ingested = runner._create_collections("stamp")

    assert ingested == [doc]
    # collections created with prev_next_chunks=False, identical to today
    assert [call for call in hs.calls if call[0] == "create_collection"] == [
        ("create_collection", "eval_flat_stamp", False),
        ("create_collection", "eval_tree_stamp", False),
    ]
    assert not [call for call in hs.calls if call[0] == "create_entry"]


# -- --indexing flat / tree -----------------------------------------------------


def test_create_collections_flat_only_indexes_single_collection(monkeypatch):
    doc = _doc("f1")
    _patch_docs(monkeypatch, [doc])

    hs = _FakeHS()
    runner = _runner(hs, with_summary=False, indexing="flat")
    flat_stats, tree_stats, ingested = runner._create_collections("stamp")

    assert ingested == [doc]
    assert [call for call in hs.calls if call[0] == "create_collection"] == [
        ("create_collection", "eval_flat_stamp", False)
    ]
    document_calls = [call for call in hs.calls if call[0] == "create_document"]
    assert [call[1] for call in document_calls] == ["eval_flat_stamp"]
    assert flat_stats.collection_name == "eval_flat_stamp"
    # the tree collection was not built: empty stats, no teardown target
    assert tree_stats.collection_name == ""
    assert tree_stats.num_documents == 0
    assert runner._tree_name == ""
    assert runner._created == ["eval_flat_stamp"]


def test_create_collections_tree_only_indexes_single_collection(monkeypatch):
    doc = _doc("f1")
    _patch_docs(monkeypatch, [doc])

    hs = _FakeHS()
    runner = _runner(hs, with_summary=False, indexing="tree")
    flat_stats, tree_stats, ingested = runner._create_collections("stamp")

    assert ingested == [doc]
    assert [call for call in hs.calls if call[0] == "create_collection"] == [
        ("create_collection", "eval_tree_stamp", False)
    ]
    document_calls = [call for call in hs.calls if call[0] == "create_document"]
    assert [call[1] for call in document_calls] == ["eval_tree_stamp"]
    assert flat_stats.collection_name == ""
    assert tree_stats.collection_name == "eval_tree_stamp"


def test_create_collections_tree_only_failure_is_not_fatal(monkeypatch):
    """Without the flat pairing a tree ingest failure degrades to the same
    warn-and-skip as a flat failure (the collection is the only copy)."""
    docs = [_doc("bad"), _doc("good1"), _doc("good2"), _doc("good3")]
    _patch_docs(monkeypatch, docs)
    monkeypatch.setattr("eval.runner.MIN_CORPUS_SIZE", 0)

    class _TreeFailHS(_FakeHS):
        def create_document(self, name, document):
            self.calls.append(("create_document", name, document))
            if document.default_fields.file_id == "bad":
                raise RuntimeError("typesense down")

    hs = _TreeFailHS()
    runner = _runner(hs, with_summary=False, indexing="tree")
    _, _, ingested = runner._create_collections("stamp")

    assert [doc.file_id for doc in ingested] == ["good1", "good2", "good3"]


def test_runner_unknown_indexing_raises():
    with pytest.raises(EvalError, match="unknown indexing"):
        _runner(_FakeHS(), with_summary=False, indexing="chunks")


def test_available_modes_skips_modes_without_collection():
    hs = _FakeHS()
    runner = _runner(hs, with_summary=False, indexing="flat")
    runner.modes = ["flat", "flat-sem", "tree-chunk", "tree-section"]
    runner._flat_name = "eval_flat_stamp"
    runner._tree_name = ""
    assert runner._available_modes() == ["flat", "flat-sem"]

    runner.indexing = "tree"
    runner._flat_name = ""
    runner._tree_name = "eval_tree_stamp"
    assert runner._available_modes() == ["tree-chunk", "tree-section"]
