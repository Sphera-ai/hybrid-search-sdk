from __future__ import annotations

import json

import pytest

import eval.techqa as techqa_module
from eval.cli import build_parser, main
from eval.corpus import canonical_key
from eval.metrics import TIER_TECHQA
from eval.queryset import (
    ExportedChild,
    queries_from_json,
    queries_to_json,
)
from eval.report import _GOLD_COVERAGE_TITLES, _QUALITY_ROWS, build_report
from eval.runner import IngestStats, RunResult
from eval.techqa import (
    TechDoc,
    TechQa,
    _sample_techqa_doc_ids,
    build_techqa_queries,
    gold_chunks_for_qa,
    gold_parents_for_qa,
    load_techqa_docs,
    parse_techqa,
    techqa_to_corpus_doc,
)

# all tests run on synthetic fixtures: the pytest suite never downloads
# the dataset nor touches the network


def make_children(
    *texts: str, file_id: str = "f", parent_ids=None
) -> list[ExportedChild]:
    parent_ids = parent_ids or [None] * len(texts)
    return [
        ExportedChild(
            chunk_id=f"{file_id}_c{index}",
            canonical_key=canonical_key(file_id, text),
            text=text,
            parent_id=parent_ids[index],
        )
        for index, text in enumerate(texts)
    ]


def raw_qa(
    question_id,
    *,
    title="How do I fix the upgrade?",
    text="\nHow do I fix the upgrade error after applying the patch?",
    document="swg0001",
    answerable="Y",
    answer="gold evidence",
    start="10",
    end="23",
    doc_ids=None,
    **overrides,
):
    entry = {
        "QUESTION_ID": question_id,
        "QUESTION_TITLE": title,
        "QUESTION_TEXT": text,
        "DOC_IDS": doc_ids if doc_ids is not None else [document or "swg0001"],
        "ANSWERABLE": answerable,
        "DOCUMENT": document,
        "ANSWER": answer,
        "START_OFFSET": start,
        "END_OFFSET": end,
    }
    entry.update(overrides)
    return entry


def raw_technote(doc_id, *, doc_id_field=None, title=None, text=None):
    return {
        "id": doc_id_field or doc_id,
        "content": f"<div>{doc_id}</div>",
        "title": title or f"Technote {doc_id}",
        "text": text or f"gold evidence filler content of {doc_id}",
        "metadata": {"sourceDocumentId": doc_id, "date": "2018-01-25"},
    }


# -- canonical parsing -----------------------------------------------------


def test_parse_techqa_merges_and_sorts_by_doc_id():
    technotes = {
        "swg0002": raw_technote("swg0002"),
        "swg0001": raw_technote("swg0001"),
    }
    qa_entries = [
        raw_qa("DEV_Q001", document="swg0002", doc_ids=["swg0002"]),
        raw_qa("TRAIN_Q000", document="swg0001", doc_ids=["swg0001"]),
    ]
    docs = parse_techqa(technotes, qa_entries)
    assert [doc.doc_id for doc in docs] == ["swg0001", "swg0002"]
    first = docs[0]
    assert first.title == "Technote swg0001"
    assert first.text == "gold evidence filler content of swg0001"
    assert len(first.qas) == 1
    qa = first.qas[0]
    assert qa.question_id == "TRAIN_Q000"
    assert qa.spans == ["gold evidence"]
    assert qa.answerable
    # question text: title + body joined (body differs from title)
    assert qa.question == (
        "How do I fix the upgrade? How do I fix the upgrade error after "
        "applying the patch?"
    )


def test_parse_techqa_answers_attach_to_gold_document():
    technotes = {
        "swg0001": raw_technote("swg0001"),
        "swg0002": raw_technote("swg0002"),
    }
    qa_entries = [
        raw_qa("TRAIN_Q000", document="swg0001", doc_ids=["swg0001"]),
        raw_qa("TRAIN_Q001", document="swg0001", doc_ids=["swg0001"]),
        raw_qa("DEV_Q000", document="swg0002", doc_ids=["swg0002"]),
    ]
    docs = parse_techqa(technotes, qa_entries)
    by_id = {doc.doc_id: doc for doc in docs}
    assert [qa.question_id for qa in by_id["swg0001"].qas] == [
        "TRAIN_Q000",
        "TRAIN_Q001",
    ]
    assert [qa.question_id for qa in by_id["swg0002"].qas] == ["DEV_Q000"]


def test_parse_techqa_non_answerable_and_unknown_docs_skipped():
    technotes = {"swg0001": raw_technote("swg0001")}
    qa_entries = [
        # non-answerable: DOCUMENT is "-" and carries no span
        raw_qa(
            "TRAIN_Q000",
            document="-",
            answerable="N",
            answer="-",
            start="-",
            end="-",
            doc_ids=["swg0009", "swg0010"],
        ),
        # answerable but gold document outside the technotes map
        raw_qa("TRAIN_Q001", document="swg9999", doc_ids=["swg9999"]),
        # non-dict entries are skipped
        "not-a-dict",
    ]
    docs = parse_techqa(technotes, qa_entries)
    assert docs == []


def test_parse_techqa_span_variants():
    # _parse_qa tolerance: lowercase ANSWERABLE, '-' placeholder,
    # non-string and missing ANSWER
    assert techqa_module._parse_qa(raw_qa("TRAIN_Q000", answerable="y")).spans == [
        "gold evidence"
    ]
    for overrides in ({"answer": "-"}, {"answer": 7}, {"answer": None}):
        qa = techqa_module._parse_qa(raw_qa("TRAIN_Q001", **overrides))
        assert qa.spans == [] and not qa.answerable
    qa = techqa_module._parse_qa(
        {"QUESTION_ID": "TRAIN_Q002", "ANSWERABLE": "Y", "DOCUMENT": "swg0001"}
    )
    assert qa.spans == [] and not qa.answerable
    # non-answerable entries never attach to a document
    parsed = parse_techqa(
        {"swg0001": raw_technote("swg0001")},
        [raw_qa("TRAIN_Q000", answerable="y"), raw_qa("TRAIN_Q001", answer="-")],
    )
    assert [qa.question_id for qa in parsed[0].qas] == ["TRAIN_Q000"]


def test_parse_techqa_question_text_dedup_and_empty_body():
    parsed = parse_techqa(
        {"swg0001": raw_technote("swg0001")},
        [
            # body identical to the title: dropped
            raw_qa("TRAIN_Q000", text="How do I fix the upgrade?"),
            # empty body: title only
            raw_qa("TRAIN_Q001", text=""),
            # whitespace-only body: title only
            raw_qa("TRAIN_Q002", text="   "),
        ],
    )
    assert [qa.question for qa in parsed[0].qas] == [
        "How do I fix the upgrade?",
        "How do I fix the upgrade?",
        "How do I fix the upgrade?",
    ]


def test_parse_techqa_doc_id_slug_and_collisions():
    technotes = {
        "swg/0001": raw_technote("swg/0001", doc_id_field="swg/0001"),
        "swg 0001": raw_technote("swg 0001", doc_id_field="swg 0001"),
        "swg0003": raw_technote("swg0003", doc_id_field=""),
    }
    docs = parse_techqa(
        technotes,
        [
            raw_qa("TRAIN_Q000", document="swg/0001"),
            raw_qa("TRAIN_Q001", document="swg 0001"),
            raw_qa("TRAIN_Q002", document="swg0003"),
        ],
    )
    # characters outside [A-Za-z0-9_-] collapsed; collisions get a counter
    # suffix; an empty id field falls back to the technotes map key
    assert [doc.doc_id for doc in docs] == ["swg_0001", "swg_0001-2", "swg0003"]


def test_parse_techqa_ignores_non_dict_technotes():
    docs = parse_techqa(
        {"swg0001": "not-a-dict"},
        [raw_qa("TRAIN_Q000", document="swg0001")],
    )
    assert docs == []


# -- sampling / docs -------------------------------------------------------


def test_sample_techqa_doc_ids_deterministic_and_capped():
    ids = [f"swg{index:04d}" for index in range(10)]
    assert _sample_techqa_doc_ids(ids, 5, seed=42) == _sample_techqa_doc_ids(
        ids, 5, seed=42
    )
    chosen = _sample_techqa_doc_ids(ids, 5, seed=42)
    assert len(chosen) == 5
    assert set(chosen) <= set(ids)
    assert chosen == sorted(chosen)
    assert _sample_techqa_doc_ids(ids, 10, seed=42) == ids
    # request above the dataset size is capped at the available documents
    assert len(_sample_techqa_doc_ids(ids, 99, seed=42)) == 10


def test_techqa_to_corpus_doc_full_text_deterministic():
    doc = TechDoc(
        doc_id="swg0001",
        title="Technote swg0001",
        text="First paragraph.\n\nSecond section.",
        qas=[],
    )
    corpus_doc = techqa_to_corpus_doc(doc)
    again = techqa_to_corpus_doc(doc)
    assert corpus_doc.sha1 == again.sha1
    assert corpus_doc.data_uri == again.data_uri
    assert corpus_doc.file_id == "swg0001"
    assert corpus_doc.mime == "text/plain"
    assert corpus_doc.url == "https://huggingface.co/datasets/PrimeQA/TechQA"
    expected = "Technote swg0001\n\nFirst paragraph.\n\nSecond section."
    assert corpus_doc.nbytes == len(expected.encode("utf-8"))
    assert corpus_doc.data_uri.startswith("data:text/plain;base64,")


def test_load_techqa_docs_is_deterministic_per_seed(tmp_path, monkeypatch):
    technotes = {
        f"swg{index:04d}": raw_technote(f"swg{index:04d}") for index in range(6)
    }
    qa_entries = [
        raw_qa(
            f"TRAIN_Q{index:03d}",
            document=f"swg{index:04d}",
            doc_ids=[f"swg{index:04d}"],
        )
        for index in range(6)
    ]
    technotes_path = tmp_path / "training_dev_technotes.json"
    technotes_path.write_text(json.dumps(technotes), encoding="utf-8")
    train_path = tmp_path / "training_Q_A.json"
    train_path.write_text(json.dumps(qa_entries[:4]), encoding="utf-8")
    dev_path = tmp_path / "dev_Q_A.json"
    dev_path.write_text(json.dumps(qa_entries[4:]), encoding="utf-8")
    monkeypatch.setattr(
        techqa_module,
        "download_techqa_rc",
        lambda: ([technotes_path, train_path, dev_path], True),
    )

    docs_first, failed = load_techqa_docs(4, seed=42)
    docs_second, _ = load_techqa_docs(4, seed=42)
    other_seed, _ = load_techqa_docs(4, seed=7)
    whole, _ = load_techqa_docs(99, seed=42)
    assert failed == []
    assert [doc.file_id for doc in docs_first] == [doc.file_id for doc in docs_second]
    assert [doc.file_id for doc in docs_first] != [doc.file_id for doc in other_seed]
    assert all(doc.cache_hit for doc in docs_first)
    assert len(docs_first) == 4
    # request above the gold-document count is capped at the whole corpus
    assert len(whole) == 6


# -- pure gold mapping -----------------------------------------------------


def _qa(spans, *, question_id="TRAIN_Q000", answerable=True):
    return TechQa(
        question_id=question_id,
        question="How do I fix the upgrade?",
        spans=spans,
        answerable=answerable,
    )


def test_gold_chunks_containment_after_normalization():
    children = make_children("The Quick   Brown Fox.", "something else entirely")
    gold = gold_chunks_for_qa(_qa(["the quick brown fox."]), children)
    assert [child.chunk_id for child in gold] == ["f_c0"]


def test_gold_chunks_overlap_threshold_crossing():
    children = make_children(
        "the quick brown fox jumps over",
        "lazy dog near the riverbank today",
        "unrelated words entirely here",
    )
    span = "the quick brown fox jumps over the lazy dog near the riverbank"
    gold = gold_chunks_for_qa(_qa([span]), children)
    assert [child.chunk_id for child in gold] == ["f_c0", "f_c1"]


def test_gold_chunks_union_over_multiple_spans():
    children = make_children("gold evidence text lives here", "more gold here")
    gold = gold_chunks_for_qa(_qa(["gold evidence", "more gold"]), children)
    assert [child.chunk_id for child in gold] == ["f_c0", "f_c1"]


def test_gold_chunks_empty_spans():
    children = make_children("any text at all")
    assert gold_chunks_for_qa(_qa([]), children) == []
    assert gold_chunks_for_qa(_qa(["", "   "]), children) == []


def test_gold_parents_keeps_parents_with_at_least_one_gold_child():
    children = make_children(
        "gold evidence text lives here",
        "filler filler filler filler filler",
        "more gold evidence here",
        parent_ids=["f_p0", "f_p0", "f_p1"],
    )
    assert gold_parents_for_qa(_qa(["gold evidence"]), children) == ["f_p0", "f_p1"]
    assert gold_parents_for_qa(_qa(["nothing matches"]), children) == []


# -- query set -------------------------------------------------------------


def _docs_for_queries():
    doc_a = TechDoc(
        doc_id="swg0001",
        title="Technote swg0001",
        text="gold evidence text lives here filler content",
        qas=[
            TechQa(
                question_id="TRAIN_Q001",
                question="First question?",
                spans=["gold evidence"],
                answerable=True,
            ),
            TechQa(
                question_id="TRAIN_Q000",
                question="Second question?",
                spans=["absent mystery"],
                answerable=True,
            ),
            TechQa(
                question_id="TRAIN_Q002",
                question="No span?",
                spans=[],
                answerable=False,
            ),
        ],
    )
    doc_b = TechDoc(
        doc_id="swg0002",
        title="Technote swg0002",
        text="other document evidence",
        qas=[
            TechQa(
                question_id="DEV_Q000",
                question="Other?",
                spans=["other document evidence"],
                answerable=True,
            )
        ],
    )
    return [doc_b, doc_a]  # deliberately unsorted


def _children_by_file():
    children_a = make_children(
        "gold evidence text lives here",
        "filler content",
        file_id="swg0001",
        parent_ids=["swg0001_p0", "swg0001_p0"],
    )
    children_b = make_children(
        "other document evidence", file_id="swg0002", parent_ids=["swg0002_p0"]
    )
    return {"swg0001": children_a, "swg0002": children_b}


def test_build_techqa_queries_ordering_gold_and_stats():
    queries, stats = build_techqa_queries(
        _docs_for_queries(), _children_by_file(), parents_by_file={}
    )
    # deterministic (doc_id, question_id) order; the non-answerable
    # question is excluded
    assert [query.query_id for query in queries] == [
        "techqa-swg0001-TRAIN_Q000",
        "techqa-swg0001-TRAIN_Q001",
        "techqa-swg0002-DEV_Q000",
    ]
    by_id = {query.query_id: query for query in queries}
    gold = by_id["techqa-swg0001-TRAIN_Q001"]
    assert gold.tier == TIER_TECHQA
    assert gold.file_id == "swg0001"
    assert gold.query == "First question?"
    assert gold.target_chunk_key is None
    assert gold.target_section_id is None
    assert gold.relevant_child_keys == [
        canonical_key("swg0001", "gold evidence text lives here")
    ]
    assert gold.gold_parent_ids == ["swg0001_p0"]
    # answerable without gold: kept in the set with empty gold
    no_gold = by_id["techqa-swg0001-TRAIN_Q000"]
    assert no_gold.relevant_child_keys == []
    assert no_gold.gold_parent_ids == []

    assert stats["n_docs"] == 2
    assert stats["n_questions_total"] == 4
    assert stats["n_answerable"] == 3
    assert stats["n_spans_total"] == 3
    assert stats["n_spans_without_match"] == 1
    assert stats["n_queries_with_gold"] == 2
    assert stats["n_queries_without_gold"] == 1


def test_build_techqa_queries_same_input_same_output():
    first, first_stats = build_techqa_queries(
        _docs_for_queries(), _children_by_file(), parents_by_file={}
    )
    second, second_stats = build_techqa_queries(
        _docs_for_queries(), _children_by_file(), parents_by_file={}
    )
    assert first == second
    assert first_stats == second_stats


def test_build_techqa_queries_query_id_falls_back_to_index():
    doc = TechDoc(
        doc_id="swg0001",
        title="t",
        text="gold evidence text lives here",
        qas=[
            TechQa(
                question_id="",
                question="No id?",
                spans=["gold evidence"],
                answerable=True,
            )
        ],
    )
    queries, _ = build_techqa_queries(
        [doc], {"swg0001": make_children("gold evidence text lives here")}
    )
    assert [query.query_id for query in queries] == ["techqa-swg0001-0"]


# -- queryset round-trip ---------------------------------------------------


def test_queries_to_json_round_trip_with_gold_parents():
    queries, _ = build_techqa_queries(
        _docs_for_queries(), _children_by_file(), parents_by_file={}
    )
    restored = queries_from_json(queries_to_json(queries))
    assert restored == queries


# -- CLI -------------------------------------------------------------------


def test_cli_techqa_dataset_parses_with_default_docs():
    args = build_parser().parse_args(["--dataset", "techqa"])
    assert args.dataset == "techqa"
    assert args.techqa_docs == 550


def test_cli_techqa_docs_flag():
    args = build_parser().parse_args(["--dataset", "techqa", "--techqa-docs", "20"])
    assert args.techqa_docs == 20


def test_cli_techqa_docs_must_be_positive():
    with pytest.raises(SystemExit, match="--techqa-docs"):
        main(["--dataset", "techqa", "--techqa-docs", "0"])


def test_cli_indexing_choices_and_default():
    args = build_parser().parse_args(["--dataset", "techqa"])
    assert args.indexing == "both"
    args = build_parser().parse_args(["--dataset", "techqa", "--indexing", "flat"])
    assert args.indexing == "flat"


def test_cli_skip_ingest_requires_collections_for_indexing():
    with pytest.raises(SystemExit, match="--flat-coll"):
        main(["--dataset", "techqa", "--indexing", "flat", "--skip-ingest"])
    with pytest.raises(SystemExit, match="--tree-coll"):
        main(["--dataset", "techqa", "--indexing", "tree", "--skip-ingest"])
    with pytest.raises(SystemExit, match="--flat-coll and --tree-coll"):
        main(["--dataset", "techqa", "--skip-ingest"])


# -- report rendering ------------------------------------------------------


def test_quality_rows_include_techqa_block():
    rows = [row for row in _QUALITY_ROWS if row[0] == TIER_TECHQA]
    assert rows == [
        (TIER_TECHQA, "hit"),
        (TIER_TECHQA, "mrr"),
        (TIER_TECHQA, "ndcg"),
        (TIER_TECHQA, "precision"),
        (TIER_TECHQA, "coverage"),
        (TIER_TECHQA, "expansion"),
        (TIER_TECHQA, "direct"),
    ]


def _run_result(gold_coverage=None) -> RunResult:
    return RunResult(
        corpus=[],
        flat=IngestStats(collection_name="flat"),
        tree=IngestStats(collection_name="tree"),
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
        gold_coverage=gold_coverage or {},
    )


def test_build_report_renders_techqa_meta_and_cost_note():
    report = build_report(
        _run_result(),
        seed=42,
        section_window=3,
        k_list=[2, 3, 5],
        embedding_model="builtin",
        rerank=False,
        service_url="localhost:8002",
        sdk_version="test",
        num_queries=0,
        out_dir="out/techqa",
        dataset="techqa",
        techqa_docs=550,
    )
    assert report["meta"]["techqa_docs"] == 550
    assert report["meta"]["qasper_papers"] is None
    assert report["meta"]["cuad_contracts"] is None
    notes = "\n".join(report["cost"]["notes"])
    assert "techqa gold chunks" in notes


def test_build_report_non_techqa_meta_techqa_docs_is_none():
    report = build_report(
        _run_result(),
        seed=42,
        section_window=3,
        k_list=[2, 3, 5],
        embedding_model="builtin",
        rerank=False,
        service_url="localhost:8002",
        sdk_version="test",
        num_queries=0,
        out_dir="out",
    )
    assert report["meta"]["techqa_docs"] is None


def test_gold_coverage_lines_techqa_title_and_note():
    from eval.report import _gold_coverage_lines

    gold = {"n_docs": 2, "n_questions_total": 3, "n_queries_skipped_no_gold": 1}
    lines = _gold_coverage_lines({"meta": {"dataset": "techqa"}, "gold_coverage": gold})
    text = "\n".join(lines)
    assert _GOLD_COVERAGE_TITLES["techqa"] == "## TechQA gold coverage"
    assert "## TechQA gold coverage" in text
    assert "n_docs: 2" in text
    assert "n_questions_total: 3" in text
    assert "single annotator" in text
    assert "496 documents" in text
    assert "Nota stabilità" in text

    # empty gold coverage (demo runs) renders nothing
    assert (
        _gold_coverage_lines({"meta": {"dataset": "demo"}, "gold_coverage": {}}) == []
    )
