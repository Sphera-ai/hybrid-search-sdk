from __future__ import annotations

import json

import pytest

import eval.qasper as qasper_module
from eval.corpus import canonical_key
from eval.metrics import TIER_QASPER
from eval.qasper import (
    CHUNK_OVERLAP_THRESHOLD,
    QasperPaper,
    QasperQa,
    _sample_paper_ids,
    build_qasper_queries,
    gold_chunks_for_qa,
    gold_parents_for_qa,
    load_qasper_docs,
    normalize_text,
    paper_to_corpus_doc,
    parse_qasper_dev,
    span_chunk_overlap,
)
from eval.queryset import (
    ExportedChild,
    ExportedParent,
    queries_from_json,
    queries_to_json,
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


def raw_answer(spans=None, *, unanswerable=False, highlighted=None, evidence=None):
    return {
        "worker_id": "w1",
        "annotation_id": "a1",
        "answer": {
            "unanswerable": unanswerable,
            "extractive_spans": spans or [],
            "yes_no": None,
            "free_form_answer": "",
            "evidence": evidence or [],
            "highlighted_evidence": highlighted or [],
        },
    }


def raw_paper(**overrides):
    paper = {
        "title": "A  Study   Title",
        "abstract": "The abstract.",
        "full_text": [
            {
                "section_name": "Intro",
                "paragraphs": ["Paragraph one.", "Paragraph two."],
            },
            {"section_name": "Method", "paragraphs": ["Paragraph three."]},
        ],
        "qas": [
            {
                "question": "What?",
                "question_id": "aaa",
                "answers": [
                    raw_answer(spans=["Paragraph one."]),
                    raw_answer(highlighted=["Paragraph two."]),
                ],
            }
        ],
        "figures_and_tables": [],
    }
    paper.update(overrides)
    return paper


# -- pure text matching ----------------------------------------------------


def test_normalize_text_lowercases_and_collapses_whitespace():
    assert normalize_text("  The   quick\tbrown\nFOX  ") == "the quick brown fox"
    assert normalize_text("") == ""


def test_span_chunk_overlap_math():
    chunk = "the quick brown fox jumps over the lazy dog"
    assert span_chunk_overlap("quick brown fox", chunk) == 1.0
    assert span_chunk_overlap("quick brown bear", chunk) == pytest.approx(2 / 3)
    assert span_chunk_overlap("", chunk) == 0.0
    assert span_chunk_overlap("  ", chunk) == 0.0
    assert span_chunk_overlap("unrelated words", "") == 0.0


def test_exact_containment_after_normalization():
    children = make_children("The Quick   Brown Fox.", "something else entirely")
    qa = QasperQa(
        question_id="q1", question="?", spans=["the quick brown fox."], answerable=True
    )
    gold = gold_chunks_for_qa(qa, children)
    assert [child.chunk_id for child in gold] == ["f_c0"]


def test_span_crossing_two_chunks_marks_both_gold_via_threshold():
    children = make_children(
        "the quick brown fox jumps over",
        "lazy dog near the riverbank today",
        "unrelated words entirely here",
    )
    span = "the quick brown fox jumps over the lazy dog near the riverbank"
    qa = QasperQa(question_id="q1", question="?", spans=[span], answerable=True)
    gold = gold_chunks_for_qa(qa, children)
    # chunk0: overlap 6/10 >= threshold; chunk1: 5/10 == threshold;
    # chunk2: no token overlap
    assert [child.chunk_id for child in gold] == ["f_c0", "f_c1"]
    assert CHUNK_OVERLAP_THRESHOLD == 0.5


def test_span_below_threshold_is_not_gold():
    children = make_children("completely different filler content here")
    qa = QasperQa(
        question_id="q1", question="?", spans=["quick brown fox jumps"], answerable=True
    )
    assert gold_chunks_for_qa(qa, children) == []


def test_empty_and_whitespace_spans_are_dropped():
    children = make_children("any text at all")
    qa = QasperQa(question_id="q1", question="?", spans=["", "   "], answerable=True)
    assert gold_chunks_for_qa(qa, children) == []


def test_gold_parents_keeps_parents_with_at_least_one_gold_child():
    children = make_children(
        "gold evidence text lives here",
        "filler filler filler filler filler",
        "more gold evidence here",
        parent_ids=["f_p0", "f_p0", "f_p1"],
    )
    qa = QasperQa(
        question_id="q1", question="?", spans=["gold evidence"], answerable=True
    )
    assert gold_parents_for_qa(qa, children) == ["f_p0", "f_p1"]
    empty = QasperQa(
        question_id="q2", question="?", spans=["nothing matches"], answerable=True
    )
    assert gold_parents_for_qa(empty, children) == []


# -- canonical parsing -----------------------------------------------------


def test_parse_qasper_dev_list_variant_union_of_annotators():
    papers = parse_qasper_dev({"1909.00694": raw_paper()})
    assert len(papers) == 1
    paper = papers[0]
    assert paper.paper_id == "1909.00694"
    # strip only: internal spacing is normalized later by the service
    assert paper.title == "A  Study   Title"
    assert paper.paragraphs == ["Paragraph one.", "Paragraph two.", "Paragraph three."]
    qa = paper.qas[0]
    assert qa.answerable
    # union over annotators: spans from w1 + highlighted evidence from w2
    assert qa.spans == ["Paragraph one.", "Paragraph two."]


def test_parse_qasper_dev_fallback_chain_and_float_selected_filter():
    paper = raw_paper(
        qas=[
            {
                "question": "What?",
                "question_id": "aaa",
                "answers": [
                    raw_answer(
                        highlighted=["A verbatim sentence."],
                        evidence=["FLOAT SELECTED: Table 1: stats."],
                    )
                ],
            },
            {
                "question": "Why?",
                "question_id": "bbb",
                "answers": [raw_answer(evidence=["Paragraph text as evidence."])],
            },
        ]
    )
    parsed = parse_qasper_dev({"p": paper})[0]
    # no spans -> highlighted evidence wins over paragraph texts
    assert parsed.qas[0].spans == ["A verbatim sentence."]
    assert parsed.qas[1].spans == ["Paragraph text as evidence."]


def test_parse_qasper_dev_all_float_selected_evidence_yields_no_spans():
    paper = raw_paper(
        qas=[
            {
                "question": "What?",
                "question_id": "aaa",
                "answers": [
                    raw_answer(
                        highlighted=["FLOAT SELECTED: Figure 1: plot."],
                        evidence=["FLOAT SELECTED: Table 1: stats."],
                    )
                ],
            }
        ]
    )
    parsed = parse_qasper_dev({"p": paper})[0]
    assert parsed.qas[0].spans == []


def test_parse_qasper_dev_single_extractive_span_string_variant():
    paper = raw_paper(
        qas=[
            {
                "question": "What?",
                "question_id": "aaa",
                "answers": [
                    {
                        "worker_id": "w1",
                        "annotation_id": "a1",
                        "answer": {
                            "unanswerable": False,
                            "extractive_span": "One single span.",
                            "yes_no": None,
                            "free_form_answer": "",
                            "evidence": [],
                            "highlighted_evidence": [],
                        },
                    }
                ],
            }
        ]
    )
    parsed = parse_qasper_dev({"p": paper})[0]
    assert parsed.qas[0].spans == ["One single span."]


def test_parse_qasper_dev_unanswerable_question_has_no_spans():
    paper = raw_paper(
        qas=[
            {
                "question": "What?",
                "question_id": "aaa",
                "answers": [raw_answer(spans=["ignored"], unanswerable=True)],
            }
        ]
    )
    parsed = parse_qasper_dev({"p": paper})[0]
    assert not parsed.qas[0].answerable
    assert parsed.qas[0].spans == []


def test_parse_qasper_dev_mixed_answerability_uses_answerable_annotators_only():
    paper = raw_paper()
    paper["qas"][0]["answers"][1]["answer"]["unanswerable"] = True
    parsed = parse_qasper_dev({"p": paper})[0]
    assert parsed.qas[0].answerable
    # the unanswerable annotator contributes nothing to the union
    assert parsed.qas[0].spans == ["Paragraph one."]


def test_parse_qasper_dev_dict_full_text_variants_deterministic_order():
    dict_by_par_id = {
        "p": {
            "title": "T",
            "abstract": "A",
            "full_text": {
                "10": {"section_name": "S", "text": "Ten."},
                "2": {"section_name": "S", "text": "Two."},
                "1": {"section_name": "S", "text": "One."},
            },
            "qas": [],
        }
    }
    assert parse_qasper_dev(dict_by_par_id)[0].paragraphs == ["One.", "Two.", "Ten."]

    dict_of_lists = {
        "p": {
            "title": "T",
            "abstract": "A",
            "full_text": {"paragraphs": [["One.", "Two."], ["Three."]]},
            "qas": [],
        }
    }
    assert parse_qasper_dev(dict_of_lists)[0].paragraphs == ["One.", "Two.", "Three."]


# -- sampling / docs -------------------------------------------------------


def test_sample_paper_ids_deterministic_and_capped():
    ids = [f"p{index:02d}" for index in range(10)]
    assert _sample_paper_ids(ids, 5, seed=42) == _sample_paper_ids(ids, 5, seed=42)
    chosen = _sample_paper_ids(ids, 5, seed=42)
    assert len(chosen) == 5
    assert set(chosen) <= set(ids)
    assert chosen == sorted(chosen)
    assert _sample_paper_ids(ids, 10, seed=42) == ids
    # request above the split size is capped at the available papers
    assert len(_sample_paper_ids(ids, 99, seed=42)) == 10


def test_paper_to_corpus_doc_full_text_deterministic():
    paper = QasperPaper(
        paper_id="1909.00694",
        title="Title",
        abstract="Abstract.",
        paragraphs=["Para one.", "Para two."],
        qas=[],
    )
    doc = paper_to_corpus_doc(paper)
    again = paper_to_corpus_doc(paper)
    assert doc.sha1 == again.sha1
    assert doc.data_uri == again.data_uri
    assert doc.file_id == "1909.00694"
    assert doc.mime == "text/plain"
    assert doc.url == "https://arxiv.org/abs/1909.00694"
    expected = "Title\n\nAbstract.\n\nPara one.\n\nPara two."
    assert doc.nbytes == len(expected.encode("utf-8"))
    assert doc.data_uri.startswith("data:text/plain;base64,")


def test_load_qasper_docs_is_deterministic_per_seed(tmp_path, monkeypatch):
    dev_json = tmp_path / "qasper-dev-v0.3.json"
    dev_json.write_text(
        json.dumps(
            {
                f"{1900 + index}.00694": raw_paper(title=f"T{index}")
                for index in range(6)
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(qasper_module, "download_qasper_dev", lambda: (dev_json, True))

    docs_first, failed = load_qasper_docs(4, seed=42)
    docs_second, _ = load_qasper_docs(4, seed=42)
    other_seed, _ = load_qasper_docs(4, seed=7)
    assert failed == []
    assert [doc.file_id for doc in docs_first] == [doc.file_id for doc in docs_second]
    assert [doc.file_id for doc in docs_first] != [doc.file_id for doc in other_seed]
    assert all(doc.cache_hit for doc in docs_first)
    assert len(docs_first) == 4


# -- query set -------------------------------------------------------------


def _papers_for_queries():
    paper_a = QasperPaper(
        paper_id="1900.00001",
        title="Title",
        abstract="Abstract.",
        paragraphs=["gold evidence text lives here", "filler content"],
        qas=[
            QasperQa(
                question_id="zzz",
                question="Where is the gold?",
                spans=["gold evidence"],
                answerable=True,
            ),
            QasperQa(
                question_id="mmm",
                question="Nothing matches?",
                spans=["absent mystery"],
                answerable=True,
            ),
            QasperQa(
                question_id="aaa", question="Unknown?", spans=[], answerable=False
            ),
        ],
    )
    paper_b = QasperPaper(
        paper_id="1900.00002",
        title="Title B",
        abstract="Abstract B.",
        paragraphs=["other paper evidence"],
        qas=[
            QasperQa(
                question_id="bbb",
                question="Other?",
                spans=["other paper evidence"],
                answerable=True,
            )
        ],
    )
    return [paper_b, paper_a]  # deliberately unsorted


def _children_by_file():
    children_a = make_children(
        "gold evidence text lives here",
        "filler content",
        file_id="1900.00001",
        parent_ids=["1900.00001_p0", "1900.00001_p0"],
    )
    children_b = make_children(
        "other paper evidence", file_id="1900.00002", parent_ids=["1900.00002_p0"]
    )
    return {
        "1900.00001": children_a,
        "1900.00002": children_b,
    }


def test_build_qasper_queries_ordering_gold_and_stats():
    queries, stats = build_qasper_queries(
        _papers_for_queries(), _children_by_file(), parents_by_file={}
    )
    # deterministic (paper_id, question_id) order; the unanswerable
    # question is excluded by default
    assert [query.query_id for query in queries] == [
        "qasper-1900.00001-mmm",
        "qasper-1900.00001-zzz",
        "qasper-1900.00002-bbb",
    ]
    by_id = {query.query_id: query for query in queries}
    gold = by_id["qasper-1900.00001-zzz"]
    assert gold.tier == TIER_QASPER
    assert gold.file_id == "1900.00001"
    assert gold.target_chunk_key is None
    assert gold.target_section_id is None
    assert gold.relevant_child_keys == [
        canonical_key("1900.00001", "gold evidence text lives here")
    ]
    assert gold.gold_parent_ids == ["1900.00001_p0"]
    # answerable without gold: kept in the set with empty gold
    no_gold = by_id["qasper-1900.00001-mmm"]
    assert no_gold.relevant_child_keys == []
    assert no_gold.gold_parent_ids == []

    assert stats["n_papers"] == 2
    assert stats["n_questions_total"] == 4
    assert stats["n_answerable"] == 3
    assert stats["n_unanswerable_excluded"] == 1
    assert stats["n_unanswerable_included"] == 0
    assert stats["n_queries_with_gold"] == 2
    assert stats["n_queries_without_gold"] == 1
    assert stats["n_spans_total"] == 3
    assert stats["n_spans_without_match"] == 1


def test_build_qasper_queries_include_unanswerable_flag():
    queries, stats = build_qasper_queries(
        _papers_for_queries(),
        _children_by_file(),
        parents_by_file={},
        include_unanswerable=True,
    )
    assert [query.query_id for query in queries] == [
        "qasper-1900.00001-aaa",
        "qasper-1900.00001-mmm",
        "qasper-1900.00001-zzz",
        "qasper-1900.00002-bbb",
    ]
    by_id = {query.query_id: query for query in queries}
    included = by_id["qasper-1900.00001-aaa"]
    assert included.relevant_child_keys == []
    assert included.gold_parent_ids == []
    assert stats["n_unanswerable_excluded"] == 0
    assert stats["n_unanswerable_included"] == 1
    # unanswerable questions never count as answerable-without-gold
    assert stats["n_queries_without_gold"] == 1


def test_build_qasper_queries_same_input_same_output():
    first, first_stats = build_qasper_queries(
        _papers_for_queries(), _children_by_file(), parents_by_file={}
    )
    second, second_stats = build_qasper_queries(
        _papers_for_queries(), _children_by_file(), parents_by_file={}
    )
    assert first == second
    assert first_stats == second_stats


# -- queryset round-trip ---------------------------------------------------


def test_group_by_file_uses_raw_file_id_from_export():
    """Regression: the service sanitizes chunk-id prefixes (dots become
    underscores plus a sha1 suffix), so grouping must use the exported
    file_id field, not the chunk-id prefix."""
    from eval.runner import _group_by_file

    children = [
        ExportedChild(
            chunk_id="1605_06083_e87d43aa_c1",
            canonical_key="k2",
            text="t2",
            parent_id="1605_06083_e87d43aa_p0",
            file_id="1605.06083",
        ),
        ExportedChild(
            chunk_id="1605_06083_e87d43aa_c0",
            canonical_key="k1",
            text="t1",
            parent_id="1605_06083_e87d43aa_p0",
            file_id="1605.06083",
        ),
    ]
    parents = [
        ExportedParent(
            chunk_id="1605_06083_e87d43aa_p0",
            text="parent",
            child_keys=[],
            file_id="1605.06083",
        )
    ]
    grouped_children = _group_by_file(children, "_c")
    grouped_parents = _group_by_file(parents, "_p")
    assert list(grouped_children) == ["1605.06083"]
    # id-suffix order preserved within the file
    assert [child.chunk_id for child in grouped_children["1605.06083"]] == [
        "1605_06083_e87d43aa_c0",
        "1605_06083_e87d43aa_c1",
    ]
    assert list(grouped_parents) == ["1605.06083"]
    # legacy fallback: entries without a file_id group by id prefix
    legacy = [
        ExportedChild(
            chunk_id="test_basket_c0", canonical_key="k", text="t", parent_id=None
        )
    ]
    assert list(_group_by_file(legacy, "_c")) == ["test_basket"]


def test_paper_size_lines_renders_real_aggregate_nesting():
    """Regression: quality_by_paper_size holds the full aggregate nesting
    (bucket -> tier -> mode -> k -> metric); the markdown renderer must
    not read tier names as modes."""
    from eval.metrics import QueryEval, aggregate
    from eval.report import _paper_size_lines

    short_qe = QueryEval(
        query_id="q1",
        tier=TIER_QASPER,
        mode="flat",
        file_id="p1",
        ranked=["k1"],
        relevant={"k1"},
    )
    size_quality = {
        "short": aggregate([short_qe], [2]),
        "long": aggregate([short_qe], [2]),
    }
    lines = _paper_size_lines(
        {"meta": {"k_list": [2]}, "quality_by_paper_size": size_quality}
    )
    text = "\n".join(lines)
    assert "## Breakdown by document size" in text
    assert "flat k=2" in text
    assert "short" in text and "long" in text
    assert "qasper (gold evidence)" in text


def test_paper_size_lines_empty_without_buckets():
    from eval.report import _paper_size_lines

    assert (
        _paper_size_lines({"meta": {"k_list": [2]}, "quality_by_paper_size": {}}) == []
    )


def test_proxy_query_gold_parent_ids_default_keeps_old_json_loadable():
    old_entry = {
        "query_id": "chunk-f-0",
        "tier": "chunk",
        "query": "a query",
        "file_id": "f",
        "target_chunk_key": "f:abc",
        "target_section_id": None,
        "relevant_child_keys": ["f:abc"],
    }
    loaded = queries_from_json([old_entry])
    assert loaded[0].gold_parent_ids == []


def test_queries_to_json_round_trip_with_gold_parents():
    queries, _ = build_qasper_queries(
        _papers_for_queries(), _children_by_file(), parents_by_file={}
    )
    restored = queries_from_json(queries_to_json(queries))
    assert restored == queries
