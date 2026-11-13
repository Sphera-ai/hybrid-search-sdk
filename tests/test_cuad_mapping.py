from __future__ import annotations

import json

import eval.cuad as cuad_module
from eval.corpus import canonical_key
from eval.cuad import (
    CuadClause,
    CuadContract,
    _sample_contract_ids,
    build_cuad_queries,
    contract_to_corpus_doc,
    gold_chunks_for_clause,
    gold_parents_for_clause,
    load_cuad_docs,
    parse_cuad,
)
from eval.metrics import TIER_CUAD
from eval.queryset import (
    ExportedChild,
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


def raw_clause(
    question, *, answers=None, impossible=False, span=None
):
    return {
        "question": question,
        "id": "title__clause-type",
        "answers": (
            [{"text": span, "answer_start": 0}] if span else (answers or [])
        ),
        "is_impossible": impossible,
    }


def raw_contract(**overrides):
    contract = {
        "title": "ACME_Co_2020-EX-10.DISTRIBUTOR AGREEMENT",
        "paragraphs": [
            {
                "context": "First paragraph text. Second sentence.",
                "qas": [
                    raw_clause(
                        'Highlight the parts (if any) of this contract related to "Governing Law" that should be reviewed by a lawyer.',
                        span="First paragraph text.",
                    ),
                    raw_clause(
                        'Highlight the parts (if any) of this contract related to "Termination" that should be reviewed by a lawyer.',
                        impossible=True,
                    ),
                ],
            }
        ],
    }
    contract.update(overrides)
    return contract


# -- canonical parsing -----------------------------------------------------


def test_parse_cuad_squad_shape_sorted_by_contract_id():
    contracts = parse_cuad(
        {
            "version": "aok_v1.0",
            "data": [raw_contract(), raw_contract(title="Beta LLC Agreement")],
        }
    )
    assert [c.contract_id for c in contracts] == [
        "ACME_Co_2020-EX-10_DISTRIBUTOR_AGREEMENT",
        "Beta_LLC_Agreement",
    ]
    first = contracts[0]
    assert first.title == "ACME_Co_2020-EX-10.DISTRIBUTOR AGREEMENT"
    assert first.text == "First paragraph text. Second sentence."
    assert [(c.clause_idx, c.present) for c in first.clauses] == [(0, True), (1, False)]
    assert first.clauses[0].spans == ["First paragraph text."]


def test_parse_cuad_accepts_bare_list_variant():
    contracts = parse_cuad([raw_contract(title="T")])
    assert [c.contract_id for c in contracts] == ["T"]
    assert parse_cuad({"no_data_key": []}) == []
    assert parse_cuad({"data": "not-a-list"}) == []


def test_parse_cuad_groups_entries_by_question_template():
    """Per-annotator variant: several raw entries share the same
    question template; the parser yields one clause with the ordered
    union of the spans and the minimum original index."""
    question = 'Highlight the parts (if any) of this contract related to "Assignment" that should be reviewed by a lawyer.'
    contract = raw_contract(
        paragraphs=[
            {
                "context": "First paragraph text. Second sentence.",
                "qas": [
                    raw_clause(question, span="Second sentence."),
                    raw_clause(question, span="First paragraph text."),
                    raw_clause(question),
                ],
            }
        ]
    )
    parsed = parse_cuad({"data": [contract]})[0]
    assert len(parsed.clauses) == 1
    clause = parsed.clauses[0]
    # first-encounter union, no duplicates, min original index
    assert clause.spans == ["Second sentence.", "First paragraph text."]
    assert clause.clause_idx == 0
    assert clause.present


def test_parse_cuad_mixed_group_present_occurrence_wins():
    question = 'Highlight the parts (if any) of this contract related to "Assignment" that should be reviewed by a lawyer.'
    contract = raw_contract(
        paragraphs=[
            {
                "context": "First paragraph text.",
                "qas": [
                    raw_clause(question, impossible=True),
                    raw_clause(question, span="First paragraph text."),
                ],
            }
        ]
    )
    clause = parse_cuad({"data": [contract]})[0].clauses[0]
    assert clause.present
    assert clause.spans == ["First paragraph text."]


def test_parse_cuad_absent_clause_has_no_spans():
    contract = raw_contract()
    parsed = parse_cuad({"data": [contract]})[0]
    absent = parsed.clauses[1]
    assert not absent.present
    assert absent.spans == []


def test_parse_cuad_field_variants():
    contract = raw_contract(
        title="Variants.pdf",
        paragraphs=[
            {
                "context": "First paragraph text.",
                "qas": [
                    # bare string instead of the answers list
                    {"question": "Q1?", "answers": ["First paragraph text."]},
                    # single dict instead of a list
                    {"question": "Q2?", "answers": {"text": "First paragraph text."}},
                    # empty/None answers and missing answers key
                    {"question": "Q3?", "answers": []},
                    {"question": "Q4?", "answers": [{"text": None, "answer_start": 0}]},
                    {"question": "Q5?"},
                    # non-dict entries are skipped
                    "not-a-dict",
                ],
            }
        ],
    )
    parsed = parse_cuad({"data": [contract]})[0]
    by_question = {clause.question: clause for clause in parsed.clauses}
    assert by_question["Q1?"].spans == ["First paragraph text."]
    assert by_question["Q2?"].spans == ["First paragraph text."]
    for question in ("Q3?", "Q4?", "Q5?"):
        assert not by_question[question].present
    assert by_question["Q5?"].clause_idx == 4  # non-dict skipped from indexes


def test_contract_id_slug_extension_and_collisions():
    contracts = parse_cuad(
        {
            "data": [
                raw_contract(title="Same Name.pdf"),
                raw_contract(title="Same Name.pdf"),
                raw_contract(title="EX-10.26-PROMOTION AND DISTRIBUTION"),
                raw_contract(title="   "),
            ]
        }
    )
    # extension stripped, spaces collapsed; collisions get a counter
    # suffix in raw-list order
    assert [c.contract_id for c in contracts] == [
        "EX-10_26-PROMOTION_AND_DISTRIBUTION",
        "Same_Name",
        "Same_Name-2",
        "contract",
    ]


# -- sampling / docs -------------------------------------------------------


def test_sample_contract_ids_deterministic_and_capped():
    ids = [f"c{index:02d}" for index in range(10)]
    assert _sample_contract_ids(ids, 5, seed=42) == _sample_contract_ids(
        ids, 5, seed=42
    )
    chosen = _sample_contract_ids(ids, 5, seed=42)
    assert len(chosen) == 5
    assert set(chosen) <= set(ids)
    assert chosen == sorted(chosen)
    assert _sample_contract_ids(ids, 10, seed=42) == ids
    # request above the dataset size is capped at the available contracts
    assert len(_sample_contract_ids(ids, 99, seed=42)) == 10


def test_contract_to_corpus_doc_full_text_deterministic():
    contract = CuadContract(
        contract_id="acme",
        title="ACME Agreement",
        text="First paragraph text.\n\nSecond section.",
        clauses=[],
    )
    doc = contract_to_corpus_doc(contract)
    again = contract_to_corpus_doc(contract)
    assert doc.sha1 == again.sha1
    assert doc.data_uri == again.data_uri
    assert doc.file_id == "acme"
    assert doc.mime == "text/plain"
    assert doc.url == "https://huggingface.co/datasets/theatticusproject/cuad"
    expected = "ACME Agreement\n\nFirst paragraph text.\n\nSecond section."
    assert doc.nbytes == len(expected.encode("utf-8"))
    assert doc.data_uri.startswith("data:text/plain;base64,")


def test_load_cuad_docs_is_deterministic_per_seed(tmp_path, monkeypatch):
    cuad_json = tmp_path / "CUAD_v1.json"
    cuad_json.write_text(
        json.dumps(
            {
                "version": "aok_v1.0",
                "data": [
                    raw_contract(title=f"Contract {index:02d}")
                    for index in range(6)
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(cuad_module, "download_cuad_json", lambda: (cuad_json, True))

    docs_first, failed = load_cuad_docs(4, seed=42)
    docs_second, _ = load_cuad_docs(4, seed=42)
    other_seed, _ = load_cuad_docs(4, seed=7)
    assert failed == []
    assert [doc.file_id for doc in docs_first] == [doc.file_id for doc in docs_second]
    assert [doc.file_id for doc in docs_first] != [doc.file_id for doc in other_seed]
    assert all(doc.cache_hit for doc in docs_first)
    assert len(docs_first) == 4


# -- pure gold mapping -----------------------------------------------------


def test_gold_chunks_containment_after_normalization():
    children = make_children("The Quick   Brown Fox.", "something else entirely")
    gold = gold_chunks_for_clause(["the quick brown fox."], children)
    assert [child.chunk_id for child in gold] == ["f_c0"]


def test_gold_chunks_overlap_threshold_crossing():
    children = make_children(
        "the quick brown fox jumps over",
        "lazy dog near the riverbank today",
        "unrelated words entirely here",
    )
    span = "the quick brown fox jumps over the lazy dog near the riverbank"
    gold = gold_chunks_for_clause([span], children)
    assert [child.chunk_id for child in gold] == ["f_c0", "f_c1"]


def test_gold_chunks_union_over_multiple_spans():
    children = make_children("gold evidence text lives here", "more gold here")
    gold = gold_chunks_for_clause(["gold evidence", "more gold"], children)
    assert [child.chunk_id for child in gold] == ["f_c0", "f_c1"]


def test_gold_chunks_empty_spans_and_absent_clause():
    children = make_children("any text at all")
    assert gold_chunks_for_clause([], children) == []
    assert gold_chunks_for_clause(["", "   "], children) == []


def test_gold_parents_keeps_parents_with_at_least_one_gold_child():
    children = make_children(
        "gold evidence text lives here",
        "filler filler filler filler filler",
        "more gold evidence here",
        parent_ids=["f_p0", "f_p0", "f_p1"],
    )
    assert gold_parents_for_clause(["gold evidence"], children) == ["f_p0", "f_p1"]
    assert gold_parents_for_clause(["nothing matches"], children) == []


# -- query set -------------------------------------------------------------


def _contracts_for_queries():
    contract_a = CuadContract(
        contract_id="acme",
        title="ACME",
        text="gold evidence text lives here filler content",
        clauses=[
            CuadClause(
                clause_idx=0,
                question="Where is the gold?",
                spans=["gold evidence"],
                present=True,
            ),
            CuadClause(
                clause_idx=1,
                question="Nothing matches?",
                spans=["absent mystery"],
                present=True,
            ),
            CuadClause(clause_idx=2, question="Unknown?", spans=[], present=False),
        ],
    )
    contract_b = CuadContract(
        contract_id="beta",
        title="Beta",
        text="other paper evidence",
        clauses=[
            CuadClause(
                clause_idx=0,
                question="Other?",
                spans=["other paper evidence"],
                present=True,
            )
        ],
    )
    return [contract_b, contract_a]  # deliberately unsorted


def _children_by_file():
    children_a = make_children(
        "gold evidence text lives here",
        "filler content",
        file_id="acme",
        parent_ids=["acme_p0", "acme_p0"],
    )
    children_b = make_children(
        "other paper evidence", file_id="beta", parent_ids=["beta_p0"]
    )
    return {"acme": children_a, "beta": children_b}


def test_build_cuad_queries_ordering_gold_and_stats():
    queries, stats = build_cuad_queries(
        _contracts_for_queries(), _children_by_file(), parents_by_file={}
    )
    # deterministic (contract_id, clause_idx) order; the absent clause is
    # excluded by default
    assert [query.query_id for query in queries] == [
        "cuad-acme-0",
        "cuad-acme-1",
        "cuad-beta-0",
    ]
    by_id = {query.query_id: query for query in queries}
    gold = by_id["cuad-acme-0"]
    assert gold.tier == TIER_CUAD
    assert gold.file_id == "acme"
    assert gold.target_chunk_key is None
    assert gold.target_section_id is None
    assert gold.relevant_child_keys == [canonical_key("acme", "gold evidence text lives here")]
    assert gold.gold_parent_ids == ["acme_p0"]
    # present without gold: kept in the set with empty gold
    no_gold = by_id["cuad-acme-1"]
    assert no_gold.relevant_child_keys == []
    assert no_gold.gold_parent_ids == []

    assert stats["n_contracts"] == 2
    assert stats["n_clauses_total"] == 4
    assert stats["n_present"] == 3
    assert stats["n_absent_excluded"] == 1
    assert stats["n_absent_included"] == 0
    assert stats["n_queries_with_gold"] == 2
    assert stats["n_queries_without_gold"] == 1
    assert stats["n_spans_total"] == 3
    assert stats["n_spans_without_match"] == 1


def test_build_cuad_queries_include_absent_flag():
    queries, stats = build_cuad_queries(
        _contracts_for_queries(),
        _children_by_file(),
        parents_by_file={},
        include_absent=True,
    )
    assert [query.query_id for query in queries] == [
        "cuad-acme-0",
        "cuad-acme-1",
        "cuad-acme-2",
        "cuad-beta-0",
    ]
    by_id = {query.query_id: query for query in queries}
    included = by_id["cuad-acme-2"]
    assert included.query == "Unknown?"
    assert included.relevant_child_keys == []
    assert included.gold_parent_ids == []
    assert stats["n_absent_excluded"] == 0
    assert stats["n_absent_included"] == 1
    # absent clauses never count as present-without-gold
    assert stats["n_queries_without_gold"] == 1


def test_build_cuad_queries_same_input_same_output():
    first, first_stats = build_cuad_queries(
        _contracts_for_queries(), _children_by_file(), parents_by_file={}
    )
    second, second_stats = build_cuad_queries(
        _contracts_for_queries(), _children_by_file(), parents_by_file={}
    )
    assert first == second
    assert first_stats == second_stats


# -- queryset round-trip ---------------------------------------------------


def test_queries_to_json_round_trip_with_gold_parents():
    queries, _ = build_cuad_queries(
        _contracts_for_queries(), _children_by_file(), parents_by_file={}
    )
    restored = queries_from_json(queries_to_json(queries))
    assert restored == queries


def test_group_by_file_with_pdf_title_ids():
    """The service sanitizes the chunk-id prefix of file ids with dots
    (dashes/spaces move too); grouping must use the raw exported
    file_id, and the .pdf suffix survives."""
    from eval.runner import _group_by_file

    children = [
        ExportedChild(
            chunk_id="ABC_Co_Agreement_pdf_5af1a9e4_c1",
            canonical_key="k2",
            text="t2",
            parent_id="ABC_Co_Agreement_pdf_5af1a9e4_p0",
            file_id="ABC_Co_Agreement.pdf",
        ),
        ExportedChild(
            chunk_id="ABC_Co_Agreement_pdf_5af1a9e4_c0",
            canonical_key="k1",
            text="t1",
            parent_id="ABC_Co_Agreement_pdf_5af1a9e4_p0",
            file_id="ABC_Co_Agreement.pdf",
        ),
    ]
    grouped = _group_by_file(children, "_c")
    assert list(grouped) == ["ABC_Co_Agreement.pdf"]
    assert [child.chunk_id for child in grouped["ABC_Co_Agreement.pdf"]] == [
        "ABC_Co_Agreement_pdf_5af1a9e4_c0",
        "ABC_Co_Agreement_pdf_5af1a9e4_c1",
    ]


# -- report rendering ------------------------------------------------------


def test_gold_coverage_lines_dataset_titles_and_notes():
    from eval.report import _gold_coverage_lines

    gold = {"n_contracts": 2, "n_queries_skipped_no_gold": 1}
    qasper_lines = _gold_coverage_lines(
        {"meta": {"dataset": "qasper"}, "gold_coverage": gold}
    )
    text = "\n".join(qasper_lines)
    assert "## Qasper gold coverage" in text
    assert "n_contracts: 2" in text
    assert "Qasper dev split (AllenAI)" in text
    assert "Nota stabilità" in text

    cuad_lines = _gold_coverage_lines(
        {"meta": {"dataset": "cuad"}, "gold_coverage": gold}
    )
    text = "\n".join(cuad_lines)
    assert "## Cuad gold coverage" in text
    assert "CUAD v1 (The Atticus Project, MIT license)" in text

    # empty gold coverage (demo runs) renders nothing
    assert _gold_coverage_lines({"meta": {"dataset": "demo"}, "gold_coverage": {}}) == []


def test_gold_coverage_lines_default_title_for_legacy_reports():
    from eval.report import _gold_coverage_lines

    lines = _gold_coverage_lines({"gold_coverage": {"n_papers": 1}})
    assert "## Qasper gold coverage" in lines[0]
