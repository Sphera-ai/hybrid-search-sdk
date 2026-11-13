from __future__ import annotations

import pytest

from eval.metrics import (
    TIER_CHUNK,
    TIER_GOLDEN,
    TIER_QASPER,
    TIER_SECTION,
    QueryEval,
    aggregate,
    aggregate_jaccard,
    check_quality_equal,
    first_relevant_rank,
    hit_at_k,
    jaccard_overlap,
    mean,
    ndcg_at_k,
    percentile,
    precision_at_k,
    reciprocal_rank,
)


def test_mean_empty_is_none():
    assert mean([]) is None
    assert mean([2.0, 4.0]) == 3.0


def test_percentile_interpolates():
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 50) == 2.5
    assert percentile(values, 95) == pytest.approx(3.85)
    assert percentile([5.0], 95) == 5.0
    assert percentile([], 50) is None
    # input order must not matter
    assert percentile([4.0, 1.0, 3.0, 2.0], 50) == 2.5


def test_hit_at_k():
    ranked = ["a", "b", "c"]
    assert hit_at_k(ranked, {"b"}, 2)
    assert not hit_at_k(ranked, {"b"}, 1)
    assert not hit_at_k(ranked, {"z"}, 3)


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "a"], {"a"}, 2) == 0.5
    assert reciprocal_rank(["a", "x"], {"a"}, 1) == 1.0
    assert reciprocal_rank(["x", "y"], {"a"}, 2) == 0.0
    # relevant beyond the cutoff does not count
    assert reciprocal_rank(["x", "y"], {"y"}, 1) == 0.0


def test_precision_at_k():
    ranked = ["a", "b", "c", "d"]
    assert precision_at_k(ranked, {"a", "c"}, 4) == 0.5
    assert precision_at_k(ranked, {"a"}, 2) == 0.5
    assert precision_at_k(ranked, set(), 3) == 0.0


def test_ndcg_binary_single_relevant():
    ranked = ["x", "y", "a"]
    assert ndcg_at_k(ranked, {"a"}, 3) == pytest.approx(
        1.0 / __import__("math").log2(4)
    )
    # perfect ranking
    assert ndcg_at_k(["a", "x"], {"a"}, 1) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "a"], {"a"}, 2) < 1.0
    # |relevant| > k: IDCG only over k ideal positions
    assert ndcg_at_k(["a"], {"a", "b", "c"}, 1) == 1.0
    assert ndcg_at_k(["x"], {"a"}, 3) == 0.0


def test_jaccard_overlap():
    assert jaccard_overlap(["a", "b"], ["b", "c"], 2) == pytest.approx(1 / 3)
    assert jaccard_overlap(["a"], ["a"], 1) == 1.0
    # both empty: identical (vacuously) rather than a division by zero
    assert jaccard_overlap([], [], 3) is None


def _qe(tier: str, mode: str, ranked: list[str], relevant: set[str], **kwargs):
    return QueryEval(
        query_id=kwargs.pop("query_id", "q"),
        tier=tier,
        mode=mode,
        file_id=kwargs.pop("file_id", "f"),
        ranked=ranked,
        relevant=relevant,
        **kwargs,
    )


def test_aggregate_chunk_tier():
    per_query = [
        _qe(TIER_CHUNK, "flat", ["a", "b"], {"b"}),
        _qe(TIER_CHUNK, "tree-chunk", ["b", "a"], {"b"}),
    ]
    result = aggregate(per_query, [1, 2])
    chunk = result[TIER_CHUNK]
    assert chunk["flat"]["1"]["hit"] == 0.0
    assert chunk["flat"]["2"]["hit"] == 1.0
    assert chunk["tree-chunk"]["1"]["hit"] == 1.0
    assert chunk["tree-chunk"]["1"]["mrr"] == 1.0
    assert chunk["flat"]["2"]["mrr"] == 0.5


def test_aggregate_section_metrics_per_mode():
    # flat: coverage via child keys; expansion/direct must stay None
    flat = _qe(
        TIER_SECTION,
        "flat",
        ["k1", "k2"],
        {"k2"},
        parents=[None, None],
        target_section="f_p0",
        query_id="s1",
    )
    tree = _qe(
        TIER_SECTION,
        "tree-chunk",
        ["k1", "k2"],
        {"k2"},
        parents=["f_p1", "f_p0"],
        target_section="f_p0",
        query_id="s1",
    )
    direct = _qe(
        TIER_SECTION,
        "tree-section",
        ["f_p1", "f_p0"],
        {"f_p0"},
        query_id="s1",
        target_section="f_p0",
    )
    result = aggregate([flat, tree, direct], [2])
    section = result[TIER_SECTION]
    assert section["flat"]["2"]["coverage"] == 1.0
    assert section["flat"]["2"]["expansion"] is None
    assert section["flat"]["2"]["direct"] is None
    assert section["tree-chunk"]["2"]["expansion"] == 1.0
    assert section["tree-chunk"]["2"]["precision"] == 0.5
    assert section["tree-section"]["2"]["direct"] == 1.0
    assert section["tree-section"]["2"]["coverage"] == 1.0


def test_aggregate_skips_absent_tiers():
    per_query = [_qe(TIER_GOLDEN, "tree-section", ["f_p0"], {"f_p0"})]
    result = aggregate(per_query, [2])
    assert TIER_CHUNK not in result
    assert TIER_SECTION not in result
    assert result[TIER_GOLDEN]["tree-section"]["2"]["hit"] == 1.0


def test_aggregate_jaccard_pairs():
    per_query = [
        _qe(TIER_CHUNK, "flat", ["a", "b"], {"b"}, query_id="q1"),
        _qe(TIER_CHUNK, "tree-chunk", ["b", "c"], {"b"}, query_id="q1"),
        _qe(TIER_CHUNK, "flat", ["z"], {"z"}, query_id="q2"),
        _qe(TIER_CHUNK, "tree-chunk", ["y"], {"z"}, query_id="q2"),
    ]
    result = aggregate_jaccard(per_query, "flat", "tree-chunk", [2])
    # q1: {a,b} vs {b,c} -> 1/3; q2: {z} vs {y} -> 0
    assert result["2"] == pytest.approx(1 / 6)


def test_check_quality_equal_tolerates_null_and_type():
    prev = {"chunk": {"flat": {"2": {"mrr": None, "hit": 1.0}}}}
    assert (
        check_quality_equal(prev, {"chunk": {"flat": {"2": {"mrr": None, "hit": 1.0}}}})
        == []
    )
    assert check_quality_equal(
        prev, {"chunk": {"flat": {"2": {"mrr": 0.5, "hit": 1.0}}}}
    )
    assert check_quality_equal(
        prev, {"chunk": {"flat": {"2": {"mrr": None, "hit": 0.5}}}}
    )
    diverged = check_quality_equal(prev, {})
    assert any("missing in current" in d for d in diverged)


def test_first_relevant_rank():
    assert first_relevant_rank(["x", "y", "a"], {"a"}) == 3
    assert first_relevant_rank(["a"], {"a", "b"}) == 1
    assert first_relevant_rank(["x", "y"], {"z"}) is None
    assert first_relevant_rank([], {"a"}) is None


def test_aggregate_qasper_metrics_per_mode():
    # chunk modes: relevance on gold child keys, coverage = child hit
    flat = _qe(
        TIER_QASPER,
        "flat",
        ["k1", "k2", "k3"],
        {"k2", "k3"},
        parents=[None, None, None],
        query_id="q1",
    )
    # tree-chunk: expansion counts a top-k hit whose parent is a gold parent
    tree = _qe(
        TIER_QASPER,
        "tree-chunk",
        ["k1", "k2"],
        {"k2"},
        parents=["p9", "p1"],
        gold_parents={"p1"},
        query_id="q1",
    )
    # tree-section: relevance on the gold parent ids themselves
    direct = _qe(
        TIER_QASPER,
        "tree-section",
        ["p9", "p1"],
        {"p1"},
        query_id="q1",
    )
    result = aggregate([flat, tree, direct], [2])
    qasper = result[TIER_QASPER]
    assert qasper["flat"]["2"]["hit"] == 1.0
    assert qasper["flat"]["2"]["precision"] == 0.5
    assert qasper["flat"]["2"]["coverage"] == 1.0
    assert qasper["flat"]["2"]["expansion"] is None
    assert qasper["flat"]["2"]["direct"] is None
    assert qasper["tree-chunk"]["2"]["expansion"] == 1.0
    assert qasper["tree-chunk"]["2"]["precision"] == 0.5
    assert qasper["tree-section"]["2"]["direct"] == 1.0
    assert qasper["tree-section"]["2"]["coverage"] == 1.0
    assert qasper["tree-section"]["2"]["hit"] == 1.0


def test_qasper_expansion_uses_gold_parents_not_target_section():
    # a top-k hit whose parent is in gold_parents counts even when the
    # demo target_section is absent
    qe = _qe(
        TIER_QASPER,
        "tree-chunk",
        ["k1"],
        {"k1"},
        parents=["p7"],
        gold_parents={"p7"},
        target_section=None,
        query_id="q1",
    )
    result = aggregate([qe], [1])
    assert result[TIER_QASPER]["tree-chunk"]["1"]["expansion"] == 1.0
    # no gold parent reached -> 0.0, not None
    qe_miss = _qe(
        TIER_QASPER,
        "tree-chunk",
        ["k1"],
        {"k1"},
        parents=["p9"],
        gold_parents={"p7"},
        query_id="q1",
    )
    result = aggregate([qe_miss], [1])
    assert result[TIER_QASPER]["tree-chunk"]["1"]["expansion"] == 0.0


def test_demo_section_expansion_invariant_with_gold_parents_empty():
    # demo behaviour: expansion falls back to target_section when
    # gold_parents is empty (bit-identical to the pre-qasper logic)
    hit = _qe(
        TIER_SECTION,
        "tree-chunk",
        ["k1", "k2"],
        {"k2"},
        parents=["f_p1", "f_p0"],
        target_section="f_p0",
        query_id="s1",
    )
    miss = _qe(
        TIER_SECTION,
        "tree-chunk",
        ["k1", "k2"],
        {"k2"},
        parents=["f_p0", "f_p2"],
        target_section="f_p1",
        query_id="s1",
    )
    no_target = _qe(
        TIER_SECTION,
        "tree-chunk",
        ["k1"],
        set(),
        parents=["f_p0"],
        target_section=None,
        query_id="s2",
    )
    result = aggregate([hit, miss, no_target], [2])
    section = result[TIER_SECTION]
    assert section["tree-chunk"]["2"]["expansion"] == pytest.approx(1 / 3)
