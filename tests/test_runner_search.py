from __future__ import annotations

import threading
from pathlib import Path

import pytest

from eval.metrics import TIER_CHUNK
from eval.queryset import ProxyQuery
from eval.report import QUERY_POOL_COST_NOTE, build_report
from eval.runner import IngestStats, Runner, RunResult

# all tests run on synthetic fixtures: the pytest suite never touches the
# network, Typesense nor the LLM (the hs client is a recording fake and
# _search itself is faked; _load_docs and typesense_export are patched out)


class _FakeHS:
    def get_collection(self, name):
        return {"num_documents": 1}


def _query(query_id: str) -> ProxyQuery:
    return ProxyQuery(
        query_id=query_id,
        tier=TIER_CHUNK,
        query=f"query text of {query_id}",
        file_id="f1",
        target_chunk_key="f1:key",
        target_section_id=None,
        relevant_child_keys=["f1:key"],
    )


def _runner(hs, *, repeats: int = 3) -> Runner:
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
        repeats=repeats,
        rerank=False,
        modes=["flat"],
        indexing="both",
        keep_collections=False,
        skip_ingest=True,
        existing_collections=("eval_flat_x", "eval_tree_x"),
    )


def _patch_offline(monkeypatch) -> None:
    monkeypatch.setattr(Runner, "_load_docs", lambda self: ([], []))
    monkeypatch.setattr("eval.runner.typesense_export", lambda *args: [])


def _hits(query_text: str, num_results: int) -> list[dict]:
    return [
        {
            "document": {
                "id": f"{query_text}-{position}",
                "text": f"text {query_text} {position}",
                "file_id": "f1",
            }
        }
        for position in range(num_results)
    ]


def _without_timing(records: list[dict]) -> list[dict]:
    """per_query records with the timing fields removed (times and the
    median derived from them): everything else must be identical between
    the sequential and the pooled run."""
    return [
        {
            **record,
            "modes": {
                mode: {
                    key: value
                    for key, value in mode_data.items()
                    if key not in ("times", "median")
                }
                for mode, mode_data in record["modes"].items()
            },
        }
        for record in records
    ]


def test_query_concurrency_executes_all_and_overlaps(monkeypatch):
    monkeypatch.setattr("eval.runner.QUERY_CONCURRENCY", 2)
    _patch_offline(monkeypatch)
    queries = [_query(f"q{i}") for i in range(4)]
    barrier = threading.Barrier(2, timeout=10)
    lock = threading.Lock()
    state = {"current": 0, "max": 0}

    def fake_search(self, mode, query_text, num_results):
        with lock:
            state["current"] += 1
            state["max"] = max(state["max"], state["current"])
        try:
            barrier.wait()
        finally:
            with lock:
                state["current"] -= 1
        return _hits(query_text, num_results)

    monkeypatch.setattr(Runner, "_search", fake_search)

    run = _runner(_FakeHS()).run("stamp", queries)

    # every query evaluated in the original order, every mode holds one
    # latency sample per repeat
    assert [record["query_id"] for record in run.per_query] == [
        query.query_id for query in queries
    ]
    for record in run.per_query:
        assert len(record["modes"]["flat"]["times"]) == 3
    # real overlap: the paired barrier released without breaking and two
    # searches were in flight at the same time
    assert state["max"] >= 2


def test_query_concurrency_quality_identical_to_sequential(monkeypatch):
    _patch_offline(monkeypatch)
    queries = [_query(f"q{i}") for i in range(6)]

    def fake_search(self, mode, query_text, num_results):
        return _hits(query_text, num_results)

    monkeypatch.setattr(Runner, "_search", fake_search)

    monkeypatch.setattr("eval.runner.QUERY_CONCURRENCY", 1)
    sequential = _runner(_FakeHS()).run("stamp", queries)
    monkeypatch.setattr("eval.runner.QUERY_CONCURRENCY", 3)
    pooled = _runner(_FakeHS()).run("stamp", queries)

    assert sequential.query_pool == 1
    assert pooled.query_pool == 3
    assert sequential.quality == pooled.quality
    assert _without_timing(sequential.per_query) == _without_timing(pooled.per_query)


def test_query_concurrency_search_failure_aborts(monkeypatch):
    monkeypatch.setattr("eval.runner.QUERY_CONCURRENCY", 2)
    _patch_offline(monkeypatch)
    queries = [_query(f"q{i}") for i in range(6)]

    def fake_search(self, mode, query_text, num_results):
        if query_text == "query text of q3":
            raise RuntimeError("boom")
        return _hits(query_text, num_results)

    monkeypatch.setattr(Runner, "_search", fake_search)

    # the original exception type propagates: abort semantics identical to
    # the sequential flow (no EvalError wrapper, no warn-and-skip)
    with pytest.raises(RuntimeError, match="boom"):
        _runner(_FakeHS()).run("stamp", queries)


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


def test_build_report_query_pool_meta_and_note():
    report = build_report(_run_result(), **_report_kwargs(), query_pool=2)
    assert report["meta"]["query_pool"] == 2
    notes = report["cost"]["notes"]
    assert QUERY_POOL_COST_NOTE.format(2) in notes

    report = build_report(_run_result(), **_report_kwargs())
    assert report["meta"]["query_pool"] == 1
    assert not any("QUERY_CONCURRENCY" in note for note in report["cost"]["notes"])


# -- query set subsampling (--queries on full-corpus datasets) -------------------


def test_subsample_queries_is_deterministic_and_sorted():
    from eval.runner import subsample_queries

    queries = [_query(f"q{i:03d}") for i in range(50)]

    first = subsample_queries(queries, 10, seed=42)
    second = subsample_queries(queries, 10, seed=42)
    other = subsample_queries(queries, 10, seed=7)

    assert first == second
    assert len(first) == 10
    assert len({q.query_id for q in first}) == 10
    assert [q.query_id for q in first] == sorted(q.query_id for q in first)
    assert [q.query_id for q in first] != [q.query_id for q in other]


def test_subsample_queries_full_set_is_noop():
    from eval.runner import subsample_queries

    queries = [_query(f"q{i:03d}") for i in range(5)]
    assert subsample_queries(queries, 10, seed=1) == queries
