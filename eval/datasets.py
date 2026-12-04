from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from eval.corpus import CorpusDoc, load_corpus
from eval.cuad import build_cuad_queries, load_cuad_contracts, load_cuad_docs
from eval.metrics import TIER_CUAD, TIER_QASPER, TIER_TECHQA
from eval.qasper import build_qasper_queries, load_qasper_docs, load_qasper_papers
from eval.queryset import (
    ExportedChild,
    ExportedParent,
    ProxyQuery,
    build_query_set,
    load_golden,
)
from eval.techqa import (
    build_techqa_queries,
    load_techqa_docs,
    load_techqa_docs_contracts,
)

if TYPE_CHECKING:
    from eval.runner import Runner

"""Dataset registry: one DatasetSpec per --dataset choice, so the runner
and the CLI stay generic while the per-dataset wiring (docs loading,
query building, flag metadata) lives here.

Spec functions take the Runner as a duck-typed argument (it is the
single source of the run parameters: corpus_ids, num_queries, seed and
the per-dataset sample sizes / include flags). The demo path calls the
same functions with the same arguments as before the registry.
"""

DATASET_DEMO = "demo"
DATASET_QASPER = "qasper"
DATASET_CUAD = "cuad"
DATASET_CUAD_NATURAL = "cuad-natural"
DATASET_TECHQA = "techqa"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    # evidence tier backing the dataset queries ("" for demo: tiers are
    # constructed from the indexed chunks, not from dataset annotations)
    tier: str
    default_out: str
    load_docs: Callable[[Runner], tuple[list[CorpusDoc], list[str]]]
    build_queries: Callable[
        [Runner, dict[str, list[ExportedChild]], dict[str, list[ExportedParent]]],
        tuple[list[ProxyQuery], dict],
    ]
    # CLI flag metadata: sample-size flag and include-absent flag (None
    # for demo), plus the messages for --corpus / --queries handling
    sample_arg: str | None = None
    include_absent_arg: str | None = None
    corpus_reason: str = ""
    queries_note: str = ""


def _load_demo_docs(runner: Runner) -> tuple[list[CorpusDoc], list[str]]:
    return load_corpus(runner.corpus_ids)


def _build_demo_queries(
    runner: Runner,
    children_by_file: dict[str, list[ExportedChild]],
    parents_by_file: dict[str, list[ExportedParent]],
) -> tuple[list[ProxyQuery], dict]:
    golden = load_golden()
    return (
        build_query_set(
            children_by_file,
            parents_by_file,
            golden,
            runner.num_queries,
            runner.seed,
        ),
        {},
    )


def _load_qasper_docs(runner: Runner) -> tuple[list[CorpusDoc], list[str]]:
    return load_qasper_docs(runner.qasper_papers, runner.seed)


def _build_qasper_queries(
    runner: Runner,
    children_by_file: dict[str, list[ExportedChild]],
    parents_by_file: dict[str, list[ExportedParent]],
) -> tuple[list[ProxyQuery], dict]:
    papers, _ = load_qasper_papers(runner.qasper_papers, runner.seed)
    return build_qasper_queries(
        papers,
        children_by_file,
        parents_by_file,
        include_unanswerable=runner.qasper_include_unanswerable,
    )


def _load_cuad_docs(runner: Runner) -> tuple[list[CorpusDoc], list[str]]:
    return load_cuad_docs(runner.cuad_contracts, runner.seed)


def _build_cuad_queries(
    runner: Runner,
    children_by_file: dict[str, list[ExportedChild]],
    parents_by_file: dict[str, list[ExportedParent]],
) -> tuple[list[ProxyQuery], dict]:
    contracts, _ = load_cuad_contracts(runner.cuad_contracts, runner.seed)
    return build_cuad_queries(
        contracts,
        children_by_file,
        parents_by_file,
        include_absent=runner.cuad_include_absent,
    )


def _build_cuad_natural_queries(
    runner: Runner,
    children_by_file: dict[str, list[ExportedChild]],
    parents_by_file: dict[str, list[ExportedParent]],
) -> tuple[list[ProxyQuery], dict]:
    contracts, _ = load_cuad_contracts(runner.cuad_contracts, runner.seed)
    return build_cuad_queries(
        contracts,
        children_by_file,
        parents_by_file,
        include_absent=runner.cuad_include_absent,
        natural_queries=True,
    )


def _load_techqa_docs(runner: Runner) -> tuple[list[CorpusDoc], list[str]]:
    return load_techqa_docs(runner.techqa_docs, runner.seed, offset=runner.techqa_doc_offset)


def _build_techqa_queries(
    runner: Runner,
    children_by_file: dict[str, list[ExportedChild]],
    parents_by_file: dict[str, list[ExportedParent]],
) -> tuple[list[ProxyQuery], dict]:
    docs, _ = load_techqa_docs_contracts(
        runner.techqa_docs, runner.seed, offset=runner.techqa_doc_offset
    )
    return build_techqa_queries(docs, children_by_file, parents_by_file)


DATASETS: dict[str, DatasetSpec] = {
    DATASET_DEMO: DatasetSpec(
        name=DATASET_DEMO,
        tier="",
        default_out="out",
        load_docs=_load_demo_docs,
        build_queries=_build_demo_queries,
    ),
    DATASET_QASPER: DatasetSpec(
        name=DATASET_QASPER,
        tier=TIER_QASPER,
        default_out="out/qasper",
        load_docs=_load_qasper_docs,
        build_queries=_build_qasper_queries,
        sample_arg="--qasper-papers",
        include_absent_arg="--qasper-include-unanswerable",
        corpus_reason=(
            "the corpus is the seeded sample of Qasper dev papers (--qasper-papers)"
        ),
        queries_note=(
            "the query set holds every answerable question of the sampled papers"
        ),
    ),
    DATASET_CUAD: DatasetSpec(
        name=DATASET_CUAD,
        tier=TIER_CUAD,
        default_out="out/cuad",
        load_docs=_load_cuad_docs,
        build_queries=_build_cuad_queries,
        sample_arg="--cuad-contracts",
        include_absent_arg="--cuad-include-absent",
        corpus_reason=(
            "the corpus is the seeded sample of CUAD v1 contracts (--cuad-contracts)"
        ),
        queries_note=(
            "the query set holds every present clause type of the sampled contracts"
        ),
    ),
    DATASET_CUAD_NATURAL: DatasetSpec(
        name=DATASET_CUAD_NATURAL,
        tier=TIER_CUAD,
        default_out="out/cuad-natural",
        load_docs=_load_cuad_docs,
        build_queries=_build_cuad_natural_queries,
        sample_arg="--cuad-contracts",
        include_absent_arg="--cuad-include-absent",
        corpus_reason=(
            "the corpus is the seeded sample of CUAD v1 contracts (--cuad-contracts)"
        ),
        queries_note=(
            "the query set holds every present clause type of the sampled "
            "contracts, phrased as natural questions instead of the fixed "
            "clause-type template"
        ),
    ),
    DATASET_TECHQA: DatasetSpec(
        name=DATASET_TECHQA,
        tier=TIER_TECHQA,
        default_out="out/techqa",
        load_docs=_load_techqa_docs,
        build_queries=_build_techqa_queries,
        sample_arg="--techqa-docs",
        corpus_reason=(
            "the corpus is the seeded sample of the TechQA corpus (--techqa-docs)"
        ),
        queries_note=(
            "the query set holds every answerable question of the sampled documents"
        ),
    ),
}
