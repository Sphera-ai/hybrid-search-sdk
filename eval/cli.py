from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from eval.corpus import DEFAULT_CORPUS
from eval.datasets import (
    DATASET_CUAD,
    DATASET_CUAD_NATURAL,
    DATASET_QASPER,
    DATASET_TECHQA,
    DATASETS,
)
from eval.metrics import check_quality_equal
from eval.queryset import ProxyQuery, queries_from_json
from eval.report import build_report, write_json, write_markdown
from eval.runner import ALL_MODES, Runner
from hybridsearch import EmbeddingModel, HybridSearch

"""CLI entry point: argparse plus the end-to-end orchestration
(collections → queries → searches → report → teardown / check)."""

logger = logging.getLogger(__name__)

DEFAULT_SERVICE_URL = "http://localhost:8002"
DEFAULT_TYPESENSE_URL = "http://localhost:8108"
DEFAULT_API_KEY = "test"
DEFAULT_K = "2,3,5"

EMBEDDING_CHOICES = {
    "builtin": EmbeddingModel.MULTILINGUAL_E5_SMALL,
    "remote": EmbeddingModel.REMOTE_QWEN_3_8B,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval",
        description=(
            "Repeatable benchmark comparing flat vs chunk-tree retrieval "
            "on the hybrid-search service"
        ),
    )
    parser.add_argument("--service-url", default=DEFAULT_SERVICE_URL)
    parser.add_argument("--api-key", default=DEFAULT_API_KEY)
    parser.add_argument("--typesense-url", default=DEFAULT_TYPESENSE_URL)
    parser.add_argument("--corpus", nargs="+", default=None)
    parser.add_argument("--queries", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--section-window", type=int, default=3)
    parser.add_argument(
        "--embedding", choices=sorted(EMBEDDING_CHOICES), default="builtin"
    )
    parser.add_argument("--k", type=str, default=DEFAULT_K)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument(
        "--contextual",
        action="store_true",
        help=(
            "prepend LLM-generated situational notes to the chunks before "
            "indexing (applied to both collections)"
        ),
    )
    parser.add_argument(
        "--with-summary",
        action="store_true",
        help=(
            "index one LLM-generated document summary entry per document "
            "alongside the chunks, like AVA production does"
        ),
    )
    parser.add_argument(
        "--with-questions",
        action="store_true",
        help=(
            "index one LLM-generated synthetic-questions entry per document "
            "(inverse-HyDE) alongside the chunks"
        ),
    )
    parser.add_argument(
        "--with-questions-chunk",
        action="store_true",
        help=(
            "index one LLM-generated synthetic-questions entry per chunk "
            "(inverse-HyDE chunk variant), generated after the ingest; a hit "
            "on an entry is scored as a hit on its parent chunk"
        ),
    )
    parser.add_argument(
        "--with-questions-merged",
        action="store_true",
        help=(
            "merged variant: the per-chunk synthetic questions are appended "
            "to the chunk text itself (one object per chunk, no extra "
            "entries; doc2query-style expansion); generated after the "
            "ingest by rewriting each chunk in place"
        ),
    )
    parser.add_argument("--modes", type=str, default=",".join(ALL_MODES))
    parser.add_argument(
        "--indexing",
        choices=("both", "flat", "tree"),
        default="both",
        help=(
            "collections to build: both (default), flat only (no chunk "
            "tree: the modes backed by the tree are skipped) or tree only"
        ),
    )
    parser.add_argument("--keep-collections", action="store_true")
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument("--flat-coll", type=str, default=None)
    parser.add_argument("--tree-coll", type=str, default=None)
    parser.add_argument("--queries-file", type=str, default=None)
    parser.add_argument("--check", type=str, default=None)
    parser.add_argument(
        "--dataset",
        choices=("demo", "qasper", "cuad", "cuad-natural", "techqa"),
        default="demo",
    )
    parser.add_argument("--qasper-papers", type=int, default=150)
    parser.add_argument("--qasper-include-unanswerable", action="store_true")
    parser.add_argument("--cuad-contracts", type=int, default=100)
    parser.add_argument("--cuad-include-absent", action="store_true")
    parser.add_argument("--techqa-docs", type=int, default=550)
    parser.add_argument(
        "--techqa-doc-offset",
        type=int,
        default=None,
        help=(
            "sibling regime: window [offset, offset+n_docs) of the ordered "
            "corpus excluding the seed sample of 200 (the paired 200-doc "
            "arms), guaranteeing a disjoint distractor collection; omit it "
            "for the seeded-sample behavior"
        ),
    )
    parser.add_argument("--out", type=str, default=None)
    return parser


def parse_k(value: str) -> list[int]:
    try:
        k_list = sorted({int(part) for part in value.split(",") if part.strip()})
    except ValueError as exc:
        raise SystemExit(f"--k must be comma-separated integers: {exc}") from exc
    if not k_list or any(k < 1 for k in k_list):
        raise SystemExit("--k must contain positive integers")
    if max(k_list) > 100:
        raise SystemExit("--k values are capped at 100 (service num_results limit)")
    return k_list


def parse_modes(value: str) -> list[str]:
    modes = [part.strip() for part in value.split(",") if part.strip()]
    unknown = [mode for mode in modes if mode not in ALL_MODES]
    if unknown or not modes:
        raise SystemExit(f"unknown --modes {unknown or '(empty)'}; valid: {ALL_MODES}")
    return modes


def parse_service_url(value: str) -> tuple[str, int]:
    parsed = urlparse(value if "//" in value else f"http://{value}")
    if not parsed.hostname:
        raise SystemExit(f"invalid --service-url: {value}")
    return f"{parsed.scheme or 'http'}://{parsed.hostname}", parsed.port or 8002


def load_queries_file(path: str) -> list[ProxyQuery]:
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    return queries_from_json(entries)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)

    k_list = parse_k(args.k)
    modes = parse_modes(args.modes)
    url, port = parse_service_url(args.service_url)
    if (
        args.with_questions + args.with_questions_chunk + args.with_questions_merged
    ) > 1:
        raise SystemExit(
            "--with-questions, --with-questions-chunk and "
            "--with-questions-merged are granularities/variants of the "
            "same component: use one at a time"
        )

    spec = DATASETS[args.dataset]
    if spec.corpus_reason and args.corpus:
        raise SystemExit(
            f"--corpus cannot be combined with --dataset {args.dataset}: "
            f"{spec.corpus_reason}"
        )
    if spec.queries_note and args.queries is not None:
        logger.info(
            f"--queries {args.queries} subsamples the {args.dataset} query "
            f"set (seeded); {spec.queries_note}"
        )
    for flag, value in (
        ("--qasper-papers", args.qasper_papers),
        ("--cuad-contracts", args.cuad_contracts),
        ("--techqa-docs", args.techqa_docs),
    ):
        if value < 1:
            raise SystemExit(f"{flag} must be >= 1")
    if args.techqa_doc_offset is not None and args.techqa_doc_offset < 0:
        raise SystemExit("--techqa-doc-offset must be >= 0")
    if args.skip_ingest:
        if args.indexing == "both" and not (args.flat_coll and args.tree_coll):
            raise SystemExit("--skip-ingest requires --flat-coll and --tree-coll")
        if args.indexing == "flat" and not args.flat_coll:
            raise SystemExit("--skip-ingest with --indexing flat requires --flat-coll")
        if args.indexing == "tree" and not args.tree_coll:
            raise SystemExit("--skip-ingest with --indexing tree requires --tree-coll")
    if args.skip_ingest and args.with_summary and args.with_questions_merged:
        raise SystemExit(
            "--skip-ingest with --with-summary and --with-questions-merged "
            "cannot identify the summary entries in the reused collection: "
            "rerun the ingest or drop --with-summary"
        )
    if args.embedding == "remote" and args.rerank:
        logger.info(
            "--rerank ignored in remote mode: the service always reranks "
            "remote-embedding collections"
        )

    corpus_ids = args.corpus or DEFAULT_CORPUS
    num_queries = args.queries if args.queries is not None else 40
    out_dir = Path(args.out or spec.default_out)

    hs = HybridSearch(api_key=args.api_key, url=url, port=port)
    if not hs.check_api_key():
        raise SystemExit(f"service at {url}:{port} is unreachable or key is invalid")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    queries = load_queries_file(args.queries_file) if args.queries_file else None

    runner = Runner(
        hs,
        typesense_url=args.typesense_url,
        api_key=args.api_key,
        out_dir=out_dir,
        corpus_ids=corpus_ids,
        num_queries=num_queries,
        seed=args.seed,
        section_window=args.section_window,
        embedding_model=EMBEDDING_CHOICES[args.embedding],
        k_list=k_list,
        repeats=args.repeats,
        rerank=args.rerank,
        contextual=args.contextual,
        with_summary=args.with_summary,
        with_questions=args.with_questions,
        with_questions_chunk=args.with_questions_chunk,
        with_questions_merged=args.with_questions_merged,
        modes=modes,
        indexing=args.indexing,
        keep_collections=args.keep_collections,
        skip_ingest=args.skip_ingest,
        existing_collections=(
            (args.flat_coll, args.tree_coll) if args.skip_ingest else None
        ),
        dataset=args.dataset,
        qasper_papers=args.qasper_papers,
        qasper_include_unanswerable=args.qasper_include_unanswerable,
        cuad_contracts=args.cuad_contracts,
        cuad_include_absent=args.cuad_include_absent,
        techqa_docs=args.techqa_docs,
        techqa_doc_offset=args.techqa_doc_offset,
    )

    try:
        run = runner.run(stamp, queries)
        runner.save_run_files(run)
        import hybridsearch

        sdk_version = getattr(hybridsearch, "__version__", None)
        if sdk_version is None:
            try:
                from importlib.metadata import version

                sdk_version = version("hybrid_search")
            except Exception:
                sdk_version = "unknown"
        report = build_report(
            run,
            seed=args.seed,
            section_window=args.section_window,
            k_list=k_list,
            embedding_model=EMBEDDING_CHOICES[args.embedding].value,
            rerank=args.rerank,
            contextual=args.contextual,
            with_summary=args.with_summary,
            with_questions=args.with_questions,
            with_questions_chunk=args.with_questions_chunk,
            with_questions_merged=args.with_questions_merged,
            query_pool=run.query_pool,
            ingest_pool=run.ingest_pool,
            service_url=f"{url}:{port}",
            sdk_version=sdk_version,
            num_queries=len(run.queries),
            out_dir=str(out_dir),
            dataset=args.dataset,
            indexing=args.indexing,
            modes=modes,
            repeats=args.repeats,
            skip_ingest=args.skip_ingest,
            keep_collections=args.keep_collections,
            qasper_papers=args.qasper_papers
            if args.dataset == DATASET_QASPER
            else None,
            cuad_contracts=args.cuad_contracts
            if args.dataset in (DATASET_CUAD, DATASET_CUAD_NATURAL)
            else None,
            techqa_docs=args.techqa_docs if args.dataset == DATASET_TECHQA else None,
        )
        json_path = write_json(report, out_dir)
        md_path = write_markdown(report, out_dir)
    finally:
        if not args.keep_collections:
            runner.teardown()

    logger.info("report written: %s and %s", json_path, md_path)
    if not args.keep_collections:
        logger.info(
            "collections %s / %s deleted (use --keep-collections to reuse them)",
            report["collections"]["flat"]["name"],
            report["collections"]["tree"]["name"],
        )

    if args.check:
        previous = json.loads(Path(args.check).read_text(encoding="utf-8"))
        divergences = check_quality_equal(
            previous.get("quality", {}), report["quality"]
        )
        if divergences:
            for item in divergences:
                logger.error("quality divergence: %s", item)
            print(f"CHECK FAILED: {len(divergences)} divergences", file=sys.stderr)
            return 1
        print("CHECK OK: quality sections identical")

    _print_summary(report)
    return 0


def _print_summary(report: dict) -> None:
    meta = report["meta"]
    quality = report["quality"]
    cost = report["cost"]
    print("\n=== run configuration ===")
    docs_param = (
        meta.get("techqa_docs")
        or meta.get("qasper_papers")
        or meta.get("cuad_contracts")
        or "-"
    )
    print(
        f"dataset: {meta['dataset']} (requested docs: {docs_param}) | "
        f"indexed docs: {cost['flat']['num_documents']} | "
        f"queries: {meta['num_queries']}"
    )
    print(
        f"embedder: {meta['embedding_model']} | reranker: {meta['reranker']} | "
        f"rerank requested: {meta['rerank_requested']}"
    )
    print(
        f"indexing: {meta['indexing']} | modes: {','.join(meta['modes'])} | "
        f"k: {','.join(str(k) for k in meta['k_list'])} | "
        f"repeats: {meta['repeats']} | seed: {meta['seed']} | "
        f"section-window: {meta['section_window']}"
    )
    flags = (
        f"contextual: {meta['contextual']} | "
        f"with-summary: {meta['with_summary']} | "
        f"with-questions: {meta['with_questions']} | "
        f"with-questions-chunk: {meta['with_questions_chunk']} | "
        f"with-questions-merged: {meta['with_questions_merged']}"
    )
    print(flags)
    print(
        f"skip-ingest: {meta['skip_ingest']} | "
        f"keep-collections: {meta['keep_collections']} | "
        f"service: {meta['service_url']} | out: {meta['out_dir']}"
    )
    print("\n=== eval summary ===")
    print(
        f"queries: {report['query_set']['by_tier']} (total {report['query_set']['n_total']})"
    )
    if cost["memory_overhead_pct"] is not None:
        print(
            f"documents: flat {cost['flat']['num_documents']} / "
            f"tree {cost['tree']['num_documents']} "
            f"(overhead {cost['memory_overhead_pct']}%)"
        )
    else:
        print(f"documents: flat {cost['flat']['num_documents']} (tree not built)")
    for tier in ("chunk", "golden", "section", "qasper", "cuad", "techqa"):
        tier_quality = quality.get(tier)
        if not tier_quality:
            continue
        for mode, per_k in tier_quality.items():
            for k_str, metrics in sorted(per_k.items()):
                interesting = {
                    name: value for name, value in metrics.items() if value is not None
                }
                print(f"{tier:7s} {mode:13s} k={k_str}: {interesting}")
    print(
        "latency p50 (s): "
        + ", ".join(
            f"{mode}={stats['p50_seconds']:.3f}"
            for mode, stats in report["latency"].items()
            if stats["p50_seconds"] is not None
        )
    )
