#!/usr/bin/env python3
"""Probe multi-collection NATIVA: l'effetto delle note contestuali quando
il gold compete con una collection gemella stessa-dominio, stesso modello.

Il fan-out e' gestito dall'endpoint del servizio: una sola chiamata
hs.hybrid_search("<techqa_coll>,<sibling>", ...) per query — il servizio
pianifica il multi_search, fonde (RRF intra-collection per le remote, pesi
per collection da avg_vector_distance) e reranka il pool merged con bge-m3.
Gli hit tornano con document.collection_name: la diagnostica della
diluizione e' gratuita.

Lettura a tre vie per braccio (le entry summary si riconoscono lato client
dall'impronta zero pagine/frasi + prev/next vuoti, una per file_id):
  hit aggregato  = "qualcosa di giusto nel top-k" (summary incluse)
  answer-ready   = il CHUNK con la risposta nel top-k (summary escluse)
  doc-routed     = il primo giusto e' una summary (span-level: contiene
                   la risposta) e la variante file-level (la summary del
                   documento giusto nel top-k)

Bracci (la gemella e' la STESSA nei due: il delta isola l'effetto note):
  multi-ctx   = [eval_flat_20261125-170803 (note + summary), gemella]
  multi-noctx = [eval_flat_20261125-163018 (solo summary),    gemella]
Stesse query nei due bracci (intersezione per query_id).

Uso:
  python probe_sibling_competition.py --smoke   # 20 query + check (a)-(d)
  python probe_sibling_competition.py           # run completa
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from eval.corpus import canonical_key
from eval.metrics import hit_at_k, ndcg_at_k, precision_at_k, reciprocal_rank
from hybridsearch import HybridSearch

logger = logging.getLogger("sibling-competition")

K_LIST = [2, 3, 5, 8]
NUM_RESULTS = 10
SMOKE_LIMIT = 20

COLL_CTX = "eval_flat_20261125-170803"  # techqa200-ctx-sum
COLL_NOCTX = "eval_flat_20261125-163018"  # techqa200-sum
SIBLING_COLLECTIONS_JSON = Path("out/techqa-sib-201-300/collections.json")

QUERIES_CTX = Path("out/techqa200-ctx-sum/queries.json")
QUERIES_NOCTX = Path("out/techqa200-sum/queries.json")

DEFAULT_OUT = Path("out/sibling-competition")

# effetto note già noto in single-collection (delta multi-ctx - multi-noctx,
# in punti, lettura answer-ready = 0.059/0.053/0.041 a k=2/5/8), per il
# verdetto di amplificazione
SINGLE_REFERENCE_ANSWER_READY = {"2": 0.059, "5": 0.053, "8": 0.041}


class ProgressReporter:
    """Progress bar: una riga con \\r su TTY, log periodici su pipe."""

    def __init__(self, total: int, label: str, log_every: int = 25):
        self.total = total
        self.label = label
        self.log_every = log_every
        self.done = 0
        self.start = time.perf_counter()
        self._tty = sys.stderr.isatty()

    def advance(self) -> None:
        self.done += 1
        elapsed = time.perf_counter() - self.start
        rate = self.done / elapsed if elapsed > 0 else 0.0
        eta = (self.total - self.done) / rate if rate > 0 else 0.0
        if self._tty:
            sys.stderr.write(
                f"\r{self.label}: {self.done}/{self.total} "
                f"({rate:.1f}/s, eta {eta / 60:.0f} min)   "
            )
            if self.done == self.total:
                sys.stderr.write("\n")
            sys.stderr.flush()
        elif self.done % self.log_every == 0 or self.done == self.total:
            logger.info(
                "%s: %d/%d ricerche (%.1f/s, eta %.0f min)",
                self.label, self.done, self.total, rate, eta / 60,
            )

    def summary(self) -> str:
        elapsed = time.perf_counter() - self.start
        return f"{self.done} ricerche in {elapsed:.0f} s"


def load_sibling_collection() -> str:
    payload = json.loads(SIBLING_COLLECTIONS_JSON.read_text(encoding="utf-8"))
    name = payload.get("flat") or ""
    if not name:
        raise SystemExit(f"{SIBLING_COLLECTIONS_JSON}: collection flat mancante")
    return name


def load_queries(path: Path) -> dict[str, dict]:
    queries = json.loads(path.read_text(encoding="utf-8"))
    for query in queries:
        if query.get("tier") != "techqa":
            raise SystemExit(f"{path}: tier inatteso per {query.get('query_id')}")
    return {q["query_id"]: q for q in queries}


def intersect_queries(
    ctx_by_id: dict[str, dict], noctx_by_id: dict[str, dict]
) -> list[tuple[dict, dict]]:
    """Coppie appaiate (ctx, noctx) per query_id; verifica che la query sia
    identica nei due set."""
    pairs = []
    for query_id, ctx_q in ctx_by_id.items():
        noctx_q = noctx_by_id.get(query_id)
        if noctx_q is None:
            continue
        if ctx_q["query"] != noctx_q["query"]:
            raise SystemExit(
                f"query {query_id}: testi diversi tra i due set — non appaiabile"
            )
        pairs.append((ctx_q, noctx_q))
    if not pairs:
        raise SystemExit("intersezione per query_id vuota: niente da misurare")
    return pairs


def is_summary_document(document: dict) -> bool:
    """Impronta dell'entry-summary nel documento restituito dal servizio:
    pagine e frasi tutti a zero e nessun collegamento nella catena
    prev/next (verificata: esattamente una per file_id)."""
    return (
        document.get("start_page") == 0
        and document.get("end_page") == 0
        and document.get("start_sentence") == 0
        and document.get("end_sentence") == 0
        and not document.get("prev_chunk")
        and not document.get("next_chunk")
    )


def search_native_multi(
    hs: HybridSearch,
    collection_list: str,
    query_text: str,
    query_id: str,
    retries: int = 2,
) -> list[tuple[str, str, bool, str]]:
    """Ricerca multi-collection nativa (il servizio fa fan-out, fusione e
    rerank). Ritorna [(key, collection_name, is_summary, file_id)] in
    ordine di ranking."""
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = hs.hybrid_search(
                collection_list,
                query=query_text,
                num_results=NUM_RESULTS,
                ft_search_field="text",
            )
            hits = (
                response
                if isinstance(response, list)
                else (response or {}).get("hits") or []
            )
            ranked = []
            for hit in hits:
                document = (hit or {}).get("document") or {}
                file_id = document.get("file_id")
                text = document.get("text")
                collection_name = document.get("collection_name")
                if not file_id or not text or not collection_name:
                    logger.warning(
                        "query %s: hit incompleto (file_id/text/collection_name) saltato",
                        query_id,
                    )
                    continue
                ranked.append(
                    (
                        canonical_key(file_id, text),
                        collection_name,
                        is_summary_document(document),
                        file_id,
                    )
                )
            return ranked
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(5 * (attempt + 1))
    logger.error(
        "query %s: ricerca multi-collection fallita dopo %d tentativi: %s",
        query_id,
        retries + 1,
        last_error,
    )
    return []


def evaluate_query(
    ranked: list[tuple[str, str, bool, str]],
    relevant: set[str],
    gold_file_id: str,
    sibling: str,
) -> dict:
    """Metriche a tre vie sul ranking nativo + quota gemella nel top-k."""
    keys = [key for key, _, _, _ in ranked]
    summary_flags = [is_summary for _, _, is_summary, _ in ranked]
    first_gold = next((i for i, key in enumerate(keys) if key in relevant), None)
    metrics = {
        k: {
            "hit": float(hit_at_k(keys, relevant, k)),
            "mrr": reciprocal_rank(keys, relevant, k),
            "ndcg": ndcg_at_k(keys, relevant, k),
            "p": precision_at_k(keys, relevant, k),
            # evidenza: il primo CHUNK-giusto (summary escluse) nel top-k
            "hit_answer_ready": float(
                any(
                    (not is_sum) and key in relevant
                    for key, _, is_sum, _ in ranked[:k]
                )
            ),
            # routing span-level: il primo giusto e' una summary (che quindi
            # contiene la risposta, avendo matchato lo span nel gold)
            "hit_doc_routed": float(
                first_gold is not None
                and first_gold < k
                and summary_flags[first_gold]
            ),
            # routing file-level: la summary del documento giusto nel top-k
            "hit_doc_routed_file": float(
                any(
                    is_sum and file_id == gold_file_id
                    for _, _, is_sum, file_id in ranked[:k]
                )
            ),
        }
        for k in K_LIST
    }
    dilution = {
        k: sum(1 for _, collection, _, _ in ranked[:k] if collection == sibling) / k
        for k in K_LIST
    }
    return {"metrics": metrics, "distractor_share": dilution, "ranked": ranked}


def aggregate(evals: list[dict], search_errors: int) -> dict:
    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    out: dict = {"n": len(evals), "search_errors": search_errors}
    for k in K_LIST:
        out[str(k)] = {
            metric: mean([e["metrics"][k][metric] for e in evals])
            for metric in (
                "hit",
                "mrr",
                "ndcg",
                "p",
                "hit_answer_ready",
                "hit_doc_routed",
                "hit_doc_routed_file",
            )
        }
        out[str(k)]["distractor_share"] = mean(
            [e["distractor_share"][k] for e in evals]
        )
    return out


def run_arm(
    hs: HybridSearch,
    arm_name: str,
    techqa_collection: str,
    sibling: str,
    queries: list[dict],
) -> dict:
    """Un braccio: una ricerca nativa per query (fan-out techqa+gemella)."""
    collection_list = f"{techqa_collection},{sibling}"
    logger.info(
        "[%s] %d query, fan-out su %s", arm_name, len(queries), collection_list
    )
    progress = ProgressReporter(len(queries), f"[{arm_name}]")
    per_query: dict[str, dict] = {}
    search_errors = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(
                search_native_multi, hs, collection_list, q["query"], q["query_id"]
            ): q
            for q in queries
        }
        for future in as_completed(futures):
            query = futures[future]
            ranked = future.result()
            if not ranked:
                search_errors += 1
                continue
            gold = set(query["relevant_child_keys"])
            if not gold:
                continue
            per_query[query["query_id"]] = evaluate_query(
                ranked, gold, query.get("file_id"), sibling
            )
            progress.advance()

    evals = list(per_query.values())
    logger.info(
        "[%s] completato: n=%d, errori=%d, %s",
        arm_name, len(evals), search_errors, progress.summary(),
    )
    return {"aggregate": aggregate(evals, search_errors), "per_query": per_query}


def run_checks(
    results: dict[str, dict],
    arms_queries: dict[str, list[dict]],
    sibling: str,
    smoke: bool,
) -> None:
    """Check (a)-(d) sui dati raccolti (costo zero): SystemExit al fallimento."""
    # (a) ogni query ha gold non vuoto
    if smoke:
        empty = [
            q["query_id"]
            for queries in arms_queries.values()
            for q in queries
            if not q.get("relevant_child_keys")
        ]
        if empty:
            raise SystemExit(f"SMOKE FAIL: query senza gold: {empty}")

    gold_all: set[str] = set()
    sibling_keys: set[str] = set()
    gold_hit_found = False
    for arm_name, arm_results in results.items():
        gold_by_id = {
            q["query_id"]: set(q["relevant_child_keys"])
            for q in arms_queries[arm_name]
        }
        for qid, item in arm_results["per_query"].items():
            gold = gold_by_id.get(qid, set())
            gold_all |= gold
            for key, collection, _is_sum, _fid in item["ranked"]:
                if collection == sibling:
                    sibling_keys.add(key)
                elif key in gold:
                    gold_hit_found = True

    # (b) hit con chiavi formato-gold presenti
    if not gold_hit_found:
        raise SystemExit(
            "SMOKE FAIL: nessun hit matcha le gold: formato chiavi o gold non allineati"
        )
    # (c) disgiunzione: nessuna chiave della gemella tra le gold
    if sibling_keys & gold_all:
        raise SystemExit(
            f"SMOKE FAIL: chiavi della gemella tra le gold: "
            f"{sorted(sibling_keys & gold_all)[:5]}"
        )
    # (d) la gemella contribuisce (solo nello smoke: quota > 0 da qualche parte)
    if smoke:
        max_share = max(
            item["distractor_share"][k]
            for arm_results in results.values()
            for item in arm_results["per_query"].values()
            for k in K_LIST
        )
        if max_share == 0.0:
            raise SystemExit(
                "SMOKE FAIL: la gemella non contribuisce nessun hit "
                "(distractor_share 0.0): distrattore inerte, test non interpretabile"
            )
        logger.info("quota gemella massima per query: %.3f", max_share)


def print_report(results: dict, collection_models: dict) -> None:
    print("\n=== sibling competition probe (fan-out nativo del servizio) ===")
    readings = (
        ("hit", "aggregato"),
        ("hit_answer_ready", "answer-ready (evidenza)"),
        ("hit_doc_routed", "doc-routed (span)"),
        ("hit_doc_routed_file", "doc-routed (file)"),
        ("mrr", "MRR"),
        ("ndcg", "nDCG"),
        ("p", "P"),
    )
    for k in K_LIST:
        print(f"\nk={k}:")
        for metric, label in readings:
            noctx = results["multi-noctx"]["aggregate"][str(k)][metric]
            ctx = results["multi-ctx"]["aggregate"][str(k)][metric]
            delta = (ctx - noctx) if (ctx is not None and noctx is not None) else None
            print(
                f"  {label:24s} {noctx:.3f} / {ctx:.3f} / {delta:+.3f}"
                if noctx is not None and ctx is not None
                else f"  {label:24s} - / - / -"
            )
        share_noctx = results["multi-noctx"]["aggregate"][str(k)]["distractor_share"]
        share_ctx = results["multi-ctx"]["aggregate"][str(k)]["distractor_share"]
        print(f"  {'quota gemella':24s} {share_noctx:.3f} / {share_ctx:.3f}")
    print(
        f"\nn query appaiate: {results['multi-ctx']['aggregate']['n']}"
        f" | modelli: {collection_models}"
    )
    print(
        "\nverdetto amplificazione (delta note answer-ready in punti, "
        "questo run vs single-collection):"
    )
    for k in K_LIST:
        noctx = results["multi-noctx"]["aggregate"][str(k)]["hit_answer_ready"]
        ctx = results["multi-ctx"]["aggregate"][str(k)]["hit_answer_ready"]
        ref = SINGLE_REFERENCE_ANSWER_READY.get(str(k))
        if noctx is None or ctx is None or ref is None:
            continue
        delta = ctx - noctx
        print(f"  answer-ready@{k}: multi {delta:+.3f} vs single {ref:+.3f} ({delta / ref:.2f}x)")


def write_markdown_report(
    results: dict, collection_models: dict, sibling: str, out_dir: Path
) -> Path:
    def fmt(value, digits=3):
        return "-" if value is None else f"{value:.{digits}f}"

    lines = [
        "# Sibling competition: effetto note sotto competizione stessa-dominio",
        "",
        f"- gemella: `{sibling}` (in entrambi i bracci, stessa per ctx e noctx)",
        f"- modelli: {collection_models}",
        f"- query appaiate: {results['multi-ctx']['aggregate']['n']}",
        "",
        "## Lettura a tre vie (noctx / ctx / delta)",
        "",
        "| k | lettura | noctx | ctx | delta |",
        "|---|---|---|---|---|",
    ]
    readings = (
        ("hit", "hit aggregato"),
        ("hit_answer_ready", "answer-ready (evidenza)"),
        ("hit_doc_routed", "doc-routed (span)"),
        ("hit_doc_routed_file", "doc-routed (file)"),
        ("mrr", "MRR"),
        ("ndcg", "nDCG"),
        ("p", "P"),
    )
    for k in K_LIST:
        for metric, label in readings:
            a = results["multi-noctx"]["aggregate"][str(k)][metric]
            c = results["multi-ctx"]["aggregate"][str(k)][metric]
            if a is None or c is None:
                lines.append(f"| {k} | {label} | - | - | - |")
                continue
            lines.append(f"| {k} | {label} | {fmt(a)} | {fmt(c)} | {fmt(c - a, 3)} |")
        a = results["multi-noctx"]["aggregate"][str(k)]["distractor_share"]
        c = results["multi-ctx"]["aggregate"][str(k)]["distractor_share"]
        lines.append(f"| {k} | quota gemella | {fmt(a)} | {fmt(c)} | - |")

    lines += [
        "",
        "## Verdetto di amplificazione (delta note answer-ready in punti)",
        "",
        "| k | multi (questo run) | single (reference) |",
        "|---|---|---|",
    ]
    for k in K_LIST:
        a = results["multi-noctx"]["aggregate"][str(k)]["hit_answer_ready"]
        c = results["multi-ctx"]["aggregate"][str(k)]["hit_answer_ready"]
        ref = SINGLE_REFERENCE_ANSWER_READY.get(str(k))
        if a is None or c is None:
            lines.append(f"| {k} | - | {fmt(ref, 3)} |")
            continue
        delta = c - a
        ratio = f" ({delta / ref:.2f}x)" if ref else ""
        lines.append(f"| {k} | {delta:+.3f}{ratio} | {fmt(ref, 3)} |")
    lines += [
        "",
        "Nota: la gemella e' la stessa nei due bracci; il delta isola l'effetto",
        "delle note contestuali sotto competizione stessa-dominio (stesso modello",
        "di embedding, chunking identico). Le summary sono identiche nei due",
        "bracci: il delta doc-routed isola l'effetto note sul ranking.",
    ]
    md_path = out_dir / "report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--smoke", action="store_true",
        help=f"run preliminare su {SMOKE_LIMIT} query per braccio",
    )
    parser.add_argument("--limit", type=int, default=None, help="limita le query per braccio")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    args = parser.parse_args()

    sibling = load_sibling_collection()
    ctx_by_id = load_queries(QUERIES_CTX)
    noctx_by_id = load_queries(QUERIES_NOCTX)
    pairs = intersect_queries(ctx_by_id, noctx_by_id)
    if args.smoke:
        pairs = pairs[:SMOKE_LIMIT]
    elif args.limit:
        pairs = pairs[: args.limit]
    logger.info(
        "query appaiate: %d (ctx %d, noctx %d, gemella %s)",
        len(pairs), len(ctx_by_id), len(noctx_by_id), sibling,
    )

    hs = HybridSearch(
        api_key="test",
        url="http://localhost",
        port=int(os.getenv("HYBRIDSEARCH_PORT", "8002")),
    )
    if not hs.check_api_key():
        raise SystemExit("servizio hybrid-search non raggiungibile o api key invalida")

    # meta: embedding model per ogni collection coinvolta
    collection_models = {}
    for name in (COLL_CTX, COLL_NOCTX, sibling):
        info = hs.get_collection(name) or {}
        collection_models[name] = (info.get("metadata") or {}).get(
            "embedding_model", "(sconosciuto)"
        )
    logger.info("modelli embedding: %s", collection_models)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    arms_queries = {
        "multi-ctx": [ctx_q for ctx_q, _ in pairs],
        "multi-noctx": [noctx_q for _, noctx_q in pairs],
    }
    results = {}
    for arm_name, queries in arms_queries.items():
        techqa_collection = COLL_CTX if arm_name == "multi-ctx" else COLL_NOCTX
        results[arm_name] = run_arm(
            hs, arm_name, techqa_collection, sibling, queries
        )

    run_checks(results, arms_queries, sibling, smoke=args.smoke)

    if args.smoke:
        print("SMOKE OK: check (a)-(d) superati, procedi con il run completo")
        return 0

    print_report(results, collection_models)
    payload = {
        "meta": {
            "sibling_collection": sibling,
            "collections": {
                "multi-ctx": [COLL_CTX, sibling],
                "multi-noctx": [COLL_NOCTX, sibling],
            },
            "embedding_models": collection_models,
            "num_results": NUM_RESULTS,
            "k_list": K_LIST,
            "n_queries_paired": results["multi-ctx"]["aggregate"]["n"],
            "single_collection_reference_answer_ready": SINGLE_REFERENCE_ANSWER_READY,
        },
        "results": results,
    }
    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path = write_markdown_report(results, collection_models, sibling, out_dir)
    print(f"\nrisultati salvati: {results_path} e {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
