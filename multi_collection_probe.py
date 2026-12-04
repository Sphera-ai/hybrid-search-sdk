#!/usr/bin/env python3
"""Probe multi-collection su TechQA: fan-out su 2 collection + fusione RRF.

Misura l'effetto delle note contestuali prependute ai chunk confrontando due
bracci che condividono lo stesso distrattore (quindi la stessa diluizione da
fusione RRF):
  multi-ctx   = [techqa200-ctx-sum, cuadnat-c50-sum]
  multi-noctx = [techqa200-sum,     cuadnat-c50-sum]

Delta multi-ctx - multi-noctx = effetto delle note contestuali.

Due varianti di fusione calcolate sulle stesse ricerche:
  pure             = RRF puro: score(key) += 1/(60+pos) per ogni lista
  service_weighted = replica del meccanismo del servizio (search/metrics.py):
                     final = w_c / (60 + rank_c), con w_c =
                     1 + exp(-alpha * avg(vector_distance della collection)),
                     alpha=2.0, w in (1.0, 2.0]; la media usa gli hit che
                     espongono vector_distance (proxy della media vettoriale
                     che il servizio calcola sui soli hit della vector search)

Solo ricerche: nessun ingest, nessuna modifica a collection, report o codice
di eval/ e hybridsearch/. Le query hanno gold a livello di chiave canonica
(eval.corpus.canonical_key(file_id, text)); le metriche (eval.metrics) sono
calcolate sul ranking fuso.

Uso:
  python multi_collection_probe.py --smoke          # 20 query, check preliminari
  python multi_collection_probe.py                  # run completo (~1000 ricerche)
  python multi_collection_probe.py --limit 20       # run ridotta
  python multi_collection_probe.py --distractor same-domain   # variante techqa100-ctx
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# hard cap per richiesta: l'SDK non imposta timeout e una connessione
# keep-alive mezza-morta bloccherebbe il worker in recv() per sempre
# (accaduto in run lunghe); i retry dello script gestiscono il fallimento
socket.setdefaulttimeout(180)

from eval.corpus import canonical_key
from eval.metrics import hit_at_k, ndcg_at_k, precision_at_k, reciprocal_rank
from hybridsearch import HybridSearch

logger = logging.getLogger("multi-collection-probe")

K_LIST = [2, 3, 5, 8]
NUM_RESULTS = 25
RRF_K = 60
SMOKE_LIMIT = 20
# replica di ScoreMetrics.alpha del servizio (search/metrics.py)
SERVICE_WEIGHT_ALPHA = 2.0

COLL_CTX = "eval_flat_20261125-170803"  # techqa200-ctx-sum (con note contestuali)
COLL_NOCTX = "eval_flat_20261125-163018"  # techqa200-sum (senza note)
COLL_DISTRACTOR_CUAD = "eval_flat_20261123-171621"  # cuadnat-c50-sum
COLL_DISTRACTOR_TECHQA = "eval_flat_20261125-160015"  # techqa100-ctx-sum

QUERIES_CTX = Path("out/techqa200-ctx-sum/queries.json")
QUERIES_NOCTX = Path("out/techqa200-sum/queries.json")

DEFAULT_OUT = Path("out/multi-collection-probe")

# reference single-collection già note (stessa valutazione a livello chunk),
# per il confronto nel report finale
REFERENCE_SINGLE = {
    "techqa200-sum (single)": {"hit": {2: 0.788, 3: 0.840, 5: 0.876, 8: 0.888}, "p": {5: 0.386}},
    "techqa200-ctx-sum (single)": {"hit": {2: 0.810, 3: 0.873, 5: 0.921, 8: 0.925}, "p": {5: 0.440}},
}


def build_arms(distractor: str) -> dict[str, dict]:
    return {
        "multi-ctx": {
            "collections": [COLL_CTX, distractor],
            "queries": QUERIES_CTX,
            "techqa_collection": COLL_CTX,
        },
        "multi-noctx": {
            "collections": [COLL_NOCTX, distractor],
            "queries": QUERIES_NOCTX,
            "techqa_collection": COLL_NOCTX,
        },
    }


def load_queries(path: Path) -> list[dict]:
    queries = json.loads(path.read_text(encoding="utf-8"))
    for query in queries:
        for field in ("query_id", "query", "relevant_child_keys"):
            if field not in query:
                raise SystemExit(f"{path}: entry senza campo {field}: {query}")
        if query.get("tier") != "techqa":
            raise SystemExit(f"{path}: tier inatteso {query.get('tier')!r} per {query['query_id']}")
    return queries


def _list_collections(hs: HybridSearch) -> list[dict]:
    """Elenco collection dal servizio (usato per validare --distractor-coll)."""
    response = hs.get_all_collections()
    return response if isinstance(response, list) else response.get("collections", [])


class ProgressReporter:
    """Progress bar thread-safe su stderr.

    In un TTY aggiorna una sola riga con \\r; su output non interattivo (log
    pipe) stampa una riga di stato ogni `log_every` completamenti.
    """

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
                "%s: %d/%d ricerche (%.1f/s, eta %.0f min, %.0f s trascorsi)",
                self.label,
                self.done,
                self.total,
                rate,
                eta / 60,
                elapsed,
            )

    def summary(self) -> str:
        elapsed = time.perf_counter() - self.start
        return f"{self.done} ricerche in {elapsed:.0f} s ({self.done / max(elapsed, 1e-9):.1f}/s)"


def search_collection(
    hs: HybridSearch, collection: str, query_text: str, query_id: str
) -> tuple[list[str], dict[str, set[str]], dict[str, float | None]]:
    """Una ricerca su una collection: chiavi canoniche in ordine + origine.

    Ritorna (keys, origins, distances) con origins[key] = {collection} e
    distances[key] = vector_distance dell'hit quando presente (solo gli hit
    della parte vettoriale la espongono). Gli hit senza file_id o text
    vengono saltati e loggati.
    """
    response = hs.hybrid_search(
        collection,
        query=query_text,
        num_results=NUM_RESULTS,
        ft_search_field="text",
    )
    # l'SDK ritorna la lista di hit [{"document": {...}}, ...] (l'eventuale
    # busta {"hits": [...]} e' la forma HTTP grezza: gestisco entrambe)
    hits = response if isinstance(response, list) else (response or {}).get("hits") or []
    keys: list[str] = []
    origins: dict[str, set[str]] = {}
    distances: dict[str, float | None] = {}
    for hit in hits:
        document = (hit or {}).get("document") or {}
        file_id = document.get("file_id")
        text = document.get("text")
        if not file_id or not text:
            logger.warning(
                "query %s: hit senza file_id/text saltato in %s", query_id, collection
            )
            continue
        key = canonical_key(file_id, text)
        keys.append(key)
        origins.setdefault(key, set()).add(collection)
        if key not in distances:
            distances[key] = hit.get("vector_distance")
    return keys, origins, distances


def search_with_retry(
    hs: HybridSearch, collection: str, query_text: str, query_id: str, retries: int = 2
) -> tuple[list[str], dict[str, set[str]], dict[str, float | None]]:
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return search_collection(hs, collection, query_text, query_id)
        except Exception as exc:  # transient provider errors: retry, then give up
            last_error = exc
            if attempt < retries:
                time.sleep(5 * (attempt + 1))
    logger.error(
        "query %s: ricerca su %s fallita dopo %d tentativi: %s",
        query_id,
        collection,
        retries + 1,
        last_error,
    )
    return [], {}, {}


def rrf_fuse(
    lists: list[tuple[list[str], dict[str, set[str]]]],
) -> tuple[list[str], dict[str, set[str]]]:
    """RRF puro: score(key) += 1/(RRF_K + pos), pos parte da 1.

    Ritorna (ranked, origins): ranked ordinato per score desc (tie-break
    deterministico sulla chiave), origins[key] = collection di provenienza.
    """
    scores: dict[str, float] = {}
    origins: dict[str, set[str]] = {}
    for keys, list_origins in lists:
        for position, key in enumerate(keys, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + position)
            origins.setdefault(key, set()).update(list_origins.get(key, ()))
    ranked = sorted(scores, key=lambda key: (-scores[key], key))
    return ranked, origins


def service_weighted_merge(
    lists: list[tuple[str, list[str], dict[str, set[str]], dict[str, float | None]]],
) -> tuple[list[str], dict[str, set[str]]]:
    """Replica della fusione multi-collection del servizio (search/metrics.py).

    Per ogni collection: peso w_c = 1 + exp(-alpha * avg_distance) in
    (1.0, 2.0] calcolato sulla media delle vector_distance dei suoi hit
    (quando nessun hit la esporta, w_c = 1.0); ogni hit ottiene
    final_score = w_c / (RRF_K + rank_nella_sua_collection) e il ranking
    globale e' il sort di questi punteggi. Diversamente dall'RRF puro non
    c'e' somma tra liste: conta il posto nella propria collection, scalato
    dal peso.
    """
    entries: list[tuple[float, str]] = []
    origins: dict[str, set[str]] = {}
    for collection, keys, list_origins, distances in lists:
        known = [d for d in distances.values() if d is not None]
        avg_distance = sum(known) / len(known) if known else None
        weight = (
            1.0 + math.exp(-SERVICE_WEIGHT_ALPHA * avg_distance)
            if avg_distance is not None
            else 1.0
        )
        for position, key in enumerate(keys, start=1):
            entries.append((weight / (RRF_K + position), key))
            origins.setdefault(key, set()).update(list_origins.get(key, ()))
    entries.sort(key=lambda item: (-item[0], item[1]))
    ranked = [key for _, key in entries]
    return ranked, origins


def evaluate_query(
    ranked: list[str], origins: dict[str, set[str]], relevant: set[str], distractor: str
) -> dict:
    """Metriche sul ranking fuso + quota distrattore nel top-k."""
    metrics = {
        k: {
            "hit": float(hit_at_k(ranked, relevant, k)),
            "mrr": reciprocal_rank(ranked, relevant, k),
            "ndcg": ndcg_at_k(ranked, relevant, k),
            "p": precision_at_k(ranked, relevant, k),
        }
        for k in K_LIST
    }
    dilution = {
        k: (
            sum(
                1
                for key in ranked[:k]
                if distractor in origins.get(key, set())
            )
            / k
        )
        for k in K_LIST
    }
    return {"metrics": metrics, "distractor_share": dilution}


def aggregate_evals(
    evals: list[dict], skipped: int, search_errors: int
) -> dict:
    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    aggregate: dict = {"n": len(evals), "skipped_no_gold": skipped, "search_errors": search_errors}
    for k in K_LIST:
        aggregate[k] = {
            "hit": mean([item["metrics"][k]["hit"] for item in evals]),
            "mrr": mean([item["metrics"][k]["mrr"] for item in evals]),
            "ndcg": mean([item["metrics"][k]["ndcg"] for item in evals]),
            "p": mean([item["metrics"][k]["p"] for item in evals]),
            "distractor_share": mean([item["distractor_share"][k] for item in evals]),
        }
    return aggregate


def run_arm(
    hs: HybridSearch,
    arm_name: str,
    collections: list[str],
    queries: list[dict],
    distractor: str,
) -> dict:
    """Ricerche concorrenti per un braccio, fusione per query, aggregate.

    Ritorna {"aggregate": {"pure": ..., "service_weighted": ...},
             "per_query": {"pure": ..., "service_weighted": ...}}.
    """
    tasks = [
        (query, collection)
        for query in queries
        for collection in collections
    ]
    logger.info(
        "[%s] %d query x %d collection = %d ricerche",
        arm_name,
        len(queries),
        len(collections),
        len(tasks),
    )
    progress = ProgressReporter(len(tasks), f"[{arm_name}]")
    results: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(
                search_with_retry, hs, collection, query["query"], query["query_id"]
            ): (query, collection)
            for query, collection in tasks
        }
        for future in as_completed(futures):
            query, collection = futures[future]
            keys, origins, distances = future.result()
            results.setdefault(query["query_id"], {"lists": []})["lists"].append(
                (collection, keys, origins, distances)
            )
            progress.advance()

    valid: list[dict] = []
    skipped = 0
    search_errors = 0
    per_query: dict[str, dict] = {}

    # check (b)/(c) sugli stessi dati raccolti (costo zero): formato chiavi
    # allineato alle gold e distrattore disgiunto dalle gold. Il check (a)
    # (gold non vuoto) resta di competenza dello smoke: nel run completo le
    # query senza gold sono skippate di proposito.
    gold_by_query = {q["query_id"]: set(q["relevant_child_keys"]) for q in queries}
    gold_all = set().union(*gold_by_query.values()) if gold_by_query else set()
    distractor_keys = {
        key
        for qid, entry in results.items()
        for coll, keys, _origins, _distances in entry["lists"]
        if coll == distractor
        for key in keys
    }
    overlap = distractor_keys & gold_all
    if overlap:
        raise SystemExit(
            f"[{arm_name}] FAIL: chiavi del distrattore tra le gold: {sorted(overlap)[:5]}"
        )
    if not any(
        key in gold_by_query.get(qid, set())
        for qid, entry in results.items()
        for coll, keys, _origins, _distances in entry["lists"]
        if coll != distractor
        for key in keys
    ):
        raise SystemExit(
            f"[{arm_name}] FAIL: nessun hit matcha le gold: formato chiavi "
            "o gold non allineati"
        )

    for query in queries:
        gold = set(query["relevant_child_keys"])
        if not gold:
            skipped += 1
            continue
        entry = results[query["query_id"]]
        if any(not keys for _, keys, _, _ in entry["lists"]):
            # una lista vuota (errore dopo i retry) invalida la fusione
            search_errors += 1
            continue
        ranked_pure, origins_pure = rrf_fuse(
            [(keys, origins) for _, keys, origins, _ in entry["lists"]]
        )
        ranked_weighted, origins_weighted = service_weighted_merge(entry["lists"])
        per_query[query["query_id"]] = {
            "pure": evaluate_query(ranked_pure, origins_pure, gold, distractor),
            "service_weighted": evaluate_query(
                ranked_weighted, origins_weighted, gold, distractor
            ),
        }

    evals_pure = [item["pure"] for item in per_query.values()]
    evals_weighted = [item["service_weighted"] for item in per_query.values()]
    logger.info(
        "[%s] completato: n=%d, skipped=%d, errori=%d, %s",
        arm_name,
        len(evals_pure),
        skipped,
        search_errors,
        progress.summary(),
    )
    return {
        "aggregate": {
            "pure": aggregate_evals(evals_pure, skipped, search_errors),
            "service_weighted": aggregate_evals(evals_weighted, skipped, search_errors),
        },
        "per_query": per_query,
    }


def smoke_checks(arm_name: str, queries: list[dict], per_query: list[dict], distractor: str) -> None:
    """Check preliminari del smoke per un braccio: alza SystemExit al fallimento.

    per_query: una entry per query con {gold, lists: [(collection, keys, ...)]}.
    """
    # (a) ogni query del campione ha gold non vuoto
    empty = [q["query_id"] for q in queries if not q.get("relevant_child_keys")]
    if empty:
        raise SystemExit(
            f"SMOKE FAIL ({arm_name}): query senza gold nel campione: {empty}"
        )

    gold_all: set[str] = set()
    distractor_keys: set[str] = set()
    for item in per_query:
        gold_all |= set(item["gold"])
        for collection, keys, *_rest in item["lists"]:
            if collection == distractor:
                distractor_keys |= set(keys)

    # (b) le chiavi degli hit hanno il formato delle gold e matchano almeno una
    gold_hit = any(
        key in item["gold"]
        for item in per_query
        for _, keys, *_rest in item["lists"]
        for key in keys
    )
    if not gold_hit:
        raise SystemExit(
            f"SMOKE FAIL ({arm_name}): nessun hit matcha le gold nel braccio: "
            "formato chiavi o gold non allineati"
        )

    # (c) nessuna chiave del distrattore compare tra le gold
    overlap = distractor_keys & gold_all
    if overlap:
        raise SystemExit(
            f"SMOKE FAIL ({arm_name}): chiavi del distrattore tra le gold: {sorted(overlap)[:5]}"
        )
    logger.info("[%s] smoke check ok (gold hit trovati, distrattore disgiunto)", arm_name)


def run_smoke(hs: HybridSearch, arms: dict[str, dict]) -> None:
    """Ricerche su SMOKE_LIMIT query per braccio + check (a) (b) (c)."""
    for arm_name, spec in arms.items():
        queries = spec["queries_sample"]
        distractor = spec["collections"][1]
        tasks = [(query, collection) for query in queries for collection in spec["collections"]]
        progress = ProgressReporter(len(tasks), f"[smoke {arm_name}]")
        per_query: dict[str, dict] = {
            query["query_id"]: {"gold": set(query["relevant_child_keys"]), "lists": []}
            for query in queries
        }
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {
                pool.submit(
                    search_with_retry, hs, collection, query["query"], query["query_id"]
                ): (query, collection)
                for query, collection in tasks
            }
            for future in as_completed(futures):
                query, collection = futures[future]
                keys, origins, distances = future.result()
                per_query[query["query_id"]]["lists"].append((collection, keys, origins, distances))
                progress.advance()
        smoke_checks(arm_name, queries, list(per_query.values()), distractor)


def _variant_table(results: dict[str, dict], variant: str) -> None:
    print(f"\n--- variante: {variant} (colonne: noctx / ctx / delta(ctx-noctx)) ---")
    header = (
        f"{'k':>2} | {'Hit':>17} | {'MRR':>17} | {'nDCG':>17} | {'P':>17} | {'quota distrattore':>17}"
    )
    print(header)
    print("-" * len(header))
    for k in K_LIST:
        row = []
        for metric in ("hit", "mrr", "ndcg", "p"):
            noctx = results["multi-noctx"]["aggregate"][variant][k][metric]
            ctx = results["multi-ctx"]["aggregate"][variant][k][metric]
            delta = (ctx - noctx) if (ctx is not None and noctx is not None) else None
            row.append(f"{noctx:.3f} / {ctx:.3f} / {delta:+.3f}")
        share_noctx = results["multi-noctx"]["aggregate"][variant][k]["distractor_share"]
        share_ctx = results["multi-ctx"]["aggregate"][variant][k]["distractor_share"]
        row.append(f"{share_noctx:.3f} / {share_ctx:.3f}")
        print(f"{k:>2} | " + " | ".join(row))


def print_report(results: dict[str, dict]) -> None:
    print("\n=== multi-collection probe (fan-out 2 collection) ===")
    for variant in ("pure", "service_weighted"):
        _variant_table(results, variant)
    print(
        f"\nn query: noctx {results['multi-noctx']['aggregate']['pure']['n']} "
        f"(skipped no-gold: {results['multi-noctx']['aggregate']['pure']['skipped_no_gold']}), "
        f"ctx {results['multi-ctx']['aggregate']['pure']['n']} "
        f"(skipped no-gold: {results['multi-ctx']['aggregate']['pure']['skipped_no_gold']})"
    )
    print("\nreference single-collection (valutazione equivalente alla variante pure):")
    for name, ref in REFERENCE_SINGLE.items():
        hits = ", ".join(f"hit@{k} {v:.3f}" for k, v in ref["hit"].items())
        print(f"  {name}: {hits}, P@5 {ref['p'][5]:.3f}")


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true", help=f"run preliminare su {SMOKE_LIMIT} query per braccio")
    parser.add_argument("--limit", type=int, default=None, help="limita le query per braccio (default: tutte)")
    parser.add_argument(
        "--distractor",
        choices=("cuad", "same-domain"),
        default="cuad",
        help="collection distrattore predefinita: cuad (e5, cross-model) oppure "
        "techqa100-ctx-sum (stesso dominio, quasi-duplicati)",
    )
    parser.add_argument(
        "--distractor-coll",
        type=str,
        default=None,
        help="collection distrattore a scelta (sovrascrive --distractor); "
        "deve esistere nel Typesense e usare lo stesso embedding model "
        "delle collection TechQA per una fusione service_weighted sensata",
    )
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    args = parser.parse_args()

    hs = HybridSearch(
        api_key="test",
        url="http://localhost",
        port=int(os.getenv("HYBRIDSEARCH_PORT", "8002")),
    )
    if not hs.check_api_key():
        raise SystemExit("servizio hybrid-search non raggiungibile o api key invalida")

    if args.distractor_coll:
        available = _list_collections(hs)
        if not any(c["name"] == args.distractor_coll for c in available):
            raise SystemExit(
                f"--distractor-coll {args.distractor_coll}: collection non trovata"
            )
        distractor = args.distractor_coll
    else:
        distractor = COLL_DISTRACTOR_CUAD if args.distractor == "cuad" else COLL_DISTRACTOR_TECHQA
    arms = build_arms(distractor)
    for spec in arms.values():
        queries = load_queries(spec["queries"])
        if args.smoke:
            queries = queries[:SMOKE_LIMIT]
        elif args.limit:
            queries = queries[: args.limit]
        spec["queries_sample"] = queries

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        run_smoke(hs, arms)
        print("SMOKE OK: check (a) (b) (c) superati, procedi con il run completo")
        return 0

    results = {
        arm: run_arm(hs, arm, spec["collections"], spec["queries_sample"], distractor)
        for arm, spec in arms.items()
    }
    print_report(results)

    payload = {
        "meta": {
            "arms": {
                arm: {"collections": spec["collections"], "queries": str(spec["queries"])}
                for arm, spec in arms.items()
            },
            "distractor": distractor,
            "num_results": NUM_RESULTS,
            "rrf_k": RRF_K,
            "k_list": K_LIST,
            "fusion_variants": {
                "pure": "RRF puro sommato tra le liste",
                "service_weighted": (
                    "replica del servizio: final = w_c/(60+rank_c), "
                    "w_c = 1+exp(-2.0*avg_vector_distance), w in (1,2]"
                ),
            },
            "reference_single_collection": REFERENCE_SINGLE,
        },
        "results": results,
    }
    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nrisultati salvati: {results_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
