# Runbook: lanciare le run da terminale

Flusso per gestire indexing, valutazioni e probe del benchmark TechQA senza
passare dalla modalità agent. Riferimento completo dei flag: `eval/README.md`.

## 1. Prerequisiti (una volta per sessione di lavoro)

```bash
# servizio hybrid-search + Typesense
docker compose -f hybrid-search/docker-compose.dev.yaml up -d

# shell con le variabili del servizio (OPENROUTER_APIKEY ecc.)
cd hybrid-search-sdk
set -a && . ../hybrid-search/.env && set +a
```

Verifica rapida che il servizio risponda:

```bash
curl -fsS -o /dev/null -H "x-typesense-api-key: test" http://localhost:8002/api-key && echo ok
```

## 2. Regole fisse (AGENTS.md di hybrid-search-sdk)

- sempre `--indexing flat`, mai `tree` o `both` (già fissato negli script);
- concorrenze ai default: `INGEST_CONCURRENCY=4`, `QUERY_CONCURRENCY=8`,
  non impostarle mai a 1;
- **mai run eval/probe in parallelo**: i rate limit OpenRouter sono condivisi
  e le latenze si gonfiano (p50 50–53 s osservati sotto parallelismo);
- prima di una run lunga, verificare che non ci siano eval attivi:

```bash
ps aux | grep "python -m eval" | grep -v grep
```

## 3. Run di indexing (ingest + valutazione)

Ogni run crea collezioni con prefisso `eval_`, indicizza, esegue le ricerche
di valutazione e scrive `collections.json`, `queries.json`, `report.json`,
`report.md` nella `--out`. Con `--keep-collections` la collezione resta nel
Typesense a fine run.

```bash
cd hybrid-search-sdk

# A) techqa-idx-sum: 50 doc TechQA, embedding remote, 1 summary LLM per doc
#    (~15 min; collezione lasciata attiva)
scripts/run_techqa_idx.sh

# B) techqa-idx-hyde-chunk: 550 doc (default CLI), embedding builtin,
#    synthetic questions per chunk / inverse-HyDE
#    (~2–3,5 h, dominata dalla generazione LLM delle domande; stampa
#    collections.json a fine run)
scripts/run_techqa_idx_hyde_chunk.sh
```

Override senza modificare gli script (gli extra args finiscono dopo i default
e quindi vincono):

```bash
scripts/run_techqa_idx.sh --techqa-docs 100 --out out/techqa-idx-sum-100
SERVICE_URL=http://localhost:8002 API_KEY=test scripts/run_techqa_idx_hyde_chunk.sh
```

Per run lunghe, lanciare in background e tenere il log:

```bash
nohup scripts/run_techqa_idx_hyde_chunk.sh > /tmp/kilo/run_hyde.log 2>&1 &
tail -f /tmp/kilo/run_hyde.log
```

## 4. Monitorare una run in corso

```bash
# avanzamento ingest / bulk index: conteggio entry della collezione
curl -s -H "x-typesense-api-key: test" \
  "http://localhost:8002/collections/eval_flat_<ts>" | jq .num_documents

# elenco collezioni eval presenti
curl -s -H "x-typesense-api-key: test" http://localhost:8002/collections \
  | jq -r '.[] | select(.name | startswith("eval_")) | "\(.name) \(.num_documents)"'
```

Segnali di fase: il conteggio cresce durante ingest/generazione; a fine run
compaiono `collections.json` e `report.json` nella `--out`. Se l'output è
piped (`| tail`, `| tee` con buffer), i log si vedono solo a fine processo:
preferire `nohup ... > log 2>&1 &` o un terminale dedicato.

## 5. Riuso di una collezione esistente (senza re-ingest)

```bash
python -m eval --dataset techqa --indexing flat \
  --skip-ingest --flat-coll eval_flat_<ts> \
  --queries-file out/<run>/queries.json \
  --out out/rerun/ --keep-collections
```

## 6. Probe multi-collection (solo ricerche, nessun ingest)

```bash
cd hybrid-search-sdk
set -a && . ../hybrid-search/.env && set +a

# smoke obbligatorio prima del run completo (20 query per braccio, check
# su gold/chiavi/distrattore): se fallisce, fermarsi e riportare l'errore
python multi_collection_probe.py --smoke

# run completo (~1000 ricerche remote, ~1–2 h con p50 30–50 s)
python multi_collection_probe.py

# variante con distrattore stesso-dominio (quasi-duplicati reali)
python multi_collection_probe.py --distractor same-domain
```

Risultati: `out/multi-collection-probe/results.json` (metriche per braccio/k,
n, quote distrattore). Lo script non tocca collection né codice di `eval/`.

## 7. Fine run e cleanup

- i nomi delle collezioni create sono in `out/<run>/collections.json`;
- i due script lasciano le collezioni attive (`--keep-collections`): per
  rilanciare ricerche/report riusarle usare il flusso al punto 5;
- rimozione manuale di una collezione eval (solo quelle con prefisso `eval_`):

```bash
curl -s -X DELETE -H "x-typesense-api-key: test" \
  "http://localhost:8002/collections-delete/eval_flat_<ts>"
```
