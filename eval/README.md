# Retrieval eval: chunk tree vs flat

Benchmark ripetibile che confronta la qualità e il costo del retrieval tra
ingest `build_tree=False` (flat) e `build_tree=True` (chunk tree) sullo stesso
corpus, usando solo SDK ed endpoint esistenti del servizio hybrid-search.

Il package vive fuori da `src/` (mai nel wheel) e non contiene file `test_*`,
quindi `pytest tests/` non esegue mai il benchmark.

## Uso

```bash
# prerequisito
docker compose -f ../hybrid-search/docker-compose.dev.yaml up   # servizio :8002, api key "test"
pip install -e .[dev]

# run completa di default (builtin, corpus 5 doc demo, K=3, k=2,3,5, seed 42)
python -m eval --out out/

# modello remoto (OPENROUTER_APIKEY nel .env del servizio) + confronto tempi ingest
python -m eval --embedding remote --out out/remote/

# smoke rapido su un solo documento
python -m eval --corpus test_basket --queries 8 --k 2 --out out/smoke/

# riesecuzione senza re-ingest: riusa collezioni di una run precedente
python -m eval --skip-ingest --flat-coll eval_flat_XXX --tree-coll eval_tree_XXX \
  --queries-file out/<run>/queries.json --out out/rerun/ --keep-collections

# dataset Qasper: 20 paper del dev split (smoke), poi run completa (default 150)
python -m eval --dataset qasper --qasper-papers 20 --out out/qasper-smoke/
python -m eval --dataset qasper --out out/qasper/

# dataset CUAD: 10 contratti (smoke), poi run completa (default 100)
python -m eval --dataset cuad --cuad-contracts 10 --out out/cuad-smoke/
python -m eval --dataset cuad --out out/cuad/

# verifica stabilità: riesegue e confronta le sezioni qualità (exit 1 se divergono)
python -m eval --check out/<run>/report.json --out out/check/
```

Nota: `--service-url` accetta anche host+porta (`http://localhost:8002`); senza
porta esplicita viene usata la 8002. L'export Typesense richiede
`--typesense-url` (default `http://localhost:8108`).

## Cosa misura

- **Qualità** (per k ∈ `--k`): Hit@k, MRR, nDCG@k sul tier *chunk* (la query è
  una frase del chunk: rilevante il chunk esatto), Hit@k/MRR sul tier *golden*
  (query a mano, rilevanza a livello di file), P@k/nDCG@k/SectionCoverage@k sul
  tier *section* (query dalla sezione: rilevanti tutti i figli), più
  SectionHitExpansion (solo tree-chunk, child→parent) e SectionHitDirect (solo
  tree-section). Sui dataset Qasper e CUAD si aggiunge il tier di evidenza
  (*qasper* / *cuad*, vedi sotto). JaccardOverlap@k confronta i top-k flat vs
  tree-chunk.
- **Latenza**: per ogni query × modalità × repeat, `perf_counter` lato client;
  mediana per query, poi p50/p95/mean. In modalità remote il servizio cache-izza
  gli embedding delle query (LRU 256) e reranka sempre: p50 = cache calda.
- **Costo**: documenti indicizzati e overhead% (tree vs flat), testi embeddati,
  caratteri/stima token ingest (remote), secondi di ingest.

## Chiavi canoniche

I chunk flat hanno id Typesense random, i figli tree id deterministici
(`{file_id}_c{i}`): il confronto usa la chiave canonica
`(file_id, sha1(text))` (`eval/corpus.py:canonical_key`). All'avvio le due
export vengono confrontate su queste chiavi; disallineanze vengono segnalate.

## Dataset Qasper (`--dataset qasper`)

Benchmark esterno su query reali: dev split pubblico di
[Qasper](https://allenai.org/data/qasper) (AllenAI) — **281 paper NLP in
inglese (id arXiv), 1005 domande di annotatori reali**, dominio
scientifico. Il tgz ufficiale v0.3 viene scaricato una sola volta in
`data/cache/qasper/` (verifica sha1); il campione di paper è seeded
(`--qasper-papers`, default 150, cap 281) e deterministico a parità di
seed.

- **Query set**: tutte le domande answerable dei paper campionati
  (`query_id = qasper-{paper_id}-{question_id}`); le unanswerable sono
  escluse di default, `--qasper-include-unanswerable` le tiene in
  `queries.json` (ma restano fuori dall'aggregazione: il gold vuoto
  renderebbe le metriche non interpretabili).
- **Rilevanza a livello di evidenza** (nDCG binario, unione sugli
  annotatori): catena `extractive_spans` → `highlighted_evidence` →
  `evidence` (testi di paragrafo), scartando i placeholder figura/tabella
  "FLOAT SELECTED". Un chunk è gold se lo span normalizzato
  (lowercase + whitespace collapse) è contenuto nel chunk oppure l'overlap
  a livello di token raggiunge **0.5** (span a cavallo di chunk). Una
  sezione è gold se contiene ≥1 chunk gold.
- **Metriche**: tier `qasper` — Hit/MRR/nDCG/P@k su gold chunk (modalità
  chunk), SectionCoverage/Expansion/Direct sui gold parents
  (tree-section: ranking diretto sui padri gold).
- **Fuori aggregazione, nel report**: domande senza gold (evidence che
  non matcha nessun chunk indicizzato, es. tabelle/formule) e
  unanswerable incluse — contate in "Qasper gold coverage"; distribuzione
  del primo rango utile per modalità e breakdown short/medium/long
  (terzili di chunk indicizzati per paper).
- **Limiti**: solo dev split (281 paper), inglese, dominio scientifico
  NLP; le stime coprono ~1.75 annotatori/domanda.
- `--corpus` non è compatibile con `--dataset qasper` (il corpus È il
  campione); `--queries` (numero) viene ignorato.
- **Stabilità `--check`**: su Qasper l'`--check` può segnalare divergenze
  di poche millesimi tra run identiche (stesso seed): a parità di
  punteggio l'ordine dei risultati dipende dal tie-break del motore
  (id Typesense random dei chunk flat; effetto massimo su `flat-sem`,
  ~2% delle query, trascurabile su tree-section). Il corpus demo resta
  stabile.

## Dataset CUAD (`--dataset cuad`)

Benchmark esterno su un dominio diverso (formulari legali): **CUAD v1**
([The Atticus Project](https://www.atticusprojectai.org/cuad), licenza MIT) —
**510 contratti aziendali inglesi da SEC filings, 41 tipi di clausola** con
annotazione a span. Il json ufficiale (~40 MB, mirror Hugging Face ufficiale)
viene scaricato una sola volta in `data/cache/cuad/` (verifica sha1); il
campione di contratti è seeded (`--cuad-contracts`, default 100, cap 510) e
deterministico a parità di seed. I contratti senza clausole presenti restano
nel corpus come distrattori.

- **Query set**: una query per tipo di clausola presente per contratto
  (`query_id = cuad-{contract_id}-{clause_idx}`), ~13 tipi presenti per
  contratto. La query è la **template pura** della domanda del tipo clausola
  ("Highlight the parts (if any) of this contract related to \"...\"…"),
  senza arricchimenti: fedeltà al benchmark pubblicato, zero curation — il
  boilerplate ripetuto è costante su tutti i candidati e non biasima il
  confronto flat vs tree. L'eventuale arricchimento è lavoro futuro.
- **Rilevanza a livello di evidenza** (nDCG binario): gli span annotati di
  ogni tipo clausola (unione ordinata delle occorrenze multiple; il parser
  raggruppa le voci per testo esatto della `question`, così tollera sia
  "una voce per tipo" sia "una voce per annotatore/occorrenza") mappati sui
  chunk: uno span normalizzato (lowercase + whitespace collapse) contenuto
  nel chunk, oppure overlap a livello di token ≥ **0.5** (span a cavallo di
  chunk). Una sezione è gold se contiene ≥1 chunk gold.
- **Clausole assenti** (annotazione "None", `is_impossible`): escluse di
  default; `--cuad-include-absent` le tiene in `queries.json` (ma restano
  fuori dall'aggregazione: il gold vuoto renderebbe le metriche non
  interpretabili).
- **Metriche**: tier `cuad` — Hit/MRR/nDCG/P@k su gold chunk (modalità
  chunk), SectionCoverage/Expansion/Direct sui gold parents (tree-section:
  ranking diretto sui padri gold).
- **Runtime attesi** (misurati su builtin, seed 42): un contratto ≈ 72 chunk
  mediani (range 2–615), ingest ~5.5 s/contratto (entrambe le collezioni);
  smoke 10 contratti ≈ 1.6 min (146 query); run completa di default
  (100 contratti, ~10.7k chunk flat, 1272 query) ≈ 22 min, dominata dalle
  ricerche (4 modalità × 3 repeat). Con `--embedding remote` dominano
  ingest e rerank.
- **Fuori aggregazione, nel report**: clausole assenti incluse e clausole i
  cui span non matchano nessun chunk indicizzato — contate in "Cuad gold
  coverage"; distribuzione del primo rango utile per modalità e breakdown
  short/medium/long (terzili di chunk indicizzati per contratto).
- **Limiti**: inglese, contratti SEC (formulari ripetitivi), 41 tipi di
  clausola, domande template non naturali.
- `--corpus` non è compatibile con `--dataset cuad` (il corpus È il
  campione); `--queries` (numero) viene ignorato.
- **Stabilità `--check`**: vale quanto detto per Qasper — divergenze attese
  di pochi millesimi su `flat-sem` per il tie-break del motore (molte query,
  punteggi bassi), non blocking.

## File

- `corpus.py` — sottoinsieme dei demo doc, download once + cache in
  `data/cache/`, `Document` con `data:` URI (byte identici a ogni run).
- `textmatch.py` — helper puri di matching span↔chunk condivisi dai tier di
  evidenza (containment normalizzato o overlap ≥ 0.5).
- `qasper.py` — adapter Qasper dev: download-once (tgz + sha1),
  parsing canonico tollerante alle varianti v0.3, mapping puro
  span↔chunk, query set tier `qasper` con gold chunk/parents.
- `cuad.py` — adapter CUAD v1: download-once (json + sha1), parsing
  canonico tollerante (gruppi per template di clausola), mapping puro
  span↔chunk, query set tier `cuad` con gold chunk/parents.
- `datasets.py` — registry `{nome: DatasetSpec}`: wiring per-dataset
  (load docs, query builder, flag) consumato da runner e CLI; il percorso
  demo chiama le stesse funzioni di prima.
- `queryset.py` — query proxy seeded (tier chunk/section) + golden set da
  `data/golden_queries.json`. Il campo `origin` del query set è estensibile a
  query LLM future.
- `runner.py` — collezioni gemelle `eval_flat_<ts>` / `eval_tree_<ts>`, ingest
  con timing, export Typesense, ricerche con timing.
- `metrics.py` — metriche pure (nessuna dipendenza, testate in
  `tests/test_eval_metrics.py`).
- `report.py` — `report.json` + `report.md` nella `--out`.

## Teardown e sicurezza del Typesense condiviso

Il tool crea SOLO collezioni con prefisso `eval_` e alla fine le elimina
(salvo `--keep-collections`); i nomi restano comunque in
`out/<run>/collections.json` per un eventuale cleanup manuale. Nessun'altra
collezione presente nell'istanza viene toccata.

## Segnalato noto

`hybrid-search/search/embedding.py:90` conteneva un `except TypeError,
ValueError:` (sintassi Python 2, invalida in py3) che impediva il
riavvio del servizio: corretto nel frattempo (`except (TypeError,
ValueError):`), il servizio riparte regolarmente.
