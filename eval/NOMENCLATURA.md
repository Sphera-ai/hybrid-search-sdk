# Nomenclatura dell'eval (v1, 2026-11-18)

Nomenclatura approvata il 2026-11-18: vale d'ora in avanti per discussioni,
tabelle, board e report. I nomi sono volutamente verbosi: l'importante è
capirli leggendoli senza dover ricordare convenzioni precedenti.

Una configurazione sperimentale è descritta da **quattro componenti
indipendenti**; il nome completo è la congiunzione delle scelte.

## 1. Indicizzazione (cosa viene costruito)

| nome | significato |
|---|---|
| `flat` | solo collezione di chunk piatti (nessun albero) |
| `tree` | solo collezione chunk tree |
| `flat+tree` | entrambe le collezioni (comportamento storico del runner) |

## 2. Arricchimento dei chunk — 1 chiamata LLM per doc con tutti i chunk nel prompt

| nome | significato |
|---|---|
| `chunks-semplici` | nessuna chiamata: chunk come prodotti dal chunking |
| `chunks+nota-contestuale-per-chunk` | ogni chunk è indicizzato con la nota situazionale generata dall'LLM vedendo **tutti i chunk del documento** in una sola chiamata (flag `--contextual`); note tagliate a 240 caratteri, cache per sha1(file) lato service |

## 3. Entry extra per documento — 1 chiamata LLM per doc sul testo intero

| nome | significato |
|---|---|
| `senza-entry` | nessuna entry aggiuntiva oltre ai chunk |
| `+entry-summary` | una entry riassuntiva (titolo non indicizzato) indicizzata come documento cercabile accanto ai chunk (flag `--with-summary`); 1 chiamata LLM sul testo intero, cache per sha1(file) lato eval |
| `+entry-domande-sintetiche` | flag `--with-questions` (inverse-HyDE): N domande (3-5) che il documento risponde davvero, una entry per documento con le domande una per riga; 1 chiamata LLM sul testo intero, cache per sha1(file) lato eval; componibile con `+entry-summary` (2 chiamate/doc) |
| `+entry-domande-sintetiche-per-chunk` | flag `--with-questions-chunk` (inverse-HyDE per chunk, variante sperimentale): N domande (3-5) per ogni chunk esportato, generate dopo l'ingest; 1 chiamata LLM per chunk, cache per sha1(chunk key) lato eval; un hit sulla entry è misurato come hit sul chunk padre (credito entry→chunk) |

Le componenti 2 e 3 sono indipendenti e componibili; insieme fanno
**2 chiamate LLM per documento**.

## 4. Modalità di ricerca (come si interroga l'indice)

| nome nuovo | nome nel codice/report (invariato) | significato |
|---|---|---|
| `ricerca-ibrida` | `flat` | keyword (full-text) + vettore, con rerank opzionale |
| `ricerca-semantica` | `flat-sem` | solo vettore, con rerank opzionale |
| `tree-ricerca-chunk` | `tree-chunk` | ibrida sui chunk dell'albero |
| `tree-ricerca-sezione` | `tree-section` | ibrida sui padri di sezione |

Nota: `report.json`/`report.md` continuano a emettere gli identificatori
del codice (flat, flat-sem, tree-chunk, tree-section); questa tabella è il
mapping. Rinominare le etichette nel codice è un eventuale follow-up.

## Nomi invariati

- **Dataset**: `demo`, `qasper`, `cuad`, `cuad-natural`, `techqa`
- **Tier di qualità**: `chunk`, `golden`, `section`, `qasper`, `cuad`, `techqa`

---

## Mappatura dello storico (vecchi nomi → nuovo nome)

### Campagna TechQA 2026-11-17/18 (prima della nomenclatura)

| directory (vecchia convenzione ad hoc) | nome nuovo |
|---|---|
| `out/techqa-ctx-sum-off/` | `flat · chunks+nota-contestuale-per-chunk · senza-entry` |
| `out/techqa-ctx-sum-on/` | `flat · chunks+nota-contestuale-per-chunk +entry-summary` |
| `out/techqa-noctx-sum-on/` | `flat · chunks-semplici +entry-summary` |
| `out/techqa-noctx-q-on/` | `flat · chunks-semplici +entry-domande-sintetiche` |
| `out/techqa-noctx-q-off/` | `flat · chunks-semplici` (baseline di coppia per `noctx-q-on`) |
| `out/techqa-noctx-qc-on/` | `flat · chunks-semplici +entry-domande-sintetiche-per-chunk` (credito entry→chunk) |
| `out/techqa-noctx-qcs-on/` | `flat · chunks-semplici +entry-domande-sintetiche-per-chunk` (prompt specifico: ancoraggio a dettagli distintivi) |
| `out/techqa-smoke/`, `out/techqa-flat-smoke/` | smoke a 20 doc (non comparativi) |

### Campagne ctx-* precedenti (convenzione ad hoc dell'epoca)

Decodifica dalla convenzione `ctx-<corpus><cifra>[-on|-off][-sum]`:
`ctx` = campagne sul flag contextual; `-off/-on` = contextual spento/acceso
in quella braccia; `-sum` = con `--with-summary`; `c10` = cuad su 10
contratti, `cn10` = cuad-natural su 10 contratti, `q20` = qasper su 20
paper; `-v2`/`-rerun` = riesecuzioni.

| directory | nome nuovo |
|---|---|
| `out/ctx-c10-off/` | `flat+tree · chunks-semplici` (cuad, 10 contratti) |
| `out/ctx-c10-on/`, `ctx-c10-on-rerun/` | `flat+tree · chunks+nota-contestuale-per-chunk` (cuad, 10 contratti) |
| `out/ctx-cn10-off/` | `flat+tree · chunks-semplici` (cuad-natural, 10 contratti) |
| `out/ctx-cn10-on/` | `flat+tree · chunks+nota-contestuale-per-chunk` (cuad-natural, 10 contratti) |
| `out/ctx-cn10-off-sum/` | `flat+tree · chunks-semplici +entry-summary` (cuad-natural, 10 contratti) |
| `out/ctx-cn10-on-sum/` | `flat+tree · chunks+nota-contestuale-per-chunk +entry-summary` (cuad-natural, 10 contratti) |
| `out/ctx-q20-off/` | `flat+tree · chunks-semplici` (qasper, 20 paper) |
| `out/ctx-q20-on/`, `ctx-q20-on-v2/` | `flat+tree · chunks+nota-contestuale-per-chunk` (qasper, 20 paper) |
| `out/ctx-q20-off-sum/` | `flat+tree · chunks-semplici +entry-summary` (qasper, 20 paper) |
| `out/ctx-q20-on-sum/` | `flat+tree · chunks+nota-contestuale-per-chunk +entry-summary` (qasper, 20 paper) |

Nota: quelle campagne giravano con l'indicizzazione `flat+tree` (il flag
`--indexing` non esisteva ancora) e in `meta` il campo `contextual`/`with_summary`
assente indica l'epoca pre-flag.

### Altri run storici

| directory | contenuto |
|---|---|
| `out/cuad/`, `out/qasper/` | run completi di riferimento (100 contratti / 150 paper, default dell'epoca) |
| `out/cuad-smoke/`, `out/qasper-smoke/`, `out/cuad-remote-cal/`, `out/remote-smoke/`, `out/smoke/` | smoke run |
| `out/qasper-check/`, `out/tmp-check/`, `out/tmp-stoprun/` | run di verifica temporanei |
| `out/regress-baseline/`, `out/regress-preA/`, `out/regress-preB/`, `out/regress-after/`, `out/regress-after2/` | coppie baseline/verifica di regressione qualità sul corpus demo |

---

## Convenzioni per le directory di output d'ora in avanti

`out/<dataset>-<componenti>-[smoke]/` con i nomi delle tabelle sopra,
es.:

- `out/techqa-chunks-semplici+entry-summary/`
- `out/techqa-chunks+nota-contestuale-per-chunk-senza-entry/`

(I run pre-esistenti conservano le directory storiche: il file è il
riferimento per tradurle.)
