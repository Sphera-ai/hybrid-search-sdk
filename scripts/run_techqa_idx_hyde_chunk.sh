#!/usr/bin/env bash
# Lancia la run di indexing eval TechQA con synthetic questions per chunk
# (inverse-HyDE a livello di chunk) senza passare dalla modalità agent.
#
# Configurazione di default = run techqa-idx-hyde-chunk:
#   --dataset techqa --indexing flat --with-questions-chunk
#   --keep-collections -> out/techqa-idx-hyde-chunk
#
# Nota: --techqa-docs non è passato, quindi vale il default del CLI (550);
# embedding builtin. --with-questions-chunk genera le domande sintetiche
# dopo l'ingest: un hit su un entry è scalato come hit sul chunk padre.
#
# Prerequisiti:
#   - servizio hybrid-search su :8002:
#       docker compose -f ../hybrid-search/docker-compose.dev.yaml up
#
# Uso:
#   scripts/run_techqa_idx_hyde_chunk.sh
#   scripts/run_techqa_idx_hyde_chunk.sh --techqa-docs 50
#   scripts/run_techqa_idx_hyde_chunk.sh --out out/techqa-idx-hyde-chunk-2
#
# Le collezioni restano nel Typesense (--keep-collections è nei default).

set -euo pipefail

cd "$(dirname "$0")/.."

SERVICE_URL="${SERVICE_URL:-http://localhost:8002}"
API_KEY="${API_KEY:-test}"
TYPESENSE_URL="${TYPESENSE_URL:-http://localhost:8108}"

echo "[run_techqa_idx_hyde_chunk] check servizio ${SERVICE_URL}"
curl -fsS -o /dev/null -H "x-typesense-api-key: ${API_KEY}" "${SERVICE_URL}/api-key" || {
  echo "servizio non raggiungibile o api key invalida su ${SERVICE_URL}" >&2
  echo "avvialo con: docker compose -f ../hybrid-search/docker-compose.dev.yaml up" >&2
  exit 1
}

echo "[run_techqa_idx_hyde_chunk] start $(date -Is)"
.venv/bin/python -m eval \
  --dataset techqa \
  --indexing flat \
  --with-questions-chunk \
  --keep-collections \
  --typesense-url "${TYPESENSE_URL}" \
  --service-url "${SERVICE_URL}" \
  --api-key "${API_KEY}" \
  --out out/techqa-idx-hyde-chunk \
  "$@"
echo "[run_techqa_idx_hyde_chunk] done $(date -Is) -> report in out/techqa-idx-hyde-chunk"

cat out/techqa-idx-hyde-chunk/collections.json
