#!/usr/bin/env bash
# Lancia la run di indexing eval TechQA senza passare dalla modalità agent.
#
# Configurazione di default = run techqa-idx-sum:
#   --dataset techqa --techqa-docs 50 --indexing flat --embedding remote
#   --with-summary -> out/techqa-idx-sum
#
# Prerequisiti:
#   - servizio hybrid-search su :8002:
#       docker compose -f ../hybrid-search/docker-compose.dev.yaml up
#   - OPENROUTER_APIKEY nel .env del servizio (embedding remote)
#
# Uso:
#   scripts/run_techqa_idx.sh
#   scripts/run_techqa_idx.sh --techqa-docs 100
#   scripts/run_techqa_idx.sh --out out/techqa-idx-sum-2
#
# Le collezioni restano nel Typesense (--keep-collections è nei default).
#
# Gli argomenti extra vengono passati a `python -m eval` dopo i default
# (quindi sovrascrivono --techqa-docs e --out); SERVICE_URL e API_KEY sono
# configurabili via ambiente. `--indexing flat` è fisso: mai tree/both.

set -euo pipefail

cd "$(dirname "$0")/.."

SERVICE_URL="${SERVICE_URL:-http://localhost:8002}"
API_KEY="${API_KEY:-test}"
TYPESENSE_URL="${TYPESENSE_URL:-http://localhost:8108}"

echo "[run_techqa_idx] check servizio ${SERVICE_URL}"
curl -fsS -o /dev/null -H "x-typesense-api-key: ${API_KEY}" "${SERVICE_URL}/api-key" || {
  echo "servizio non raggiungibile o api key invalida su ${SERVICE_URL}" >&2
  echo "avvialo con: docker compose -f ../hybrid-search/docker-compose.dev.yaml up" >&2
  exit 1
}

echo "[run_techqa_idx] start $(date -Is)"
.venv/bin/python -m eval \
  --dataset techqa \
  --techqa-docs 50 \
  --indexing flat \
  --embedding remote \
  --with-summary \
  --keep-collections \
  --typesense-url "${TYPESENSE_URL}" \
  --service-url "${SERVICE_URL}" \
  --api-key "${API_KEY}" \
  --out out/techqa-idx-sum \
  "$@"
echo "[run_techqa_idx] done $(date -Is) -> report in out/techqa-idx-sum"
