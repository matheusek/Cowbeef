#!/bin/zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="$ROOT_DIR/resultados/estudo_4dias_runtime_atual"

mkdir -p "$OUT_DIR"

python3 "$ROOT_DIR/scripts/estudo_bancos_frigorifico_pdf.py" \
  --resume \
  --skip-pdf \
  --skip-samples \
  --output-dir "$OUT_DIR"
