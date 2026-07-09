#!/bin/zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="$ROOT_DIR/resultados/estudo_bancos_frigorifico_2026-04-28"
export MPLCONFIGDIR="$OUT_DIR/.mplconfig"

mkdir -p "$OUT_DIR"

python3 "$ROOT_DIR/scripts/estudo_bancos_frigorifico_pdf.py" \
  --resume \
  --output-dir "$OUT_DIR"
