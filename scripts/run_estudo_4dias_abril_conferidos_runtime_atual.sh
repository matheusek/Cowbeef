#!/bin/zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="$ROOT_DIR/resultados/estudo_4dias_abril_conferidos_runtime_atual"

mkdir -p "$OUT_DIR"

python3 "$ROOT_DIR/scripts/estudo_bancos_frigorifico_pdf.py" \
  --resume \
  --skip-pdf \
  --skip-samples \
  --output-dir "$OUT_DIR" \
  --root "$ROOT_DIR/banco de dados/conferidos_abril_2026/21-04 - OK" \
  --root "$ROOT_DIR/banco de dados/conferidos_abril_2026/22-04 - OK" \
  --root "$ROOT_DIR/banco de dados/conferidos_abril_2026/25-04 - OK" \
  --root "$ROOT_DIR/banco de dados/conferidos_abril_2026/28-04 - OK"
