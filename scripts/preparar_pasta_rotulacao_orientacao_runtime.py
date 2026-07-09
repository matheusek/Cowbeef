from __future__ import annotations

import argparse
import csv
import re
import shutil
from pathlib import Path


SUFFIX_RE = re.compile(r"-(CE|CD|CV|SC)$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lote-csv",
        default="resultados/runtime_base_manual_02_04_lote_100max/resultado_lote.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/rotulacao_manual_orientacao_runtime_2026-04-14",
    )
    return parser.parse_args()


def strip_orientation_suffix(name: str) -> str:
    path = Path(name)
    stem = SUFFIX_RE.sub("", path.stem)
    return f"{stem}{path.suffix.lower()}"


def ensure_unique_name(name: str, used: set[str]) -> str:
    path = Path(name)
    candidate = name
    idx = 2
    while candidate in used:
        candidate = f"{path.stem}__dup{idx}{path.suffix}"
        idx += 1
    used.add(candidate)
    return candidate


def main() -> None:
    args = parse_args()
    lote_csv = Path(args.lote_csv)
    output_dir = Path(args.output_dir)
    images_dir = output_dir / "imagens_para_rotular"
    images_dir.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(lote_csv.open(encoding="utf-8")))
    used_names: set[str] = set()
    manifest_rows: list[dict] = []

    for idx, row in enumerate(rows, start=1):
        src = Path(row["caminho"])
        clean_name = strip_orientation_suffix(src.name)
        export_name = ensure_unique_name(clean_name, used_names)
        dst = images_dir / export_name
        shutil.copy2(src, dst)
        manifest_rows.append(
            {
                "idx": idx,
                "arquivo_original": row["arquivo"],
                "arquivo_exportado": export_name,
                "caminho_original": str(src),
                "classe_manual_num": row["classe_manual_num"],
                "classe_manual_texto": row["classe_manual_texto"],
                "triagem_runtime": row["triagem_sigla"],
            }
        )

    with (output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=[
                "idx",
                "arquivo_original",
                "arquivo_exportado",
                "caminho_original",
                "classe_manual_num",
                "classe_manual_texto",
                "triagem_runtime",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    with (output_dir / "README.md").open("w", encoding="utf-8") as fp:
        fp.write("# Rotulacao Manual de Orientacao\n\n")
        fp.write("- Pasta de imagens: `imagens_para_rotular`\n")
        fp.write("- Regra: renomeie cada arquivo adicionando no final `-CE`, `-CD`, `-CV` ou `-SC` antes de `.png`\n")
        fp.write("- Exemplo: `2026-04-02-05-45-40-198121.png` -> `2026-04-02-05-45-40-198121-CE.png`\n")
        fp.write("- Manifesto de rastreio: `manifest.csv`\n")


if __name__ == "__main__":
    main()
