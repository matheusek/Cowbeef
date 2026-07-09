from __future__ import annotations

import csv
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "resultados" / "dataset_pseudorotulos_carcaca_2026-04-10"
OUTPUT_DIR = ROOT / "resultados" / "dataset_pseudorotulos_carcaca_curado_2026-04-10"


REVIEW = {
    "2026-03-27-13-28-01-925699-CE": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-28-16-198507-CE": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-30-16-876762-CD": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-30-49-938451-CE": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-32-39-060228-CE": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-35-24-863089-CD": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-40-56-629733-CV": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-42-02-322726-CV": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-42-35-347957-CV": ("rejeitada", "falha de barriga e borda inferior"),
    "2026-03-27-13-43-08-124002-CV": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-44-56-821769-CV": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-46-12-025362-CV": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-46-23-078254-CV": ("rejeitada", "barriga/lateral inferior incompleta"),
    "2026-03-27-13-46-55-614375-CV": ("rejeitada", "falha visivel de barriga na lateral"),
    "2026-03-27-13-47-28-214392-CE": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-48-23-043123-CV": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-49-17-689615-CV": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-50-34-194911-CV": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-50-55-989623-CV": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-51-39-612833-CV": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-53-04-938864-CV": ("aprovada", "cobertura geral suficiente para pseudo-rotulo"),
    "2026-03-27-13-53-16-107933-CD": ("rejeitada", "falha de barriga/lateral inferior"),
}


def ensure_dirs():
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    for sub in [
        "aprovadas/originais",
        "aprovadas/mascaras_carcaca",
        "aprovadas/overlays_carcaca",
        "rejeitadas/originais",
        "rejeitadas/mascaras_carcaca",
        "rejeitadas/overlays_carcaca",
    ]:
        (OUTPUT_DIR / sub).mkdir(parents=True, exist_ok=True)


def copy_asset(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> None:
    ensure_dirs()
    rows = []
    for stem, (status, motivo) in REVIEW.items():
        bucket = "aprovadas" if status == "aprovada" else "rejeitadas"
        original = SOURCE_DIR / "originais" / f"{stem}__original.png"
        mask = SOURCE_DIR / "mascaras_carcaca" / f"{stem}__mascara_carcaca.png"
        overlay = SOURCE_DIR / "overlays_carcaca" / f"{stem}__overlay_carcaca.png"
        copy_asset(original, OUTPUT_DIR / bucket / "originais" / original.name)
        copy_asset(mask, OUTPUT_DIR / bucket / "mascaras_carcaca" / mask.name)
        copy_asset(overlay, OUTPUT_DIR / bucket / "overlays_carcaca" / overlay.name)
        rows.append(
            {
                "arquivo_base": stem,
                "status": status,
                "motivo": motivo,
                "caminho_original": str((OUTPUT_DIR / bucket / "originais" / original.name).resolve()),
                "caminho_mascara": str((OUTPUT_DIR / bucket / "mascaras_carcaca" / mask.name).resolve()),
                "caminho_overlay": str((OUTPUT_DIR / bucket / "overlays_carcaca" / overlay.name).resolve()),
            }
        )

    with (OUTPUT_DIR / "curadoria_visual.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=[
                "arquivo_base",
                "status",
                "motivo",
                "caminho_original",
                "caminho_mascara",
                "caminho_overlay",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    approved = sum(1 for row in rows if row["status"] == "aprovada")
    rejected = len(rows) - approved
    readme = OUTPUT_DIR / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# Dataset Pseudo-Rotulos Carcaca Curado",
                "",
                "Curadoria visual manual feita sobre os pseudo-rotulos gerados em `dataset_pseudorotulos_carcaca_2026-04-10`.",
                "",
                f"- aprovadas: `{approved}`",
                f"- rejeitadas: `{rejected}`",
                "",
                "Criterio de corte:",
                "- rejeitar qualquer caso com falha clara de barriga/lateral inferior",
                "- manter casos com cobertura geral suficiente mesmo sem perfeicao pixel a pixel",
                "",
                "Arquivos:",
                "- `curadoria_visual.csv`",
                "- `aprovadas/`",
                "- `rejeitadas/`",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
