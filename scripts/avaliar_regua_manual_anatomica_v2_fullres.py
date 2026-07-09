from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("/Users/matheusknop/Downloads/Prima Foods")
FEATURES_CSV = ROOT / "resultados" / "classificador_manual_02_04_fullres_100max" / "features_ce_cd.csv"
OUTPUT_DIR = ROOT / "resultados" / "regua_manual_anatomica_v2_fullres_2026-04-15"


CLASS_TEXT = {
    1: "01-Ausente",
    2: "02-Escassa",
    3: "03-Escassa Mais",
    4: "04-Mediana",
    5: "05-Uniforme",
}


# Régua anatômica v2:
# score_anatomico_v2 = 100 * share(ROI3+ROI4) - desvio_roi
# thresholds ajustados offline no mesmo conjunto fullres.
TH_12 = -1.0793
TH_23 = 0.1529
TH_34 = 11.2544
TH_45 = 32.0045


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def aplicar_regua(row: dict[str, str]) -> tuple[int, float, float, float]:
    roi_1_norm = float(row["roi_1_norm"])
    roi_2_norm = float(row["roi_2_norm"])
    roi_3_norm = float(row["roi_3_norm"])
    roi_4_norm = float(row["roi_4_norm"])
    desvio_roi = float(row["desvio_roi"])
    total = roi_1_norm + roi_2_norm + roi_3_norm + roi_4_norm
    total = total or 1.0
    r12_share = (roi_1_norm + roi_2_norm) / total
    r34_share = (roi_3_norm + roi_4_norm) / total
    score_anatomico_v2 = (100.0 * r34_share) - desvio_roi
    if score_anatomico_v2 <= TH_12:
        classe = 1
    elif score_anatomico_v2 <= TH_23:
        classe = 2
    elif score_anatomico_v2 <= TH_34:
        classe = 3
    elif score_anatomico_v2 <= TH_45:
        classe = 4
    else:
        classe = 5
    return classe, r12_share, r34_share, score_anatomico_v2


def salvar_predicoes(rows: list[dict[str, str]], path: Path) -> None:
    fieldnames = [
        "arquivo",
        "classe_manual_num",
        "classe_manual_texto",
        "classe_pred_anatomica_v2_num",
        "classe_pred_anatomica_v2_texto",
        "classe_pred_regra_num",
        "triagem_sigla",
        "gordura_total_int",
        "score_gordura",
        "desvio_roi",
        "assimetria_lateral",
        "roi_1_norm",
        "roi_2_norm",
        "roi_3_norm",
        "roi_4_norm",
        "r12_share",
        "r34_share",
        "score_anatomico_v2",
        "acertou",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})


def salvar_matriz(rows: list[dict[str, str]], path: Path) -> None:
    matrix = defaultdict(Counter)
    for row in rows:
        real = int(row["classe_manual_num"])
        pred = int(row["classe_pred_anatomica_v2_num"])
        matrix[real][pred] += 1
    labels = [1, 2, 3, 4, 5]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["classe_real"] + [f"pred_{label}" for label in labels])
        for real in labels:
            writer.writerow([real] + [matrix[real][pred] for pred in labels])


def salvar_resumo(rows: list[dict[str, str]], path: Path) -> tuple[float, float]:
    labels = [1, 2, 3, 4, 5]
    total = len(rows)
    corretos = sum(int(row["acertou"]) for row in rows)
    acc = corretos / total if total else 0.0
    per_class_acc = {}
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["classe_manual_num", "classe_label", "count", "acertos", "acc"])
        for label in labels:
            subset = [row for row in rows if int(row["classe_manual_num"]) == label]
            hits = sum(int(row["acertou"]) for row in subset)
            class_acc = hits / len(subset) if subset else 0.0
            per_class_acc[label] = class_acc
            writer.writerow([label, CLASS_TEXT[label], len(subset), hits, f"{class_acc:.4f}"])
    macro = sum(per_class_acc.values()) / len(labels)
    return acc, macro


def salvar_readme(path: Path, acc: float, macro: float) -> None:
    text = f"""Regra manual anatômica v2 avaliada offline no lote `fullres`.

Base:
- `resultados/classificador_manual_02_04_fullres_100max/features_ce_cd.csv`

Ideia:
- usar um score anatômico simples, concentrando a leitura na ocupação de `ROI3+ROI4`
- penalizar a irregularidade entre ROIs com `desvio_roi`

Formula:

```text
score_anatomico_v2 = 100 * share(ROI3 + ROI4) - desvio_roi
```

Thresholds:
- `01` se `score <= {TH_12:.4f}`
- `02` se `{TH_12:.4f} < score <= {TH_23:.4f}`
- `03` se `{TH_23:.4f} < score <= {TH_34:.4f}`
- `04` se `{TH_34:.4f} < score <= {TH_45:.4f}`
- `05` se `score > {TH_45:.4f}`

Resultados neste conjunto:
- `acc = {acc * 100:.2f}%`
- `macro_acc = {macro * 100:.2f}%`

Observacao:
- isso continua sendo ajuste e medicao no mesmo conjunto
- serve como prototipo de régua manual interpretável aderente ao critério anatômico do frigorífico
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    ensure_dir(OUTPUT_DIR)
    rows_out: list[dict[str, str]] = []
    with FEATURES_CSV.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            classe_pred, r12_share, r34_share, score_anatomico_v2 = aplicar_regua(row)
            classe_manual = int(row["classe_manual_num"])
            rows_out.append(
                {
                    "arquivo": row["arquivo"],
                    "classe_manual_num": str(classe_manual),
                    "classe_manual_texto": CLASS_TEXT[classe_manual],
                    "classe_pred_anatomica_v2_num": str(classe_pred),
                    "classe_pred_anatomica_v2_texto": CLASS_TEXT[classe_pred],
                    "classe_pred_regra_num": row["classe_pred_regra_num"],
                    "triagem_sigla": row["triagem_sigla"],
                    "gordura_total_int": row["gordura_total_int"],
                    "score_gordura": row["score_gordura"],
                    "desvio_roi": row["desvio_roi"],
                    "assimetria_lateral": row["assimetria_lateral"],
                    "roi_1_norm": row["roi_1_norm"],
                    "roi_2_norm": row["roi_2_norm"],
                    "roi_3_norm": row["roi_3_norm"],
                    "roi_4_norm": row["roi_4_norm"],
                    "r12_share": f"{r12_share:.6f}",
                    "r34_share": f"{r34_share:.6f}",
                    "score_anatomico_v2": f"{score_anatomico_v2:.6f}",
                    "acertou": "1" if classe_manual == classe_pred else "0",
                }
            )
    salvar_predicoes(rows_out, OUTPUT_DIR / "predicoes_regua_manual_anatomica_v2.csv")
    salvar_matriz(rows_out, OUTPUT_DIR / "matriz_confusao_regua_manual_anatomica_v2.csv")
    acc, macro = salvar_resumo(rows_out, OUTPUT_DIR / "resumo_por_classe.csv")
    salvar_readme(OUTPUT_DIR / "README.md", acc, macro)


if __name__ == "__main__":
    main()
