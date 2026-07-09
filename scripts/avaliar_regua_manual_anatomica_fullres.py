from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("/Users/matheusknop/Downloads/Prima Foods")
FEATURES_CSV = ROOT / "resultados" / "classificador_manual_02_04_fullres_100max" / "features_ce_cd.csv"
OUTPUT_DIR = ROOT / "resultados" / "regua_manual_anatomica_fullres_2026-04-14"


CLASS_TEXT = {
    1: "01-Ausente",
    2: "02-Escassa",
    3: "03-Escassa Mais",
    4: "04-Mediana",
    5: "05-Uniforme",
}


# Regra manual anatômica proposta:
# - primeiro detecta peças muito concentradas em ROI1+ROI2 com alta irregularidade,
#   tratando isso como "ausente" do ponto de vista anatômico do frigorífico
# - depois ordena o restante por um score de ocupação inferior:
#   score = 100 * share(ROI3+ROI4) - desvio_roi
R12_CLASS1_MIN = 0.625
DESVIO_CLASS1_MIN = 40.0
SCORE_23_MAX = 0.15
SCORE_34_MAX = 11.25
SCORE_45_MAX = 32.0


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
    score_anatomico = (100.0 * r34_share) - desvio_roi
    if r12_share >= R12_CLASS1_MIN and desvio_roi >= DESVIO_CLASS1_MIN:
        classe = 1
    elif score_anatomico <= SCORE_23_MAX:
        classe = 2
    elif score_anatomico <= SCORE_34_MAX:
        classe = 3
    elif score_anatomico <= SCORE_45_MAX:
        classe = 4
    else:
        classe = 5
    return classe, r12_share, r34_share, score_anatomico


def salvar_predicoes(rows: list[dict[str, str]], path: Path) -> None:
    fieldnames = [
        "arquivo",
        "classe_manual_num",
        "classe_manual_texto",
        "classe_pred_anatomica_num",
        "classe_pred_anatomica_texto",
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
        "score_anatomico",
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
        pred = int(row["classe_pred_anatomica_num"])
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
    text = f"""Regra manual anatômica avaliada offline no lote `fullres`.

Base:
- `resultados/classificador_manual_02_04_fullres_100max/features_ce_cd.csv`

Ideia da regra:
1. detectar `01-Ausente` quando a gordura fica muito concentrada em `ROI1+ROI2`
   e a peça ainda está muito irregular entre ROIs
2. para o restante, usar um score anatômico:

```text
score_anatomico = 100 * share(ROI3+ROI4) - desvio_roi
```

Thresholds usados:
- `classe 01`: `r12_share >= {R12_CLASS1_MIN:.3f}` e `desvio_roi >= {DESVIO_CLASS1_MIN:.1f}`
- `classe 02`: `score_anatomico <= {SCORE_23_MAX:.2f}`
- `classe 03`: `{SCORE_23_MAX:.2f} < score_anatomico <= {SCORE_34_MAX:.2f}`
- `classe 04`: `{SCORE_34_MAX:.2f} < score_anatomico <= {SCORE_45_MAX:.2f}`
- `classe 05`: `score_anatomico > {SCORE_45_MAX:.2f}`

Resultados neste conjunto:
- `acc = {acc * 100:.2f}%`
- `macro_acc = {macro * 100:.2f}%`

Observação:
- isso é uma régua manual interpretável, não validação cruzada
- serve para comparar com a régua atual e entender aderência ao critério anatômico do frigorífico
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    ensure_dir(OUTPUT_DIR)
    rows_out: list[dict[str, str]] = []
    with FEATURES_CSV.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            classe_pred, r12_share, r34_share, score_anatomico = aplicar_regua(row)
            classe_manual = int(row["classe_manual_num"])
            rows_out.append(
                {
                    "arquivo": row["arquivo"],
                    "classe_manual_num": str(classe_manual),
                    "classe_manual_texto": CLASS_TEXT[classe_manual],
                    "classe_pred_anatomica_num": str(classe_pred),
                    "classe_pred_anatomica_texto": CLASS_TEXT[classe_pred],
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
                    "score_anatomico": f"{score_anatomico:.6f}",
                    "acertou": "1" if classe_manual == classe_pred else "0",
                }
            )
    salvar_predicoes(rows_out, OUTPUT_DIR / "predicoes_regua_manual_anatomica.csv")
    salvar_matriz(rows_out, OUTPUT_DIR / "matriz_confusao_regua_manual_anatomica.csv")
    acc, macro = salvar_resumo(rows_out, OUTPUT_DIR / "resumo_por_classe.csv")
    salvar_readme(OUTPUT_DIR / "README.md", acc, macro)


if __name__ == "__main__":
    main()
