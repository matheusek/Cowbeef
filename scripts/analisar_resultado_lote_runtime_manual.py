from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", help="Arquivo resultado_lote.csv")
    parser.add_argument("--output-dir", default="", help="Pasta de saída; padrão é a pasta do CSV")
    return parser.parse_args()


def save_rows(path: Path, headers: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    csv_path = Path(args.csv_path)
    out_dir = Path(args.output_dir) if args.output_dir else csv_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    with csv_path.open("r", newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))

    if not rows:
        raise SystemExit("CSV sem linhas")

    for r in rows:
        r["classe_manual_num"] = int(r["classe_manual_num"])
        r["classe_pred_num"] = int(r["classe_pred_num"])
        r["triagem_int"] = int(r["triagem_int"])
        r["gordura_total_int"] = int(r["gordura_total_int"])
        r["gordura_esquerda_int"] = int(r["gordura_esquerda_int"])
        r["gordura_direita_int"] = int(r["gordura_direita_int"])
        r["carcaca_px"] = int(r["carcaca_px"])
        r["gordura_px"] = int(r["gordura_px"])
        r["gordura_pct"] = float(r["gordura_pct"])
        r["score_gordura"] = float(r["score_gordura"])
        r["tempo_analise_ms"] = float(r["tempo_analise_ms"])

    conf = defaultdict(Counter)
    triagem_vs_manual = defaultdict(Counter)
    tempos_por_manual = defaultdict(list)
    tempos_por_triagem = defaultdict(list)
    gordura_por_manual = defaultdict(list)
    score_por_manual = defaultdict(list)

    for r in rows:
        conf[r["classe_manual_num"]][r["classe_pred_num"]] += 1
        triagem_vs_manual[r["triagem_sigla"]][r["classe_manual_num"]] += 1
        tempos_por_manual[r["classe_manual_num"]].append(r["tempo_analise_ms"])
        tempos_por_triagem[r["triagem_sigla"]].append(r["tempo_analise_ms"])
        gordura_por_manual[r["classe_manual_num"]].append(r["gordura_total_int"])
        score_por_manual[r["classe_manual_num"]].append(r["score_gordura"])

    classes = sorted({r["classe_manual_num"] for r in rows} | {r["classe_pred_num"] for r in rows})

    conf_rows = []
    for manual in classes:
        row = {"classe_manual_num": manual}
        for pred in classes:
            row[f"pred_{pred}"] = conf[manual][pred]
        conf_rows.append(row)
    save_rows(out_dir / "matriz_confusao.csv", ["classe_manual_num", *[f"pred_{x}" for x in classes]], conf_rows)

    tri_rows = []
    for tri in sorted(triagem_vs_manual):
        row = {"triagem_sigla": tri}
        for manual in classes:
            row[f"manual_{manual}"] = triagem_vs_manual[tri][manual]
        tri_rows.append(row)
    save_rows(out_dir / "triagem_vs_manual.csv", ["triagem_sigla", *[f"manual_{x}" for x in classes]], tri_rows)

    resumo_rows = []
    for manual in sorted(tempos_por_manual):
        resumo_rows.append(
            {
                "classe_manual_num": manual,
                "n": len(tempos_por_manual[manual]),
                "tempo_medio_ms": round(mean(tempos_por_manual[manual]), 2),
                "tempo_p95_ms": round(float(np.percentile(tempos_por_manual[manual], 95)), 2),
                "gordura_total_int_media": round(mean(gordura_por_manual[manual]), 2),
                "score_gordura_medio": round(mean(score_por_manual[manual]), 2),
            }
        )
    save_rows(
        out_dir / "resumo_por_classe_manual.csv",
        ["classe_manual_num", "n", "tempo_medio_ms", "tempo_p95_ms", "gordura_total_int_media", "score_gordura_medio"],
        resumo_rows,
    )

    acertos = sum(1 for r in rows if r["classe_manual_num"] == r["classe_pred_num"])
    tempo_medio = mean(r["tempo_analise_ms"] for r in rows)
    tempo_p95 = float(np.percentile([r["tempo_analise_ms"] for r in rows], 95))
    tempo_max = max(r["tempo_analise_ms"] for r in rows)

    with (out_dir / "README_ANALISE.md").open("w", encoding="utf-8") as fp:
        fp.write("# Analise do Lote Runtime x Base Manual\n\n")
        fp.write(f"- Total de imagens: `{len(rows)}`\n")
        fp.write(f"- Acuracia bruta: `{(acertos/len(rows))*100:.2f}%`\n")
        fp.write(f"- Tempo medio: `{tempo_medio:.2f} ms`\n")
        fp.write(f"- Tempo p95: `{tempo_p95:.2f} ms`\n")
        fp.write(f"- Tempo maximo: `{tempo_max:.2f} ms`\n\n")
        fp.write("## Distribuicao predita\n")
        for classe, n in sorted(Counter(r["classe_pred_num"] for r in rows).items()):
            fp.write(f"- Classe {classe}: {n}\n")
        fp.write("\n## Distribuicao de triagem\n")
        for tri, n in sorted(Counter(r["triagem_sigla"] for r in rows).items()):
            fp.write(f"- {tri}: {n}\n")


if __name__ == "__main__":
    main()
