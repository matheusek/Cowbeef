from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


CLASS_NAMES = {
    1: "01_Ausente",
    2: "02_Escassa",
    3: "03_Escassa_Mais",
    4: "04_Mediana",
    5: "05_Uniforme",
    6: "06_Excessiva",
    7: "07_Nao_Identificada",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lote-dir",
        default="resultados/runtime_base_manual_02_04_lote_100max",
    )
    parser.add_argument(
        "--predicoes-csv",
        default="resultados/classificador_manual_02_04_100max/predicoes_cv5.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/classificador_manual_02_04_100max/auditoria_runtime_only",
    )
    parser.add_argument(
        "--top-per-pair",
        type=int,
        default=12,
    )
    return parser.parse_args()


def load_mask(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    return arr >= 128


def slug_classe(nome: str) -> str:
    return (
        nome.replace(" ", "_")
        .replace("-", "")
        .replace("ã", "a")
        .replace("Ã", "A")
        .replace("ç", "c")
        .replace("Ç", "C")
        .replace("é", "e")
        .replace("É", "E")
        .replace("í", "i")
        .replace("Í", "I")
        .replace("ó", "o")
        .replace("Ó", "O")
    )


def overlay_segmentacao(rgb_uint8: np.ndarray, carcaca: np.ndarray, gordura: np.ndarray) -> Image.Image:
    base = rgb_uint8.astype(np.float32).copy()

    carcaca_fill = carcaca.astype(bool)
    gordura_fill = gordura.astype(bool)
    carcaca_edge = ndi.binary_dilation(carcaca_fill, iterations=1) ^ carcaca_fill
    gordura_edge = ndi.binary_dilation(gordura_fill, iterations=1) ^ gordura_fill

    green = np.array([80, 255, 140], dtype=np.float32)
    red = np.array([255, 80, 80], dtype=np.float32)
    yellow = np.array([255, 220, 60], dtype=np.float32)

    base[carcaca_fill] = (base[carcaca_fill] * 0.78) + (green * 0.22)
    base[gordura_fill] = (base[gordura_fill] * 0.50) + (red * 0.50)
    base[carcaca_edge] = green
    base[gordura_edge] = yellow
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")


def add_caption(image: Image.Image, lines: list[str]) -> Image.Image:
    pad = 12
    line_h = 14
    caption_h = pad * 2 + line_h * len(lines)
    canvas = Image.new("RGB", (image.width, image.height + caption_h), color=(18, 18, 18))
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    y = image.height + pad
    for line in lines:
        draw.text((pad, y), line, fill=(240, 240, 240))
        y += line_h
    return canvas


def save_csv(path: Path, rows: list[dict], headers: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def export_runtime_cv(rows: list[dict], lote_dir: Path, output_dir: Path) -> None:
    cv_dir = output_dir / "triagem_cv_runtime"
    dir_orig = cv_dir / "originais"
    dir_audit = cv_dir / "audits"
    dir_orig.mkdir(parents=True, exist_ok=True)
    dir_audit.mkdir(parents=True, exist_ok=True)

    export_rows: list[dict] = []
    counts = Counter()
    for idx, row in enumerate(rows, start=1):
        classe_slug = slug_classe(row["classe_manual_pasta"])
        orig_src = lote_dir / "originais" / classe_slug / row["arquivo"]
        audit_src = lote_dir / "audits_runtime" / classe_slug / row["arquivo_audit"]
        prefix = f"{idx:02d}__triagem_cv__manual_{int(row['classe_manual_num'])}__{Path(row['arquivo']).stem}"
        if orig_src.exists():
            shutil.copy2(orig_src, dir_orig / f"{prefix}.png")
        if audit_src.exists():
            shutil.copy2(audit_src, dir_audit / f"{prefix}__audit.png")
        counts[int(row["classe_manual_num"])] += 1
        export_rows.append(
            {
                "rank": idx,
                "arquivo": row["arquivo"],
                "classe_manual_num": row["classe_manual_num"],
                "classe_manual_texto": row["classe_manual_texto"],
                "triagem_sigla": row["triagem_sigla"],
                "classe_pred_num": row["classe_pred_num"],
                "classe_pred_texto": row["classe_pred_texto"],
                "score_gordura": row["score_gordura"],
                "tempo_analise_ms": row["tempo_analise_ms"],
                "caminho": row["caminho"],
            }
        )

    save_csv(
        cv_dir / "casos_cv.csv",
        export_rows,
        [
            "rank",
            "arquivo",
            "classe_manual_num",
            "classe_manual_texto",
            "triagem_sigla",
            "classe_pred_num",
            "classe_pred_texto",
            "score_gordura",
            "tempo_analise_ms",
            "caminho",
        ],
    )
    save_csv(
        cv_dir / "resumo_classes_manuais.csv",
        [
            {
                "classe_manual_num": classe_num,
                "classe_manual_nome": CLASS_NAMES.get(classe_num, str(classe_num)),
                "qtd": qtd,
            }
            for classe_num, qtd in sorted(counts.items())
        ],
        ["classe_manual_num", "classe_manual_nome", "qtd"],
    )


def export_cecd_errors(rows: list[dict], lote_dir: Path, output_dir: Path, top_per_pair: int) -> None:
    errors_dir = output_dir / "erros_cecd_logreg_runtime"
    errors_dir.mkdir(parents=True, exist_ok=True)

    acertos: Counter[int] = Counter()
    totais: Counter[int] = Counter()
    pares: defaultdict[tuple[int, int], list[dict]] = defaultdict(list)
    todos_erros: list[dict] = []

    for row in rows:
        classe_real = int(row["classe_manual_num"])
        classe_pred = int(row["classe_pred_logreg_num"])
        totais[classe_real] += 1
        if classe_real == classe_pred:
            acertos[classe_real] += 1
            continue

        proba_real = float(row[f"proba_{classe_real}"])
        proba_pred = float(row[f"proba_{classe_pred}"])
        probas = [float(row[f"proba_{i}"]) for i in range(1, 6)]
        probas_sorted = sorted(probas, reverse=True)
        item = {
            **row,
            "proba_real": proba_real,
            "proba_pred": proba_pred,
            "gap_pred_real": proba_pred - proba_real,
            "top2_gap": probas_sorted[0] - probas_sorted[1],
        }
        pares[(classe_real, classe_pred)].append(item)
        todos_erros.append(item)

    resumo_rows = []
    for classe_real in sorted({1, 2, 3, 4, 5}):
        total = totais[classe_real]
        acc = (acertos[classe_real] / total) if total else 0.0
        resumo_rows.append(
            {
                "classe_real": classe_real,
                "classe_nome": CLASS_NAMES[classe_real],
                "total": total,
                "acertos": acertos[classe_real],
                "erros": total - acertos[classe_real],
                "acc_classe": f"{acc * 100.0:.2f}",
            }
        )
    save_csv(
        errors_dir / "resumo_por_classe.csv",
        resumo_rows,
        ["classe_real", "classe_nome", "total", "acertos", "erros", "acc_classe"],
    )

    pares_rows = []
    for (classe_real, classe_pred), items in sorted(pares.items()):
        items.sort(key=lambda x: (x["gap_pred_real"], x["proba_pred"]), reverse=True)
        top_items = items[:top_per_pair]
        pair_slug = f"{classe_real}_para_{classe_pred}"
        pair_dir = errors_dir / pair_slug
        for name in ("originais", "audits", "mascaras_carcaca", "mascaras_gordura", "overlays"):
            (pair_dir / name).mkdir(parents=True, exist_ok=True)

        export_rows = []
        for rank, item in enumerate(top_items, start=1):
            classe_slug = slug_classe(item["classe_manual_pasta"])
            orig_src = lote_dir / "originais" / classe_slug / item["arquivo"]
            audit_src = lote_dir / "audits_runtime" / classe_slug / item["arquivo_audit"]
            carc_src = lote_dir / "mascaras_carcaca" / classe_slug / item["arquivo_mascara_carcaca"]
            gord_src = lote_dir / "mascaras_gordura" / classe_slug / item["arquivo_mascara_gordura"]
            prefix = f"{rank:02d}__real_{classe_real}__pred_{classe_pred}__{Path(item['arquivo']).stem}"

            if orig_src.exists():
                shutil.copy2(orig_src, pair_dir / "originais" / f"{prefix}.png")
            if audit_src.exists():
                shutil.copy2(audit_src, pair_dir / "audits" / f"{prefix}__audit.png")
            if carc_src.exists():
                shutil.copy2(carc_src, pair_dir / "mascaras_carcaca" / f"{prefix}__carcaca.png")
            if gord_src.exists():
                shutil.copy2(gord_src, pair_dir / "mascaras_gordura" / f"{prefix}__gordura.png")

            if orig_src.exists() and carc_src.exists() and gord_src.exists():
                rgb = np.asarray(Image.open(orig_src).convert("RGB"), dtype=np.uint8)
                carc = load_mask(carc_src)
                gord = load_mask(gord_src)
                overlay = overlay_segmentacao(rgb, carc, gord)
                overlay = add_caption(
                    overlay,
                    [
                        item["arquivo"],
                        f"real {classe_real} | pred {classe_pred} | triagem {item['triagem_sigla']}",
                        f"p_real={item['proba_real']:.3f} | p_pred={item['proba_pred']:.3f}",
                        f"gap={item['gap_pred_real']:.3f} | top2={item['top2_gap']:.3f}",
                        f"regra={item['classe_pred_regra_num']}",
                    ],
                )
                overlay.save(pair_dir / "overlays" / f"{prefix}__overlay.png")

            export_rows.append(
                {
                    "rank": rank,
                    "arquivo": item["arquivo"],
                    "triagem_sigla": item["triagem_sigla"],
                    "classe_real": classe_real,
                    "classe_pred": classe_pred,
                    "classe_pred_regra_num": item["classe_pred_regra_num"],
                    "gordura_pct": item["gordura_pct"],
                    "gordura_total_int": item["gordura_total_int"],
                    "proba_real": f"{item['proba_real']:.6f}",
                    "proba_pred": f"{item['proba_pred']:.6f}",
                    "gap_pred_real": f"{item['gap_pred_real']:.6f}",
                    "top2_gap": f"{item['top2_gap']:.6f}",
                    "caminho": item["caminho"],
                }
            )

        save_csv(
            pair_dir / "erros.csv",
            export_rows,
            [
                "rank",
                "arquivo",
                "triagem_sigla",
                "classe_real",
                "classe_pred",
                "classe_pred_regra_num",
                "gordura_pct",
                "gordura_total_int",
                "proba_real",
                "proba_pred",
                "gap_pred_real",
                "top2_gap",
                "caminho",
            ],
        )
        pares_rows.append(
            {
                "classe_real": classe_real,
                "classe_pred": classe_pred,
                "classe_real_nome": CLASS_NAMES[classe_real],
                "classe_pred_nome": CLASS_NAMES[classe_pred],
                "qtd_erros": len(items),
                "qtd_exportada": len(top_items),
                "pair_dir": str(pair_dir),
            }
        )

    save_csv(
        errors_dir / "resumo_pares_erro.csv",
        pares_rows,
        [
            "classe_real",
            "classe_pred",
            "classe_real_nome",
            "classe_pred_nome",
            "qtd_erros",
            "qtd_exportada",
            "pair_dir",
        ],
    )

    save_csv(
        errors_dir / "todos_erros.csv",
        [
            {
                "arquivo": item["arquivo"],
                "triagem_sigla": item["triagem_sigla"],
                "classe_real": item["classe_manual_num"],
                "classe_pred": item["classe_pred_logreg_num"],
                "classe_pred_regra_num": item["classe_pred_regra_num"],
                "gordura_pct": item["gordura_pct"],
                "gordura_total_int": item["gordura_total_int"],
                "proba_real": f"{item['proba_real']:.6f}",
                "proba_pred": f"{item['proba_pred']:.6f}",
                "gap_pred_real": f"{item['gap_pred_real']:.6f}",
                "top2_gap": f"{item['top2_gap']:.6f}",
                "caminho": item["caminho"],
            }
            for item in sorted(
                todos_erros,
                key=lambda x: (x["gap_pred_real"], x["proba_pred"]),
                reverse=True,
            )
        ],
        [
            "arquivo",
            "triagem_sigla",
            "classe_real",
            "classe_pred",
            "classe_pred_regra_num",
            "gordura_pct",
            "gordura_total_int",
            "proba_real",
            "proba_pred",
            "gap_pred_real",
            "top2_gap",
            "caminho",
        ],
    )


def main() -> None:
    args = parse_args()
    lote_dir = Path(args.lote_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    lote_rows = list(csv.DictReader((lote_dir / "resultado_lote.csv").open(encoding="utf-8")))
    by_arquivo = {row["arquivo"]: row for row in lote_rows}

    runtime_cv_rows = [row for row in lote_rows if row["triagem_sigla"] == "CV"]
    export_runtime_cv(runtime_cv_rows, lote_dir, output_dir)

    pred_rows = list(csv.DictReader(Path(args.predicoes_csv).open(encoding="utf-8")))
    cecd_rows = []
    for row in pred_rows:
        lote = by_arquivo.get(row["arquivo"])
        if lote is None:
            continue
        if lote["triagem_sigla"] not in {"CE", "CD"}:
            continue
        if int(lote["classe_manual_num"]) not in {1, 2, 3, 4, 5}:
            continue
        cecd_rows.append({**row, **lote})
    export_cecd_errors(cecd_rows, lote_dir, output_dir, args.top_per_pair)

    resumo = [
        {
            "secao": "triagem_cv_runtime",
            "qtd": len(runtime_cv_rows),
            "path": str(output_dir / "triagem_cv_runtime"),
        },
        {
            "secao": "erros_cecd_logreg_runtime",
            "qtd": len(cecd_rows),
            "path": str(output_dir / "erros_cecd_logreg_runtime"),
        },
    ]
    save_csv(output_dir / "resumo_auditoria.csv", resumo, ["secao", "qtd", "path"])


if __name__ == "__main__":
    main()
