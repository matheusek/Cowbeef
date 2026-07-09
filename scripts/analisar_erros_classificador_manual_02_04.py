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
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predicoes-csv",
        default="resultados/classificador_manual_02_04_100max/predicoes_cv5.csv",
    )
    parser.add_argument(
        "--lote-dir",
        default="resultados/runtime_base_manual_02_04_lote_100max",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/classificador_manual_02_04_100max/analise_erros_visuais",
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


def format_pct(value: float) -> str:
    return f"{value * 100.0:.1f}%"


def build_caption(item: dict) -> list[str]:
    return [
        f"{item['arquivo']}",
        f"real {item['classe_manual_num']} | pred {item['classe_pred_logreg_num']}",
        f"p_real={format_pct(item['proba_real'])} | p_pred={format_pct(item['proba_pred'])}",
        f"gap={format_pct(item['gap_pred_real'])} | top2={format_pct(item['top2_gap'])}",
        f"regra={item['classe_pred_regra_num']}",
    ]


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


def main() -> None:
    args = parse_args()
    predicoes_csv = Path(args.predicoes_csv)
    lote_dir = Path(args.lote_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pred_rows = list(csv.DictReader(predicoes_csv.open(encoding="utf-8")))
    lote_rows = list(csv.DictReader((lote_dir / "resultado_lote.csv").open(encoding="utf-8")))
    lote_by_arquivo = {row["arquivo"]: row for row in lote_rows}

    erros: list[dict] = []
    acertos: Counter[int] = Counter()
    totais: Counter[int] = Counter()
    pares: defaultdict[tuple[int, int], list[dict]] = defaultdict(list)

    for row in pred_rows:
        classe_real = int(row["classe_manual_num"])
        classe_pred = int(row["classe_pred_logreg_num"])
        if classe_real not in CLASS_NAMES or classe_pred not in CLASS_NAMES:
            continue

        totais[classe_real] += 1
        if classe_real == classe_pred:
            acertos[classe_real] += 1
            continue

        lote = lote_by_arquivo.get(row["arquivo"])
        if lote is None:
            continue

        proba_real = float(row[f"proba_{classe_real}"])
        proba_pred = float(row[f"proba_{classe_pred}"])
        probas = [float(row[f"proba_{i}"]) for i in range(1, 6)]
        probas_sorted = sorted(probas, reverse=True)

        item = {
            **row,
            **lote,
            "proba_real": proba_real,
            "proba_pred": proba_pred,
            "gap_pred_real": proba_pred - proba_real,
            "top2_gap": probas_sorted[0] - probas_sorted[1],
        }
        erros.append(item)
        pares[(classe_real, classe_pred)].append(item)

    resumo_rows: list[dict] = []
    for classe_real in sorted(CLASS_NAMES):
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

    pares_rows: list[dict] = []
    for (classe_real, classe_pred), items in sorted(pares.items()):
        items.sort(key=lambda x: (x["gap_pred_real"], x["proba_pred"]), reverse=True)
        top_items = items[: args.top_per_pair]
        pair_slug = f"{classe_real}_para_{classe_pred}"
        pair_dir = output_dir / pair_slug
        for name in ("originais", "audits", "mascaras_carcaca", "mascaras_gordura", "overlays"):
            (pair_dir / name).mkdir(parents=True, exist_ok=True)

        export_rows: list[dict] = []
        for rank, item in enumerate(top_items, start=1):
            classe_slug = item["classe_manual_pasta"].replace("- ", "_").replace(" ", "_").replace("ã", "a").replace("Ã", "A").replace("ç", "c").replace("Ç", "C").replace("é", "e").replace("É", "E")

            orig_path = lote_dir / "originais" / classe_slug / item["arquivo"]
            audit_path = lote_dir / "audits_runtime" / classe_slug / item["arquivo_audit"]
            carc_path = lote_dir / "mascaras_carcaca" / classe_slug / item["arquivo_mascara_carcaca"]
            gord_path = lote_dir / "mascaras_gordura" / classe_slug / item["arquivo_mascara_gordura"]

            prefix = f"{rank:02d}__real_{classe_real}__pred_{classe_pred}__{Path(item['arquivo']).stem}"

            if orig_path.exists():
                shutil.copy2(orig_path, pair_dir / "originais" / f"{prefix}.png")
            if audit_path.exists():
                shutil.copy2(audit_path, pair_dir / "audits" / f"{prefix}__audit.png")
            if carc_path.exists():
                shutil.copy2(carc_path, pair_dir / "mascaras_carcaca" / f"{prefix}__carcaca.png")
            if gord_path.exists():
                shutil.copy2(gord_path, pair_dir / "mascaras_gordura" / f"{prefix}__gordura.png")

            if orig_path.exists() and carc_path.exists() and gord_path.exists():
                rgb = np.asarray(Image.open(orig_path).convert("RGB"), dtype=np.uint8)
                carc = load_mask(carc_path)
                gord = load_mask(gord_path)
                overlay = overlay_segmentacao(rgb, carc, gord)
                overlay = add_caption(overlay, build_caption(item))
                overlay.save(pair_dir / "overlays" / f"{prefix}__overlay.png")

            export_rows.append(
                {
                    "rank": rank,
                    "arquivo": item["arquivo"],
                    "classe_real": classe_real,
                    "classe_pred": classe_pred,
                    "classe_pred_regra_num": item["classe_pred_regra_num"],
                    "triagem_sigla": item["triagem_sigla"],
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
                "classe_real",
                "classe_pred",
                "classe_pred_regra_num",
                "triagem_sigla",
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
        output_dir / "resumo_por_classe.csv",
        resumo_rows,
        ["classe_real", "classe_nome", "total", "acertos", "erros", "acc_classe"],
    )
    save_csv(
        output_dir / "resumo_pares_erro.csv",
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
        output_dir / "todos_erros.csv",
        sorted(
            [
                {
                    "arquivo": item["arquivo"],
                    "classe_real": item["classe_manual_num"],
                    "classe_pred": item["classe_pred_logreg_num"],
                    "classe_pred_regra_num": item["classe_pred_regra_num"],
                    "triagem_sigla": item["triagem_sigla"],
                    "gordura_pct": item["gordura_pct"],
                    "gordura_total_int": item["gordura_total_int"],
                    "proba_real": f"{item['proba_real']:.6f}",
                    "proba_pred": f"{item['proba_pred']:.6f}",
                    "gap_pred_real": f"{item['gap_pred_real']:.6f}",
                    "top2_gap": f"{item['top2_gap']:.6f}",
                    "caminho": item["caminho"],
                }
                for item in erros
            ],
            key=lambda x: (float(x["gap_pred_real"]), float(x["proba_pred"])),
            reverse=True,
        ),
        [
            "arquivo",
            "classe_real",
            "classe_pred",
            "classe_pred_regra_num",
            "triagem_sigla",
            "gordura_pct",
            "gordura_total_int",
            "proba_real",
            "proba_pred",
            "gap_pred_real",
            "top2_gap",
            "caminho",
        ],
    )


if __name__ == "__main__":
    main()
