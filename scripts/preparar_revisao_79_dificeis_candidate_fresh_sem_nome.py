from __future__ import annotations

import csv
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import estudar_melhorias_triagem_4classes_s6 as featmod
import exportar_segregador_triagem_s6_candidate as candidate


ROOT = Path(__file__).resolve().parents[1]
HARD_DIR = ROOT / "resultados/revisao_manual_conflitos_triagem_s6_2026-06-24/imagens_separadas_para_avaliar/originais"
OVERLAY_DIR = ROOT / "resultados/revisao_manual_conflitos_triagem_s6_2026-06-24/imagens_separadas_para_avaliar/overlays"
OUT_DIR = ROOT / "resultados/revisao_79_dificeis_candidate_fresh_sem_nome_2026-06-28"

STAGE1 = ROOT / "models/prima_triagem_stage1_sc_cecd_cv_logreg_norm_shape_candidate.npz"
STAGE2 = ROOT / "models/prima_triagem_stage2_ce_cd_logreg_norm_shape_candidate.npz"


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def find_overlay(idx: int) -> Path | None:
    matches = sorted(OVERLAY_DIR.glob(f"{idx:03d}_overlay_*"))
    return matches[0] if matches else None


def clean_name(idx: int, pred: str, src: Path) -> str:
    return f"{idx:03d}_PRED-{pred}__ORIG-{src.name}"


def font(size: int) -> ImageFont.ImageFont:
    for path in [
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ]:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def make_sheet(rows: list[dict[str, str]], key: str, out_path: Path) -> None:
    if not rows:
        return
    thumb_w, thumb_h, label_h = 190, 310, 42
    cols = 5
    rows_n = (len(rows) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * thumb_w, rows_n * (thumb_h + label_h)), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    fnt = font(18)
    for n, row in enumerate(rows):
        path = Path(row[key])
        if not path.exists():
            continue
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            cell_x = (n % cols) * thumb_w
            cell_y = (n // cols) * (thumb_h + label_h)
            canvas.paste(im, (cell_x + (thumb_w - im.width) // 2, cell_y))
            draw.text((cell_x + 6, cell_y + thumb_h + 6), f"{row['idx']} PRED {row['pred']}", fill=(245, 245, 245), font=fnt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def main() -> None:
    if not STAGE1.exists() or not STAGE2.exists():
        raise FileNotFoundError("Modelos candidatos do segregador nao encontrados.")

    paths = sorted(HARD_DIR.glob("*.png"))
    if len(paths) != 79:
        raise RuntimeError(f"Esperava 79 imagens em {HARD_DIR}, encontrei {len(paths)}")

    X = np.stack([featmod.feature(path, "baseline_norm_shape") for path in paths]).astype(np.float32)
    preds, stage_scores, side_scores = candidate.predict_candidate(STAGE1, STAGE2, X)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    for idx, (src, pred) in enumerate(zip(paths, preds.tolist()), start=1):
        pred = str(pred)
        dst_name = clean_name(idx, pred, src)
        dst = OUT_DIR / f"pred_{pred}" / "originais" / dst_name
        copy_file(src, dst)

        overlay_src = find_overlay(idx)
        overlay_dst = ""
        if overlay_src:
            overlay_dst_path = OUT_DIR / f"pred_{pred}" / "overlays" / clean_name(idx, pred, overlay_src)
            copy_file(overlay_src, overlay_dst_path)
            overlay_dst = str(overlay_dst_path)

        rows.append(
            {
                "idx": f"{idx:03d}",
                "arquivo_original": str(src),
                "pred": pred,
                "stage1_score_sc": f"{float(stage_scores[idx - 1, 0]):.6f}",
                "stage1_score_ce_cd": f"{float(stage_scores[idx - 1, 1]):.6f}",
                "stage1_score_cv": f"{float(stage_scores[idx - 1, 2]):.6f}",
                "stage2_score_ce": f"{float(side_scores[idx - 1, 0]):.6f}",
                "stage2_score_cd": f"{float(side_scores[idx - 1, 1]):.6f}",
                "arquivo_revisao": str(dst),
                "overlay_revisao": overlay_dst,
            }
        )

    fields = list(rows[0].keys())
    with (OUT_DIR / "manifesto_fresh_sem_nome.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(row["pred"] for row in rows)
    with (OUT_DIR / "resumo_fresh_sem_nome.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=["pred", "quantidade"])
        writer.writeheader()
        for pred, qtd in sorted(counts.items()):
            writer.writerow({"pred": pred, "quantidade": qtd})

    for pred in sorted(counts):
        pred_rows = [row for row in rows if row["pred"] == pred]
        make_sheet(pred_rows, "arquivo_revisao", OUT_DIR / "pranchas" / f"originais_pred_{pred}.jpg")
        make_sheet([row for row in pred_rows if row["overlay_revisao"]], "overlay_revisao", OUT_DIR / "pranchas" / f"overlays_pred_{pred}.jpg")

    (OUT_DIR / "README.txt").write_text(
        "Revisao fresh das 79 imagens dificeis usando os modelos candidatos .npz do segregador S6.\n"
        "A pasta pred_* foi definida somente pela inferencia do modelo, nao pelo nome do arquivo.\n"
        "O nome original foi preservado depois de ORIG- apenas para rastreabilidade.\n",
        encoding="utf-8",
    )

    print(f"saida={OUT_DIR}")
    print(f"total={len(rows)}")
    for pred, qtd in sorted(counts.items()):
        print(f"{pred}={qtd}")


if __name__ == "__main__":
    main()
