from __future__ import annotations

import csv
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "resultados/segregador_triagem_s6_candidate_2026-06-26/predicoes_79_dificeis_candidate.csv"
OVERLAY_DIR = ROOT / "resultados/revisao_manual_conflitos_triagem_s6_2026-06-24/imagens_separadas_para_avaliar/overlays"
OUT_DIR = ROOT / "resultados/revisao_79_dificeis_candidate_segregador_2026-06-26"


def safe_copy(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def find_overlay(idx: str) -> Path | None:
    matches = sorted(OVERLAY_DIR.glob(f"{int(idx):03d}_overlay_*"))
    if not matches:
        return None
    return matches[0]


def label_font(size: int = 22) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def make_contact_sheet(items: list[dict[str, str]], pred: str, image_key: str, out_path: Path) -> None:
    if not items:
        return

    thumb_w, thumb_h = 180, 300
    label_h = 36
    cols = 5
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    font = label_font(18)

    for n, row in enumerate(items):
        path = Path(row[image_key])
        if not path.exists():
            continue
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            x = (n % cols) * thumb_w + (thumb_w - im.width) // 2
            y = (n // cols) * (thumb_h + label_h)
            sheet.paste(im, (x, y))
            label = f"{row['idx']:0>3} pred {pred}"
            draw.text(((n % cols) * thumb_w + 6, y + thumb_h + 6), label, fill=(245, 245, 245), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def main() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(INPUT_CSV)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows_out: list[dict[str, str]] = []
    by_pred: dict[str, list[dict[str, str]]] = {"CE": [], "CD": [], "CV": [], "SC": []}

    with INPUT_CSV.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pred = row["pred"].strip()
            idx = row["idx"].strip()
            src = Path(row["arquivo"])
            base_name = src.name
            pred_dir = OUT_DIR / f"pred_{pred}"

            original_dst = pred_dir / "originais" / base_name
            copied_original = safe_copy(src, original_dst)

            overlay_src = find_overlay(idx)
            overlay_dst = ""
            copied_overlay = False
            if overlay_src is not None:
                overlay_dst_path = pred_dir / "overlays" / overlay_src.name
                copied_overlay = safe_copy(overlay_src, overlay_dst_path)
                overlay_dst = str(overlay_dst_path)

            out_row = dict(row)
            out_row.update(
                {
                    "arquivo_copiado": str(original_dst) if copied_original else "",
                    "overlay_origem": str(overlay_src) if overlay_src else "",
                    "overlay_copiado": overlay_dst if copied_overlay else "",
                    "pasta_revisao": str(pred_dir),
                }
            )
            rows_out.append(out_row)
            by_pred.setdefault(pred, []).append(out_row)

    fieldnames = list(rows_out[0].keys()) if rows_out else []
    manifest_path = OUT_DIR / "manifesto_79_dificeis_por_predicao.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    counts = Counter(row["pred"] for row in rows_out)
    summary_path = OUT_DIR / "resumo_79_dificeis_por_predicao.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["pred", "quantidade"])
        writer.writeheader()
        for pred in sorted(counts):
            writer.writerow({"pred": pred, "quantidade": counts[pred]})

    for pred, rows in by_pred.items():
        if not rows:
            continue
        make_contact_sheet(rows, pred, "arquivo_copiado", OUT_DIR / "pranchas" / f"originais_pred_{pred}.jpg")
        available_overlay_rows = [r for r in rows if r["overlay_copiado"]]
        make_contact_sheet(available_overlay_rows, pred, "overlay_copiado", OUT_DIR / "pranchas" / f"overlays_pred_{pred}.jpg")

    readme = OUT_DIR / "README.txt"
    readme.write_text(
        "Revisao visual das 79 imagens dificeis do candidato segregador S6.\n"
        "As pastas pred_CE, pred_CD e pred_CV representam a predicao do modelo candidato, nao ground truth.\n"
        "O rotulo confiavel para treino continua sendo a pasta de origem revisada manualmente.\n"
        f"Manifesto: {manifest_path}\n"
        f"Resumo: {summary_path}\n",
        encoding="utf-8",
    )

    print(f"saida={OUT_DIR}")
    print(f"total={len(rows_out)}")
    for pred, count in sorted(counts.items()):
        print(f"{pred}={count}")


if __name__ == "__main__":
    main()
