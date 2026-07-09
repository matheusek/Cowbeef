from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFLICTS = ROOT / "resultados/auditoria_conflitos_triagem_s6_2026-06-24/conflitos_nome_cecd_triagem_cvsc.csv"
DEFAULT_OUTPUT_DIR = ROOT / "resultados/revisao_manual_conflitos_triagem_s6_2026-06-24"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            pass
    return ImageFont.load_default()


def fit_image(im: Image.Image, max_w: int, max_h: int) -> Image.Image:
    im = im.convert("RGB")
    scale = min(max_w / im.width, max_h / im.height)
    new_size = (max(1, int(im.width * scale)), max(1, int(im.height * scale)))
    return im.resize(new_size, Image.Resampling.LANCZOS)


def make_pages(rows: list[dict[str, str]], output_dir: Path, per_page: int = 10) -> None:
    pages_dir = output_dir / "pranchas"
    pages_dir.mkdir(parents=True, exist_ok=True)
    font_title = load_font(18)
    font_small = load_font(14)
    thumb_w = 300
    thumb_h = 690
    label_h = 118
    gap = 18
    cols = 2
    rows_per_page = math.ceil(per_page / cols)
    page_w = cols * thumb_w + (cols + 1) * gap
    page_h = rows_per_page * (thumb_h + label_h) + (rows_per_page + 1) * gap

    for page_idx, start in enumerate(range(0, len(rows), per_page), start=1):
        page_rows = rows[start : start + per_page]
        canvas = Image.new("RGB", (page_w, page_h), (18, 18, 18))
        draw = ImageDraw.Draw(canvas)
        for local_idx, row in enumerate(page_rows):
            col = local_idx % cols
            row_idx = local_idx // cols
            x = gap + col * (thumb_w + gap)
            y = gap + row_idx * (thumb_h + label_h + gap)
            path = Path(row["arquivo"])
            try:
                with Image.open(path) as im:
                    thumb = fit_image(im, thumb_w, thumb_h)
            except Exception:
                thumb = Image.new("RGB", (thumb_w, thumb_h), (80, 30, 30))
            bx = x + (thumb_w - thumb.width) // 2
            by = y + (thumb_h - thumb.height) // 2
            canvas.paste(thumb, (bx, by))
            draw.rectangle((x, y, x + thumb_w - 1, y + thumb_h - 1), outline=(235, 218, 90), width=2)
            global_idx = start + local_idx + 1
            title = f"#{global_idx:02d} nome {row.get('orientacao_nome','')} -> {row.get('triagem_final','')}"
            score = f"CE {row.get('score_ce','')} | CD {row.get('score_cd','')} | CV {row.get('score_cv','')}"
            meta = f"{row.get('banco','')} | {row.get('classe_nome','')}"
            name = Path(row.get("arquivo", "")).name
            ty = y + thumb_h + 8
            draw.text((x + 6, ty), title, fill=(255, 240, 100), font=font_title)
            draw.text((x + 6, ty + 28), score, fill=(230, 230, 230), font=font_small)
            draw.text((x + 6, ty + 50), meta[:50], fill=(190, 220, 255), font=font_small)
            draw.text((x + 6, ty + 72), name[:56], fill=(210, 210, 210), font=font_small)
        out = pages_dir / f"pagina_{page_idx:02d}.jpg"
        canvas.save(out, quality=92)


def write_review_csv(rows: list[dict[str, str]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "idx_revisao",
        "decisao_manual",
        "observacao_manual",
        "sugestao_inicial",
        "arquivo",
        "banco",
        "dia",
        "classe_nome",
        "orientacao_nome",
        "triagem_raw",
        "triagem_final",
        "score_ce",
        "score_cd",
        "score_cv",
        "score_sc",
        "area_visual",
        "overlay_path",
    ]
    out = output_dir / "revisao_conflitos_triagem_s6.csv"
    with out.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for idx, row in enumerate(rows, start=1):
            writer.writerow(
                {
                    "idx_revisao": idx,
                    "decisao_manual": "",
                    "observacao_manual": "",
                    "sugestao_inicial": "",
                    **{field: row.get(field, "") for field in fields if field in row},
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conflicts", type=Path, default=DEFAULT_CONFLICTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    rows = read_rows(args.conflicts)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_review_csv(rows, args.output_dir)
    make_pages(rows, args.output_dir)
    with (args.output_dir / "README.txt").open("w", encoding="utf-8") as fp:
        fp.write("Revisao de conflitos triagem S6 CE/CD nomeado -> CV predito\n")
        fp.write(f"entrada={args.conflicts}\n")
        fp.write(f"total={len(rows)}\n")
        fp.write("decisoes sugeridas: CE_VALIDO, CD_VALIDO, CV_REAL, EXCLUIR_DUVIDOSA\n")
    print(args.output_dir)
    print(f"total={len(rows)}")


if __name__ == "__main__":
    main()
