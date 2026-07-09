from __future__ import annotations

import csv
import importlib.util
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = ROOT / "rotulacao_manual_orientacao_15_2026-03-17" / "lote_focado_atipicos_100_2026-03-17" / "imagens"
OUT_ROOT = ROOT / "resultados_debug_carcaca_revisao_2026-03-24" / "benchmark_carcaca_cascata_200ms_atipicos"
GRABCUT_SCRIPT = ROOT / "scripts" / "benchmark_carcaca_grabcut_plate_seed_atipicos.py"
HYBRID_SCRIPT = ROOT / "scripts" / "benchmark_carcaca_hibrido_atipicos.py"

CONTACT_W = 120
CONTACT_H = 220
CONTACT_COLS = 5


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GC = load_module(GRABCUT_SCRIPT, "prima_cascata_gc")
HY = load_module(HYBRID_SCRIPT, "prima_cascata_hy")


RGB_DS5 = {
    "use_gray": False,
    "seed_mode": "band",
    "downsample": 5,
    "iterations": 1,
    "bright_search_start": 0.72,
    "bright_search_end": 0.97,
    "bright_std_weight": 1.6,
    "plate_tex_percentile": 40.0,
    "plate_dark_percentile": 55.0,
    "plate_max_width_frac": 0.30,
    "plate_run_frac": 0.03,
    "plate_sample_width_frac": 0.035,
    "crop_left_frac": 0.06,
    "crop_right_pad_frac": 0.02,
    "left_bg_frac": 0.10,
    "fg_left_frac": 0.22,
    "fg_right_frac": 0.66,
    "fg_top_frac": 0.08,
    "fg_bottom_frac": 0.95,
}

RGB_DS4 = dict(RGB_DS5, downsample=4)
GRAY_SEEDMAP_DS5 = HY.GRAY_SEEDMAP_PARAMS.copy()


def load_image(path: Path) -> np.ndarray:
    return GC.load_image(path)


def save_contact_sheet(folder: Path, overlays: list[tuple[str, Image.Image]]) -> None:
    rows = math.ceil(len(overlays) / CONTACT_COLS)
    sheet = Image.new("RGB", (CONTACT_COLS * CONTACT_W, rows * CONTACT_H), (18, 18, 18))
    for idx, (label, img) in enumerate(overlays):
        thumb = img.resize((CONTACT_W, CONTACT_H))
        draw = ImageDraw.Draw(thumb)
        draw.rectangle((0, 0, CONTACT_W - 1, 16), fill=(0, 0, 0))
        draw.text((3, 2), label, fill=(255, 255, 255))
        x = (idx % CONTACT_COLS) * CONTACT_W
        y = (idx // CONTACT_COLS) * CONTACT_H
        sheet.paste(thumb, (x, y))
    sheet.save(folder / "contato_overlays.jpg", quality=90)


def suspicious_mask(mask: np.ndarray) -> bool:
    f = HY.mask_features(mask)
    if f["area_ratio"] < 0.14:
        return True
    if f["median_width"] < 0.19:
        return True
    if f["thin_rows"] > 0.38:
        return True
    if f["bbox_fill"] < 0.24:
        return True
    if f["height_cov"] < 0.68:
        return True
    return False


def overlay_image(rgb: np.ndarray, mask: np.ndarray, label: str, score: float) -> Image.Image:
    base = rgb.copy()
    mask_u8 = (mask.astype(np.uint8) * 255)
    overlay = base.copy()
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 0, 0), thickness=3)
    dim = (base * 0.65).astype(np.uint8)
    img = Image.fromarray(np.where(mask_u8[..., None] > 0, overlay, dim))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 180, 16), fill=(0, 0, 0))
    draw.text((3, 2), f"{label} s={score:.2f}", fill=(255, 255, 0))
    return img


def run() -> None:
    folder = OUT_ROOT / "cascade_v2"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    overlays = []

    for idx, path in enumerate(sorted(IMAGES_DIR.glob("*.jpg"))):
        rgb = load_image(path)

        t0 = time.perf_counter()
        base_mask, _ = GC.segment_variant(rgb, RGB_DS5)
        base_ms = (time.perf_counter() - t0) * 1000.0
        base_mask = HY.smooth_mask(base_mask)
        base_score = HY.score_mask(base_mask)

        chosen = "base_rgb_ds5"
        best_mask = base_mask
        best_score = base_score
        fallback_used = False
        extra_ms = 0.0

        if suspicious_mask(base_mask):
            fallback_used = True
            candidates: list[tuple[str, np.ndarray, float]] = [(chosen, best_mask, best_score)]

            t0 = time.perf_counter()
            fine_mask, _ = GC.segment_variant(rgb, RGB_DS4)
            extra_ms += (time.perf_counter() - t0) * 1000.0
            fine_mask = HY.smooth_mask(fine_mask)
            candidates.append(("fallback_rgb_ds4", fine_mask, HY.score_mask(fine_mask)))

            chosen, best_mask, best_score = max(candidates, key=lambda item: item[2])

        total_ms = base_ms + extra_ms

        Image.fromarray((base_mask.astype(np.uint8) * 255)).save(folder / f"{path.stem}__mask_base.png")
        Image.fromarray((best_mask.astype(np.uint8) * 255)).save(folder / f"{path.stem}__mask_best.png")
        overlay = overlay_image(rgb, best_mask, chosen, best_score)
        overlay.save(folder / f"{path.stem}__overlay.png")

        if idx < 100:
            overlays.append((path.stem.split("_")[-1][:10], overlay))

        feat = HY.mask_features(best_mask)
        rows.append(
            {
                "image": path.name,
                "chosen": chosen,
                "fallback_used": int(fallback_used),
                "base_ms": f"{base_ms:.6f}",
                "extra_ms": f"{extra_ms:.6f}",
                "total_ms": f"{total_ms:.6f}",
                "score": f"{best_score:.6f}",
                "area_ratio": f"{feat['area_ratio']:.6f}",
                "height_cov": f"{feat['height_cov']:.6f}",
                "median_width": f"{feat['median_width']:.6f}",
                "thin_rows": f"{feat['thin_rows']:.6f}",
            }
        )

    with open(folder / "metrics.csv", "w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "image",
                "chosen",
                "fallback_used",
                "base_ms",
                "extra_ms",
                "total_ms",
                "score",
                "area_ratio",
                "height_cov",
                "median_width",
                "thin_rows",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    save_contact_sheet(folder, overlays)

    totals = np.array([float(r["total_ms"]) for r in rows], dtype=float)
    fallback_count = sum(int(r["fallback_used"]) for r in rows)
    choice_counts: dict[str, int] = {}
    for r in rows:
        choice_counts[r["chosen"]] = choice_counts.get(r["chosen"], 0) + 1
    print(
        "cascade_v2",
        "mean",
        round(float(totals.mean()), 2),
        "p90",
        round(float(np.percentile(totals, 90)), 2),
        "max",
        round(float(totals.max()), 2),
        "fallback_count",
        fallback_count,
        choice_counts,
    )


if __name__ == "__main__":
    run()
