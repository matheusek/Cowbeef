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
from scipy import ndimage as ndi


ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = ROOT / "rotulacao_manual_orientacao_15_2026-03-17" / "lote_focado_atipicos_100_2026-03-17" / "imagens"
OUT_ROOT = ROOT / "resultados_debug_carcaca_revisao_2026-03-24" / "benchmark_carcaca_refino_borda_atipicos"
GRABCUT_SCRIPT = ROOT / "scripts" / "benchmark_carcaca_grabcut_plate_seed_atipicos.py"

CONTACT_W = 120
CONTACT_H = 220
CONTACT_COLS = 5


def load_grabcut_module():
    spec = importlib.util.spec_from_file_location("prima_refino_gc", GRABCUT_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GC = load_grabcut_module()


RGB_PARAMS = {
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


def load_image(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Falha ao carregar {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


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


def smooth_mask(mask: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    out = cv2.morphologyEx((mask.astype(np.uint8) * 255), cv2.MORPH_CLOSE, kernel)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel)
    return out > 0


def boundary_score_right(gray_row: np.ndarray, plate_ref: float, c: int) -> float:
    inside = float(np.mean(gray_row[max(0, c - 2) : c + 1]))
    outside = float(np.mean(gray_row[c + 1 : min(gray_row.shape[0], c + 4)]))
    grad = abs(inside - outside)
    plate_sep = abs(inside - plate_ref) - abs(outside - plate_ref)
    return (1.2 * plate_sep) + grad


def boundary_score_left(gray_row: np.ndarray, left_ref: float, c: int) -> float:
    outside = float(np.mean(gray_row[max(0, c - 3) : c]))
    inside = float(np.mean(gray_row[c : min(gray_row.shape[0], c + 3)]))
    grad = abs(inside - outside)
    bg_sep = abs(inside - left_ref) - abs(outside - left_ref)
    return (1.2 * bg_sep) + grad


def refine_boundaries(rgb: np.ndarray, base_mask: np.ndarray, params: dict[str, float]) -> np.ndarray:
    ds = int(params["downsample"])
    rgb_small = rgb[::ds, ::ds]
    gray = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape

    plate_left, bright_x, plate_sample_left = GC.infer_plate_columns(gray, params)
    crop_left = int(round(w * params["crop_left_frac"]))
    crop_right = min(w, bright_x + max(3, int(round(w * params["crop_right_pad_frac"] * w))))
    gray_crop = gray[:, crop_left:crop_right]
    ch, cw = gray_crop.shape
    mask_small = cv2.resize(base_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    mask_crop = mask_small[:, crop_left:crop_right]

    left_bg_w = max(3, int(round(cw * params["left_bg_frac"])))
    plate_left_c = max(0, plate_left - crop_left)
    sample_left_c = max(0, min(cw - 1, plate_sample_left - crop_left))
    sample_right_c = max(sample_left_c + 2, min(cw, max(plate_left_c, bright_x - crop_left)))

    row_has = mask_crop.any(axis=1)
    if not row_has.any():
        return base_mask

    lefts = np.zeros(ch, dtype=np.float32)
    rights = np.full(ch, cw - 1, dtype=np.float32)

    for row in range(ch):
        if not row_has[row]:
            continue
        xs = np.where(mask_crop[row])[0]
        current_left = int(xs[0])
        current_right = int(xs[-1])
        left_ref = float(np.median(gray_crop[row, :left_bg_w]))
        if sample_right_c > sample_left_c:
            plate_ref = float(np.median(gray_crop[row, sample_left_c:sample_right_c]))
        else:
            plate_ref = float(np.median(gray_crop[row, max(cw - left_bg_w, 0) :]))

        left_start = max(2, current_left - int(round(cw * 0.20)))
        left_end = min(current_left + 1, current_right - 4)
        best_left = current_left
        best_left_score = -1e9
        for c in range(left_start, left_end):
            s = boundary_score_left(gray_crop[row], left_ref, c)
            if s > best_left_score:
                best_left_score = s
                best_left = c

        right_start = max(best_left + 4, current_right - 2)
        right_end = min(max(right_start + 1, plate_left_c - 1), cw - 4)
        best_right = current_right
        best_right_score = -1e9
        for c in range(right_start, right_end):
            s = boundary_score_right(gray_crop[row], plate_ref, c)
            if s > best_right_score:
                best_right_score = s
                best_right = c

        lefts[row] = best_left
        rights[row] = max(best_right, best_left + 3)

    valid_rows = np.where(row_has)[0]
    lefts[valid_rows] = ndi.gaussian_filter1d(lefts[valid_rows], sigma=2.2, mode="nearest")
    rights[valid_rows] = ndi.gaussian_filter1d(rights[valid_rows], sigma=2.2, mode="nearest")

    refined_crop = np.zeros_like(mask_crop, dtype=bool)
    for row in valid_rows:
        lcol = int(np.clip(round(lefts[row]), 0, cw - 2))
        rcol = int(np.clip(round(rights[row]), lcol + 2, cw - 1))
        refined_crop[row, lcol : rcol + 1] = True

    refined_crop = ndi.binary_closing(refined_crop, iterations=2)
    refined_crop = ndi.binary_fill_holes(refined_crop)
    refined_crop = smooth_mask(refined_crop)

    refined_full = np.zeros((h, w), dtype=bool)
    refined_full[:, crop_left:crop_right] = refined_crop
    return cv2.resize(refined_full.astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST) > 0


def mask_features(mask: np.ndarray) -> dict[str, float]:
    h, w = mask.shape
    if not mask.any():
        return {"area_ratio": 0.0, "height_cov": 0.0, "median_width": 0.0, "right_touch": 1.0}
    ys, xs = np.where(mask)
    row_has = mask.any(axis=1)
    widths = mask[row_has].sum(axis=1).astype(np.float32)
    x_right = w - 1 - np.argmax(mask[:, ::-1], axis=1)
    valid = row_has
    return {
        "area_ratio": float(mask.sum() / (h * w)),
        "height_cov": float((ys.max() - ys.min() + 1) / h),
        "median_width": float(np.median(widths) / w),
        "right_touch": float(np.mean(x_right[valid] >= (w - 2))) if valid.any() else 1.0,
    }


def score_mask(mask: np.ndarray) -> float:
    f = mask_features(mask)
    if f["area_ratio"] <= 0:
        return -1e9
    score = 0.0
    score += 2.2 * min(f["height_cov"], 0.95)
    score += 2.5 * min(f["median_width"] / 0.28, 1.0)
    score -= 2.2 * max(0.0, 0.12 - f["area_ratio"]) / 0.12
    score -= 1.8 * max(0.0, f["right_touch"] - 0.18) / 0.82
    return score


def overlay_image(rgb: np.ndarray, mask: np.ndarray, label: str) -> Image.Image:
    base = rgb.copy()
    mask_u8 = (mask.astype(np.uint8) * 255)
    overlay = base.copy()
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 0, 0), thickness=3)
    dim = (base * 0.65).astype(np.uint8)
    img = Image.fromarray(np.where(mask_u8[..., None] > 0, overlay, dim))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 170, 16), fill=(0, 0, 0))
    draw.text((3, 2), label, fill=(255, 255, 0))
    return img


def run() -> None:
    folder = OUT_ROOT / "refino_borda_v1"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    overlays = []

    for idx, path in enumerate(sorted(IMAGES_DIR.glob("*.jpg"))):
        rgb = load_image(path)
        t0 = time.perf_counter()
        base_mask, _ = GC.segment_variant(rgb, RGB_PARAMS)
        t_base = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        refined_mask = refine_boundaries(rgb, base_mask, RGB_PARAMS)
        t_refine = (time.perf_counter() - t0) * 1000.0

        s_base = score_mask(base_mask)
        s_refine = score_mask(refined_mask)
        chosen = "refined" if s_refine >= s_base else "base"
        best = refined_mask if s_refine >= s_base else base_mask

        Image.fromarray((base_mask.astype(np.uint8) * 255)).save(folder / f"{path.stem}__mask_base.png")
        Image.fromarray((refined_mask.astype(np.uint8) * 255)).save(folder / f"{path.stem}__mask_refined.png")
        overlay = overlay_image(rgb, best, f"{chosen} b={s_base:.2f} r={s_refine:.2f}")
        overlay.save(folder / f"{path.stem}__overlay.png")
        if idx < 100:
            overlays.append((path.stem.split("_")[-1][:10], overlay))

        rows.append(
            {
                "image": path.name,
                "chosen": chosen,
                "base_ms": f"{t_base:.6f}",
                "refine_ms": f"{t_refine:.6f}",
                "total_ms": f"{(t_base + t_refine):.6f}",
                "score_base": f"{s_base:.6f}",
                "score_refined": f"{s_refine:.6f}",
            }
        )

    with open(folder / "metrics.csv", "w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["image", "chosen", "base_ms", "refine_ms", "total_ms", "score_base", "score_refined"],
        )
        writer.writeheader()
        writer.writerows(rows)

    save_contact_sheet(folder, overlays)
    totals = np.array([float(r["total_ms"]) for r in rows], dtype=float)
    counts = {}
    for r in rows:
        counts[r["chosen"]] = counts.get(r["chosen"], 0) + 1
    print(
        "refino_borda_v1",
        "mean",
        round(float(totals.mean()), 2),
        "p90",
        round(float(np.percentile(totals, 90)), 2),
        "max",
        round(float(totals.max()), 2),
        counts,
    )


if __name__ == "__main__":
    run()
