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
OUT_ROOT = ROOT / "resultados_debug_carcaca_revisao_2026-03-24" / "benchmark_carcaca_hibrido_atipicos"
GRABCUT_SCRIPT = ROOT / "scripts" / "benchmark_carcaca_grabcut_plate_seed_atipicos.py"

CONTACT_W = 120
CONTACT_H = 220
CONTACT_COLS = 5


def load_grabcut_module():
    spec = importlib.util.spec_from_file_location("prima_grabcut_atip", GRABCUT_SCRIPT)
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

GRAY_SEEDMAP_PARAMS = {
    "use_gray": True,
    "seed_mode": "graydiff",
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
    "seed_left_frac": 0.12,
    "fg_diff_left": 18.0,
    "fg_diff_plate": 14.0,
    "seed_dilate": 2,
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


def contour_from_mask(mask: np.ndarray) -> np.ndarray | None:
    mask_u8 = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def smooth_mask(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    out = cv2.morphologyEx((mask.astype(np.uint8) * 255), cv2.MORPH_CLOSE, kernel)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel)
    return out > 0


def blend_masks(mask_a: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    inter = mask_a & mask_b
    union = mask_a | mask_b
    if inter.any():
        candidate = ndi.binary_dilation(inter, iterations=2)
        candidate = ndi.binary_propagation(candidate, mask=union)
        candidate = ndi.binary_fill_holes(candidate)
        return smooth_mask(candidate)
    return smooth_mask(union)


def lab_support_mask(rgb: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    x1 = 20
    x2 = max(x1 + 1, w - 40)
    roi = bgr[:, x1:x2]
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    _, a, b = cv2.split(lab)
    da = cv2.absdiff(a, np.full_like(a, 128))
    db = cv2.absdiff(b, np.full_like(b, 128))
    score = cv2.addWeighted(da, 0.5, db, 0.5, 0)
    score = cv2.GaussianBlur(score, (5, 5), 0)
    _, mask = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        areas = stats[:, cv2.CC_STAT_AREA].copy()
        areas[0] = 0
        keep = int(np.argmax(areas))
        mask = np.where(labels == keep, 255, 0).astype(np.uint8)
    full = np.zeros((h, w), dtype=bool)
    full[:, x1:x2] = mask > 0
    return full


def expand_with_support(base: np.ndarray, support_masks: list[np.ndarray]) -> np.ndarray:
    if not base.any():
        return base
    h, w = base.shape
    env = ndi.binary_dilation(base, structure=np.ones((31, 41), dtype=bool), iterations=1)
    extra = np.zeros_like(base, dtype=bool)
    for support in support_masks:
        keep = support & env
        if keep.any():
            labels, total = ndi.label(keep)
            if total > 0:
                for idx in range(1, total + 1):
                    comp = labels == idx
                    if np.any(ndi.binary_dilation(comp, iterations=2) & base):
                        extra |= comp
    out = base | extra
    out = ndi.binary_closing(out, iterations=2)
    out = ndi.binary_fill_holes(out)
    return smooth_mask(out)


def mask_features(mask: np.ndarray) -> dict[str, float]:
    h, w = mask.shape
    area = float(mask.sum())
    if area <= 0:
        return {
            "area_ratio": 0.0,
            "height_cov": 0.0,
            "median_width": 0.0,
            "max_width": 0.0,
            "thin_rows": 1.0,
            "left_touch": 1.0,
            "right_touch": 1.0,
            "bbox_fill": 0.0,
            "cx_norm": 0.0,
            "rows_active": 0.0,
        }

    ys, xs = np.where(mask)
    row_has = mask.any(axis=1)
    rows = np.where(row_has)[0]
    widths = mask[row_has].sum(axis=1).astype(np.float32)
    x_left = np.argmax(mask, axis=1)
    x_right = w - 1 - np.argmax(mask[:, ::-1], axis=1)
    valid = row_has

    height_cov = float((rows[-1] - rows[0] + 1) / h) if rows.size else 0.0
    median_width = float(np.median(widths) / w)
    max_width = float(widths.max() / w)
    thin_rows = float(np.mean(widths < (0.16 * w))) if widths.size else 1.0
    left_touch = float(np.mean(x_left[valid] <= 1)) if valid.any() else 1.0
    right_touch = float(np.mean(x_right[valid] >= (w - 2))) if valid.any() else 1.0
    bbox_area = float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
    bbox_fill = area / max(bbox_area, 1.0)
    cx_norm = float(xs.mean() / w)
    rows_active = float(np.mean(row_has))
    return {
        "area_ratio": area / (h * w),
        "height_cov": height_cov,
        "median_width": median_width,
        "max_width": max_width,
        "thin_rows": thin_rows,
        "left_touch": left_touch,
        "right_touch": right_touch,
        "bbox_fill": bbox_fill,
        "cx_norm": cx_norm,
        "rows_active": rows_active,
    }


def score_mask(mask: np.ndarray) -> float:
    f = mask_features(mask)
    if f["area_ratio"] <= 0:
        return -1e9

    score = 0.0
    score += 2.5 * min(f["height_cov"], 0.95)
    score += 2.0 * min(f["rows_active"], 0.95)
    score += 2.0 * min(f["median_width"] / 0.28, 1.0)
    score += 1.5 * min(f["max_width"] / 0.45, 1.0)
    score += 1.2 * min(f["bbox_fill"] / 0.55, 1.0)

    score -= 2.8 * max(0.0, 0.12 - f["area_ratio"]) / 0.12
    score -= 2.2 * max(0.0, f["thin_rows"] - 0.38) / 0.62
    score -= 1.8 * max(0.0, f["right_touch"] - 0.18) / 0.82
    score -= 0.8 * max(0.0, f["left_touch"] - 0.35) / 0.65
    score -= 1.0 * max(0.0, abs(f["cx_norm"] - 0.47) - 0.18) / 0.35
    score -= 1.0 * max(0.0, 0.18 - f["bbox_fill"]) / 0.18
    return score


def choose_mask(mask_rgb: np.ndarray, mask_gray: np.ndarray, mask_lab: np.ndarray) -> tuple[str, np.ndarray, float, float, dict[str, float]]:
    mask_rgb = smooth_mask(mask_rgb)
    mask_gray = smooth_mask(mask_gray)
    mask_blend = blend_masks(mask_rgb, mask_gray)
    mask_expand = expand_with_support(mask_rgb, [mask_gray, mask_lab])

    score_rgb = score_mask(mask_rgb)
    score_gray = score_mask(mask_gray)
    score_blend = score_mask(mask_blend)
    score_expand = score_mask(mask_expand)

    candidates = [
        ("rgb", mask_rgb, score_rgb),
        ("gray_seedmap", mask_gray, score_gray),
        ("blend", mask_blend, score_blend),
        ("expand", mask_expand, score_expand),
    ]
    best_name, best_mask, best_score = max(candidates, key=lambda item: item[2])
    second_score = sorted([score_rgb, score_gray, score_blend, score_expand], reverse=True)[1]
    return best_name, best_mask, best_score, second_score, {
        "rgb": score_rgb,
        "gray": score_gray,
        "blend": score_blend,
        "expand": score_expand,
    }


def overlay_image(rgb: np.ndarray, mask: np.ndarray, chosen: str, scores: dict[str, float]) -> Image.Image:
    base = rgb.copy()
    mask_u8 = (mask.astype(np.uint8) * 255)
    overlay = base.copy()
    contour = contour_from_mask(mask)
    if contour is not None:
        cv2.drawContours(overlay, [contour], -1, (255, 0, 0), thickness=3)
    dim = (base * 0.65).astype(np.uint8)
    canvas = np.where(mask_u8[..., None] > 0, overlay, dim)
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 215, 16), fill=(0, 0, 0))
    txt = f"{chosen} r={scores['rgb']:.2f} g={scores['gray']:.2f} b={scores['blend']:.2f} e={scores['expand']:.2f}"
    draw.text((3, 2), txt, fill=(255, 255, 0))
    return img


def run() -> None:
    folder = OUT_ROOT / "hybrid_auto_v1"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    overlays = []

    for idx, path in enumerate(sorted(IMAGES_DIR.glob("*.jpg"))):
        rgb = load_image(path)

        t0 = time.perf_counter()
        mask_rgb, _ = GC.segment_variant(rgb, RGB_PARAMS)
        t_rgb = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        mask_gray, _ = GC.segment_variant(rgb, GRAY_SEEDMAP_PARAMS)
        t_gray = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        mask_lab = lab_support_mask(rgb)
        t_lab = (time.perf_counter() - t0) * 1000.0

        chosen, mask_best, best_score, second_score, scores = choose_mask(mask_rgb, mask_gray, mask_lab)
        total_ms = t_rgb + t_gray + t_lab

        Image.fromarray((mask_rgb.astype(np.uint8) * 255)).save(folder / f"{path.stem}__mask_rgb.png")
        Image.fromarray((mask_gray.astype(np.uint8) * 255)).save(folder / f"{path.stem}__mask_gray.png")
        Image.fromarray((mask_lab.astype(np.uint8) * 255)).save(folder / f"{path.stem}__mask_lab.png")
        Image.fromarray((mask_best.astype(np.uint8) * 255)).save(folder / f"{path.stem}__mask_best.png")
        overlay = overlay_image(rgb, mask_best, chosen, scores)
        overlay.save(folder / f"{path.stem}__overlay.png")

        if idx < 100:
            overlays.append((path.stem.split("_")[-1][:10], overlay))

        feat = mask_features(mask_best)
        rows.append(
            {
                "image": path.name,
                "chosen": chosen,
                "rgb_ms": f"{t_rgb:.6f}",
                "gray_ms": f"{t_gray:.6f}",
                "lab_ms": f"{t_lab:.6f}",
                "total_ms": f"{total_ms:.6f}",
                "score_best": f"{best_score:.6f}",
                "score_second": f"{second_score:.6f}",
                "area_ratio": f"{feat['area_ratio']:.6f}",
                "height_cov": f"{feat['height_cov']:.6f}",
                "median_width": f"{feat['median_width']:.6f}",
                "thin_rows": f"{feat['thin_rows']:.6f}",
                "right_touch": f"{feat['right_touch']:.6f}",
            }
        )

    with open(folder / "metrics.csv", "w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "image",
                "chosen",
                "rgb_ms",
                "gray_ms",
                "lab_ms",
                "total_ms",
                "score_best",
                "score_second",
                "area_ratio",
                "height_cov",
                "median_width",
                "thin_rows",
                "right_touch",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    save_contact_sheet(folder, overlays)

    totals = np.array([float(r["total_ms"]) for r in rows], dtype=float)
    counts = {}
    for r in rows:
        counts[r["chosen"]] = counts.get(r["chosen"], 0) + 1
    print(
        "hybrid_auto_v1",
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
