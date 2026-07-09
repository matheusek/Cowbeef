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
IMAGES_DIR = ROOT / "rotulacao_manual_orientacao_15_2026-03-17" / "imagens"
OUT_ROOT = ROOT / "resultados_debug_carcaca_revisao_2026-03-24" / "benchmark_carcaca_grabcut_plate_seed_rotulacao"
BASE_SCRIPT = ROOT / "scripts" / "testar_percentual_gordura.py"

CONTACT_W = 120
CONTACT_H = 220
CONTACT_COLS = 4


def load_base_module():
    spec = importlib.util.spec_from_file_location("prima_tp_grabcut_plate_seed", BASE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BASE = load_base_module()


def load_image(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rgb, _, rgb_u8 = BASE.carregar_arrays(path)
    return rgb.astype(np.uint8), np.asarray(rgb_u8, dtype=np.uint8)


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


def central_component(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    labels, total = ndi.label(mask)
    if total == 0:
        return mask
    indices = np.arange(1, total + 1)
    centers = np.asarray(ndi.center_of_mass(mask, labels, indices), dtype=np.float32)
    areas = np.asarray(ndi.sum(mask, labels, indices), dtype=np.float32)
    h, w = mask.shape
    cx = w / 2.0
    cy = h / 2.0
    scores = (np.abs(centers[:, 1] - cx) * 1.8) + (np.abs(centers[:, 0] - cy) * 0.08) - (areas * 0.0012)
    return labels == int(indices[int(np.argmin(scores))])


def finalize_mask(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask.astype(bool)
    mask = ndi.binary_closing(mask, iterations=2)
    mask = ndi.binary_fill_holes(mask)
    mask = central_component(mask)
    mask = ndi.binary_closing(mask, iterations=1)
    mask = ndi.binary_fill_holes(mask)
    return mask.astype(bool)


def infer_plate_columns(gray: np.ndarray, params: dict[str, float]) -> tuple[int, int, int]:
    h, w = gray.shape
    x0 = int(round(w * params["bright_search_start"]))
    x1 = int(round(w * params["bright_search_end"]))
    region = gray[:, x0:x1]
    col_mean = np.mean(region, axis=0).astype(np.float32)
    col_std = np.std(region, axis=0).astype(np.float32)
    score = col_mean - (params["bright_std_weight"] * col_std)
    bright_rel = int(np.argmax(score))
    bright_x = x0 + bright_rel

    grad_x = np.abs(np.diff(gray.astype(np.float32), axis=1, prepend=gray[:, :1]))
    col_tex = np.mean(ndi.gaussian_filter1d(grad_x, sigma=1.0, axis=0, mode="nearest"), axis=0)
    col_dark = np.mean(gray, axis=0).astype(np.float32)
    plate_like = (
        (col_tex < np.percentile(col_tex, params["plate_tex_percentile"]))
        & (col_dark < np.percentile(col_dark, params["plate_dark_percentile"]))
    )

    plate_left = max(int(round(w * 0.45)), bright_x - int(round(w * params["plate_max_width_frac"])))
    run = 0
    needed = max(3, int(round(w * params["plate_run_frac"])))
    for col in range(max(plate_left, bright_x - 1), int(round(w * 0.40)), -1):
        if plate_like[col]:
            run += 1
            plate_left = col
            if run >= needed:
                continue
        else:
            if run >= needed:
                break
            run = 0

    sample_w = max(3, int(round(w * params["plate_sample_width_frac"])))
    sample_right = max(plate_left + sample_w, bright_x - 1)
    sample_left = max(plate_left, sample_right - sample_w)
    return plate_left, bright_x, sample_left


def segment_grabcut_plate_seed(rgb: np.ndarray, params: dict[str, float]) -> tuple[np.ndarray, dict[str, int]]:
    ds = int(params["downsample"])
    rgb_small = rgb[::ds, ::ds]
    gray = cv2.cvtColor(rgb_small[..., ::-1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape

    plate_left, bright_x, plate_sample_left = infer_plate_columns(gray, params)
    crop_left = int(round(w * params["crop_left_frac"]))
    crop_right = min(w, bright_x + max(3, int(round(w * params["crop_right_pad_frac"]))))
    crop = rgb_small[:, crop_left:crop_right]
    ch, cw = crop.shape[:2]

    mask = np.full((ch, cw), cv2.GC_PR_BGD, dtype=np.uint8)
    left_bg = max(3, int(round(cw * params["left_bg_frac"])))
    mask[:, :left_bg] = cv2.GC_BGD

    plate_left_c = max(0, plate_left - crop_left)
    bright_x_c = max(0, min(cw, bright_x - crop_left))
    sample_left_c = max(0, min(cw - 1, plate_sample_left - crop_left))
    sample_right_c = max(sample_left_c + 2, min(cw, bright_x_c))

    if bright_x_c > plate_left_c:
        mask[:, plate_left_c:bright_x_c] = cv2.GC_BGD
    if sample_right_c > sample_left_c:
        mask[:, sample_left_c:sample_right_c] = cv2.GC_BGD

    fg_left = max(left_bg + 2, int(round(cw * params["fg_left_frac"])))
    fg_right = min(max(fg_left + 8, plate_left_c - 2), int(round(cw * params["fg_right_frac"])))
    y0 = int(round(ch * params["fg_top_frac"]))
    y1 = int(round(ch * params["fg_bottom_frac"]))
    if fg_right > fg_left and y1 > y0:
        mask[y0:y1, fg_left:fg_right] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(crop[..., ::-1], mask, None, bgd_model, fgd_model, int(params["iterations"]), cv2.GC_INIT_WITH_MASK)

    small_mask = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
    small_mask = finalize_mask(small_mask)

    full_mask = np.zeros((h, w), dtype=bool)
    full_mask[:, crop_left:crop_right] = small_mask
    return BASE.resize_mask_nearest(full_mask, rgb.shape[:2]) if ds > 1 else full_mask, {
        "plate_left": plate_left,
        "bright_x": bright_x,
        "crop_left": crop_left,
        "crop_right": crop_right,
    }


def overlay_image(rgb_u8: np.ndarray, mask: np.ndarray, debug: dict[str, int], ds: int) -> Image.Image:
    base = rgb_u8.copy()
    mask_u8 = (mask.astype(np.uint8) * 255)
    overlay = base.copy()
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 0, 0), thickness=3)

    cv2.rectangle(
        overlay,
        (debug["crop_left"] * ds, 0),
        (min(debug["crop_right"] * ds, overlay.shape[1] - 1), overlay.shape[0] - 1),
        (255, 180, 0),
        1,
    )
    cv2.rectangle(
        overlay,
        (debug["plate_left"] * ds, 0),
        (min(debug["bright_x"] * ds, overlay.shape[1] - 1), overlay.shape[0] - 1),
        (0, 0, 255),
        1,
    )
    dim = (base * 0.65).astype(np.uint8)
    return Image.fromarray(np.where(mask_u8[..., None] > 0, overlay, dim))


def run_variant(name: str, params: dict[str, float]) -> None:
    folder = OUT_ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    overlays = []
    ds = int(params["downsample"])

    for path in sorted(IMAGES_DIR.glob("*.jpg")):
        rgb, rgb_u8 = load_image(path)
        start = time.perf_counter()
        mask, debug = segment_grabcut_plate_seed(rgb, params)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        Image.fromarray((mask.astype(np.uint8) * 255)).save(folder / f"{path.stem}__mask.png")
        overlay = overlay_image(rgb_u8, mask, debug, ds)
        overlay.save(folder / f"{path.stem}__overlay.png")
        overlays.append((path.stem.split("_")[-1][:10], overlay))
        rows.append(
            {
                "image": path.name,
                "elapsed_ms": f"{elapsed_ms:.6f}",
                "area_px": int(mask.sum()),
            }
        )

    with open(folder / "metrics.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image", "elapsed_ms", "area_px"])
        writer.writeheader()
        writer.writerows(rows)
    save_contact_sheet(folder, overlays)

    times = np.array([float(row["elapsed_ms"]) for row in rows], dtype=float)
    areas = np.array([int(row["area_px"]) for row in rows], dtype=float)
    print(
        name,
        "mean",
        round(float(times.mean()), 2),
        "p90",
        round(float(np.percentile(times, 90)), 2),
        "max",
        round(float(times.max()), 2),
        "min_area",
        int(areas.min()),
    )


def main() -> None:
    variants = {
        "grabcut_plate_seed_ds4_i1": {
            "downsample": 4,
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
        },
        "grabcut_plate_seed_ds5_i1": {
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
        },
    }

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for name, params in variants.items():
        run_variant(name, params)


if __name__ == "__main__":
    main()
