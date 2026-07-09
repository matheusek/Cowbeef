from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = ROOT / "rotulacao_manual_orientacao_15_2026-03-17" / "lote_focado_atipicos_100_2026-03-17" / "imagens"
OUT_ROOT = ROOT / "resultados_debug_carcaca_revisao_2026-03-24" / "benchmark_carcaca_otsu_plate_atipicos"

CONTACT_W = 120
CONTACT_H = 220
CONTACT_COLS = 5


def load_image(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Falha ao carregar {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resize_mask_nearest(mask: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray:
    h, w = shape_hw
    return cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0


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
    scores = (np.abs(centers[:, 1] - cx) * 1.7) + (np.abs(centers[:, 0] - cy) * 0.08) - (areas * 0.0012)
    return labels == int(indices[int(np.argmin(scores))])


def finalize_mask(mask: np.ndarray, close_iters: int = 2) -> np.ndarray:
    if not mask.any():
        return mask.astype(bool)
    mask = ndi.binary_closing(mask, iterations=close_iters)
    mask = ndi.binary_fill_holes(mask)
    mask = central_component(mask)
    mask = ndi.binary_closing(mask, iterations=1)
    mask = ndi.binary_fill_holes(mask)
    return mask.astype(bool)


def infer_plate_columns(gray: np.ndarray, params: dict[str, float]) -> tuple[int, int]:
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
    return plate_left, bright_x


def otsu_mask(gray_crop: np.ndarray, fg_is_brighter: bool) -> np.ndarray:
    blur = cv2.GaussianBlur(gray_crop, (5, 5), 0)
    _, thr = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = thr > 0
    return mask if fg_is_brighter else ~mask


def segment_variant(rgb: np.ndarray, params: dict[str, float]) -> tuple[np.ndarray, dict[str, int]]:
    ds = int(params["downsample"])
    rgb_small = rgb[::ds, ::ds]
    gray = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    plate_left, bright_x = infer_plate_columns(gray.astype(np.float32), params)
    crop_left = int(round(w * params["crop_left_frac"]))
    crop_right = min(w, bright_x + max(3, int(round(w * params["crop_right_pad_frac"] * w))))
    gray_crop = gray[:, crop_left:crop_right]
    ch, cw = gray_crop.shape

    left_bg_w = max(3, int(round(cw * params["left_bg_frac"])))
    plate_left_c = max(0, plate_left - crop_left)
    bright_x_c = max(0, min(cw, bright_x - crop_left))
    valid_right = max(plate_left_c, bright_x_c - max(2, int(round(cw * 0.02))))

    search = np.zeros_like(gray_crop, dtype=bool)
    search[:, left_bg_w:valid_right] = True

    left_bg = np.median(gray_crop[:, :left_bg_w])
    plate_bg = np.median(gray_crop[:, max(plate_left_c, valid_right - 3) : max(valid_right, plate_left_c + 1)]) if valid_right > plate_left_c else np.median(gray_crop[:, -left_bg_w:])
    center_band = gray_crop[:, max(left_bg_w, int(round(cw * 0.28))) : max(left_bg_w + 1, min(valid_right, int(round(cw * 0.70))))]
    fg_ref = np.median(center_band) if center_band.size else np.median(gray_crop[:, left_bg_w:valid_right])
    bg_ref = 0.5 * (left_bg + plate_bg)
    fg_is_brighter = abs(fg_ref - bg_ref) < params["near_equal_delta"] or fg_ref >= bg_ref

    mask_crop = otsu_mask(gray_crop, fg_is_brighter)
    mask_crop &= search

    if params["use_diff_gate"]:
        diff_left = np.abs(gray_crop.astype(np.float32) - left_bg)
        diff_plate = np.abs(gray_crop.astype(np.float32) - plate_bg)
        gate = (diff_left >= params["diff_left_min"]) & (diff_plate >= params["diff_plate_min"])
        mask_crop &= gate

    mask_crop = ndi.binary_opening(mask_crop, iterations=1)
    mask_crop = ndi.binary_closing(mask_crop, iterations=int(params["close_iters"]))
    mask_crop = ndi.binary_fill_holes(mask_crop)

    if params["use_envelope"]:
        labels, total = ndi.label(mask_crop)
        if total > 0:
            areas = ndi.sum(mask_crop, labels, np.arange(1, total + 1))
            keep = int(np.argmax(areas)) + 1
            seed = labels == keep
            env = ndi.binary_dilation(seed, iterations=int(params["env_iters"]))
            gate = np.abs(gray_crop.astype(np.float32) - bg_ref) >= params["env_diff_min"]
            mask_crop = ndi.binary_propagation(seed, mask=env & gate)

    mask_crop = finalize_mask(mask_crop, close_iters=int(params["close_iters"]))
    full_mask = np.zeros((h, w), dtype=bool)
    full_mask[:, crop_left:crop_right] = mask_crop
    return resize_mask_nearest(full_mask, rgb.shape[:2]) if ds > 1 else full_mask, {
        "plate_left": plate_left,
        "bright_x": bright_x,
        "crop_left": crop_left,
        "crop_right": crop_right,
    }


def overlay_image(rgb: np.ndarray, mask: np.ndarray, debug: dict[str, int], ds: int) -> Image.Image:
    base = rgb.copy()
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


def run_variant(name: str, params: dict[str, float]) -> None:
    folder = OUT_ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    overlays = []

    for idx, path in enumerate(sorted(IMAGES_DIR.glob("*.jpg"))):
        rgb = load_image(path)
        start = time.perf_counter()
        mask, debug = segment_variant(rgb, params)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        Image.fromarray((mask.astype(np.uint8) * 255)).save(folder / f"{path.stem}__mask.png")
        overlay = overlay_image(rgb, mask, debug, int(params["downsample"]))
        overlay.save(folder / f"{path.stem}__overlay.png")
        if idx < 100:
            overlays.append((path.stem.split("_")[-1][:10], overlay))
        rows.append({"image": path.name, "elapsed_ms": f"{elapsed_ms:.6f}", "area_px": int(mask.sum())})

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
        "otsu_gray_ds3": {
            "downsample": 3,
            "bright_search_start": 0.72,
            "bright_search_end": 0.97,
            "bright_std_weight": 1.6,
            "plate_tex_percentile": 40.0,
            "plate_dark_percentile": 55.0,
            "plate_max_width_frac": 0.30,
            "plate_run_frac": 0.03,
            "crop_left_frac": 0.06,
            "crop_right_pad_frac": 0.02,
            "left_bg_frac": 0.10,
            "near_equal_delta": 10.0,
            "use_diff_gate": False,
            "diff_left_min": 14.0,
            "diff_plate_min": 12.0,
            "use_envelope": False,
            "env_iters": 10,
            "env_diff_min": 12.0,
            "close_iters": 2,
        },
        "otsu_gray_ds3_diffgate": {
            "downsample": 3,
            "bright_search_start": 0.72,
            "bright_search_end": 0.97,
            "bright_std_weight": 1.6,
            "plate_tex_percentile": 40.0,
            "plate_dark_percentile": 55.0,
            "plate_max_width_frac": 0.30,
            "plate_run_frac": 0.03,
            "crop_left_frac": 0.06,
            "crop_right_pad_frac": 0.02,
            "left_bg_frac": 0.10,
            "near_equal_delta": 10.0,
            "use_diff_gate": True,
            "diff_left_min": 12.0,
            "diff_plate_min": 10.0,
            "use_envelope": False,
            "env_iters": 10,
            "env_diff_min": 12.0,
            "close_iters": 2,
        },
        "otsu_gray_ds3_env": {
            "downsample": 3,
            "bright_search_start": 0.72,
            "bright_search_end": 0.97,
            "bright_std_weight": 1.6,
            "plate_tex_percentile": 40.0,
            "plate_dark_percentile": 55.0,
            "plate_max_width_frac": 0.30,
            "plate_run_frac": 0.03,
            "crop_left_frac": 0.06,
            "crop_right_pad_frac": 0.02,
            "left_bg_frac": 0.10,
            "near_equal_delta": 10.0,
            "use_diff_gate": True,
            "diff_left_min": 10.0,
            "diff_plate_min": 8.0,
            "use_envelope": True,
            "env_iters": 12,
            "env_diff_min": 10.0,
            "close_iters": 3,
        },
    }

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for name, params in variants.items():
        run_variant(name, params)


if __name__ == "__main__":
    main()
