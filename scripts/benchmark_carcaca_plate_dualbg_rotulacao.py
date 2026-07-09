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
OUT_ROOT = ROOT / "resultados_debug_carcaca_revisao_2026-03-24" / "benchmark_carcaca_plate_dualbg_rotulacao"
BASE_SCRIPT = ROOT / "scripts" / "testar_percentual_gordura.py"

CONTACT_W = 120
CONTACT_H = 220
CONTACT_COLS = 4


def load_base_module():
    spec = importlib.util.spec_from_file_location("prima_tp_plate_dualbg", BASE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BASE = load_base_module()


def load_image(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rgb, _, rgb_u8 = BASE.carregar_arrays(path)
    return rgb.astype(np.uint8), np.asarray(rgb_u8, dtype=np.uint8)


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


def rowwise_bg_distance(lab: np.ndarray, texture: np.ndarray, sample_slice: slice, tex_weight: float) -> tuple[np.ndarray, np.ndarray]:
    sample = lab[:, sample_slice, :].astype(np.float32)
    row_med = np.median(sample, axis=1)
    diff = np.abs(lab.astype(np.float32) - row_med[:, None, :])
    dist = diff[..., 0] + (0.7 * diff[..., 1]) + (0.7 * diff[..., 2]) + (tex_weight * texture)

    sample_dist = dist[:, sample_slice]
    row_thr = np.median(sample_dist, axis=1) + (1.8 * np.std(sample_dist, axis=1)) + 6.0
    return dist.astype(np.float32), row_thr.astype(np.float32)


def smooth_boundaries(left: np.ndarray, right: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    left = ndi.gaussian_filter1d(left.astype(np.float32), sigma=sigma, mode="nearest")
    right = ndi.gaussian_filter1d(right.astype(np.float32), sigma=sigma, mode="nearest")
    right = np.maximum(right, left + 2.0)
    return left, right


def best_boundary_from_runs(
    peak: int,
    start: int,
    end: int,
    bg_mask: np.ndarray,
    edge_row: np.ndarray,
    score_row: np.ndarray,
    run: int,
    side: str,
) -> int:
    if side == "left":
        best_col = start
        best_score = -1e9
        for col in range(max(start + run, start), peak):
            if np.all(bg_mask[col - run : col]):
                cand = (1.4 * edge_row[col]) + score_row[min(col + 1, score_row.shape[0] - 1)]
                if cand > best_score:
                    best_score = cand
                    best_col = col
        return best_col

    best_col = end
    best_score = -1e9
    upper = min(end - run, bg_mask.shape[0] - run - 1)
    for col in range(peak, upper + 1):
        if np.all(bg_mask[col + 1 : col + 1 + run]):
            cand = (1.6 * edge_row[col]) + score_row[col]
            if cand > best_score:
                best_score = cand
                best_col = col
    return best_col


def segment_plate_dualbg(rgb: np.ndarray, params: dict[str, float]) -> tuple[np.ndarray, dict[str, np.ndarray | int]]:
    ds = int(params["downsample"])
    rgb_small = rgb[::ds, ::ds]
    lab = cv2.cvtColor(rgb_small[..., ::-1], cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(rgb_small[..., ::-1], cv2.COLOR_BGR2GRAY).astype(np.float32)

    h, w = gray.shape
    left_sample_w = max(4, int(round(w * params["left_sample_width_frac"])))
    plate_left, bright_x, plate_sample_left = infer_plate_columns(gray, params)
    plate_sample_w = max(3, int(round(w * params["plate_sample_width_frac"])))
    plate_sample_right = min(w, plate_sample_left + plate_sample_w)

    blur = ndi.gaussian_filter(gray, sigma=params["texture_sigma"], mode="nearest")
    texture = np.abs(gray - blur)
    texture = ndi.gaussian_filter(texture, sigma=0.8, mode="nearest")
    edge_x = np.abs(np.diff(gray, axis=1, append=gray[:, -1:]))
    edge_x = ndi.gaussian_filter(edge_x, sigma=(0.8, 1.0), mode="nearest")

    left_dist, left_thr = rowwise_bg_distance(lab, texture, slice(0, left_sample_w), params["left_tex_weight"])
    plate_dist, plate_thr = rowwise_bg_distance(
        lab, texture, slice(plate_sample_left, plate_sample_right), params["plate_tex_weight"]
    )

    score = np.minimum(left_dist - left_thr[:, None], plate_dist - plate_thr[:, None])
    score = ndi.gaussian_filter(score, sigma=(0.8, 1.0), mode="nearest")

    x = np.arange(w, dtype=np.float32)
    allowed_left = int(round(w * params["allowed_left_frac"]))
    allowed_right = max(plate_left + 1, bright_x - int(round(w * params["bright_margin_frac"] * w)))
    search_mask = (x >= allowed_left) & (x <= allowed_right)
    score[:, ~search_mask] = -9999.0

    left_boundary = np.zeros(h, dtype=np.float32)
    right_boundary = np.full(h, w - 1, dtype=np.float32)
    run = max(2, int(round(w * params["run_frac"])))

    for row in range(h):
        row_score = score[row]
        peak = int(np.argmax(row_score))
        peak = int(np.clip(peak, allowed_left + 2, allowed_right - 2))

        bg_left = (left_dist[row] <= left_thr[row]) | (texture[row] <= params["left_tex_floor"])
        bg_plate = (plate_dist[row] <= plate_thr[row]) | (texture[row] <= params["plate_tex_floor"])

        left_cut = best_boundary_from_runs(
            peak=peak,
            start=allowed_left,
            end=peak,
            bg_mask=bg_left,
            edge_row=edge_x[row],
            score_row=row_score,
            run=run,
            side="left",
        )

        right_cut = best_boundary_from_runs(
            peak=max(peak, plate_left - 1),
            start=peak,
            end=allowed_right,
            bg_mask=bg_plate,
            edge_row=edge_x[row],
            score_row=row_score,
            run=run,
            side="right",
        )

        left_boundary[row] = float(np.clip(left_cut, allowed_left, allowed_right - 2))
        right_boundary[row] = float(np.clip(right_cut, left_boundary[row] + 2, allowed_right))

    left_boundary, right_boundary = smooth_boundaries(left_boundary, right_boundary, sigma=params["row_sigma"])

    mask = np.zeros((h, w), dtype=bool)
    for row in range(h):
        lcol = int(round(left_boundary[row]))
        rcol = int(round(right_boundary[row]))
        mask[row, lcol : rcol + 1] = True

    confidence = score > params["min_score"]
    envelope = ndi.binary_dilation(mask, iterations=2)
    mask = ndi.binary_propagation(mask & confidence, mask=(envelope | mask))
    mask = finalize_mask(mask)

    debug = {
        "plate_left": plate_left,
        "bright_x": bright_x,
        "plate_sample_left": plate_sample_left,
        "left_boundary": left_boundary,
        "right_boundary": right_boundary,
        "plate_zone": np.zeros((h, w), dtype=bool),
        "plate_sample": np.zeros((h, w), dtype=bool),
    }
    debug["plate_zone"][:, plate_left:bright_x] = True
    debug["plate_sample"][:, plate_sample_left:plate_sample_right] = True
    return BASE.resize_mask_nearest(mask, rgb.shape[:2]) if ds > 1 else mask, debug


def overlay_image(rgb_u8: np.ndarray, mask: np.ndarray, debug: dict[str, np.ndarray | int], ds: int) -> Image.Image:
    base = rgb_u8.copy()
    mask_u8 = (mask.astype(np.uint8) * 255)
    overlay = base.copy()
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 0, 0), thickness=3)

    plate_left = int(debug["plate_left"]) * ds
    bright_x = int(debug["bright_x"]) * ds
    sample_left = int(debug["plate_sample_left"]) * ds
    cv2.rectangle(overlay, (plate_left, 0), (bright_x, overlay.shape[0] - 1), (0, 0, 255), 1)
    cv2.rectangle(overlay, (sample_left, 0), (min(sample_left + 4 * ds, overlay.shape[1] - 1), overlay.shape[0] - 1), (255, 180, 0), 1)

    dim = (base * 0.65).astype(np.uint8)
    return Image.fromarray(np.where(mask_u8[..., None] > 0, overlay, dim))


def save_debug_masks(folder: Path, stem: str, mask: np.ndarray, debug: dict[str, np.ndarray | int], ds: int) -> None:
    Image.fromarray((mask.astype(np.uint8) * 255)).save(folder / f"{stem}__mask.png")
    plate_zone = BASE.resize_mask_nearest(debug["plate_zone"], mask.shape) if ds > 1 else debug["plate_zone"]
    plate_sample = BASE.resize_mask_nearest(debug["plate_sample"], mask.shape) if ds > 1 else debug["plate_sample"]
    Image.fromarray((plate_zone.astype(np.uint8) * 255)).save(folder / f"{stem}__plate_zone.png")
    Image.fromarray((plate_sample.astype(np.uint8) * 255)).save(folder / f"{stem}__plate_sample.png")


def run_variant(name: str, params: dict[str, float]) -> None:
    folder = OUT_ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    overlays = []
    ds = int(params["downsample"])

    for path in sorted(IMAGES_DIR.glob("*.jpg")):
        rgb, rgb_u8 = load_image(path)
        start = time.perf_counter()
        mask, debug = segment_plate_dualbg(rgb, params)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        save_debug_masks(folder, path.stem, mask, debug, ds)
        overlay = overlay_image(rgb_u8, mask, debug, ds)
        overlay.save(folder / f"{path.stem}__overlay.png")
        overlays.append((path.stem.split("_")[-1][:10], overlay))
        rows.append(
            {
                "image": path.name,
                "elapsed_ms": f"{elapsed_ms:.6f}",
                "area_px": int(mask.sum()),
                "plate_left_ds": int(debug["plate_left"]),
                "bright_x_ds": int(debug["bright_x"]),
            }
        )

    with open(folder / "metrics.csv", "w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["image", "elapsed_ms", "area_px", "plate_left_ds", "bright_x_ds"],
        )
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
        "dualbg_v1_ds3": {
            "downsample": 3,
            "bright_search_start": 0.72,
            "bright_search_end": 0.97,
            "bright_std_weight": 1.6,
            "plate_tex_percentile": 40.0,
            "plate_dark_percentile": 55.0,
            "plate_max_width_frac": 0.30,
            "plate_run_frac": 0.03,
            "plate_sample_width_frac": 0.035,
            "left_sample_width_frac": 0.09,
            "texture_sigma": 2.0,
            "left_tex_weight": 1.0,
            "plate_tex_weight": 1.4,
            "allowed_left_frac": 0.04,
            "bright_margin_frac": 0.01,
            "run_frac": 0.025,
            "left_tex_floor": 2.0,
            "plate_tex_floor": 1.5,
            "row_sigma": 2.2,
            "min_score": -2.0,
        },
        "dualbg_v2_ds2": {
            "downsample": 2,
            "bright_search_start": 0.72,
            "bright_search_end": 0.97,
            "bright_std_weight": 1.6,
            "plate_tex_percentile": 40.0,
            "plate_dark_percentile": 55.0,
            "plate_max_width_frac": 0.30,
            "plate_run_frac": 0.03,
            "plate_sample_width_frac": 0.035,
            "left_sample_width_frac": 0.09,
            "texture_sigma": 2.2,
            "left_tex_weight": 1.1,
            "plate_tex_weight": 1.5,
            "allowed_left_frac": 0.04,
            "bright_margin_frac": 0.01,
            "run_frac": 0.025,
            "left_tex_floor": 2.0,
            "plate_tex_floor": 1.5,
            "row_sigma": 2.5,
            "min_score": -1.5,
        },
        "dualbg_edge_v3_ds3": {
            "downsample": 3,
            "bright_search_start": 0.72,
            "bright_search_end": 0.97,
            "bright_std_weight": 1.6,
            "plate_tex_percentile": 40.0,
            "plate_dark_percentile": 55.0,
            "plate_max_width_frac": 0.30,
            "plate_run_frac": 0.03,
            "plate_sample_width_frac": 0.035,
            "left_sample_width_frac": 0.09,
            "texture_sigma": 2.0,
            "left_tex_weight": 1.0,
            "plate_tex_weight": 1.5,
            "allowed_left_frac": 0.04,
            "bright_margin_frac": 0.01,
            "run_frac": 0.03,
            "left_tex_floor": 2.0,
            "plate_tex_floor": 1.6,
            "row_sigma": 3.2,
            "min_score": -2.0,
        },
    }

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for name, params in variants.items():
        run_variant(name, params)


if __name__ == "__main__":
    main()
