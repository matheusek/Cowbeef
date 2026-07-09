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
OUT_ROOT = ROOT / "resultados_debug_carcaca_revisao_2026-03-24" / "benchmark_carcaca_s_rotulacao"
BASE_SCRIPT = ROOT / "scripts" / "testar_percentual_gordura.py"

CONTACT_W = 120
CONTACT_H = 220
CONTACT_COLS = 4
VERTICAL_STRUCT = np.ones((7, 2), dtype=bool)


def load_base_module():
    spec = importlib.util.spec_from_file_location("prima_tp_sbench", BASE_SCRIPT)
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
    scores = (np.abs(centers[:, 1] - cx) * 1.5) + (np.abs(centers[:, 0] - cy) * 0.05) - (areas * 0.001)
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


def right_limit_from_s(s_channel: np.ndarray, low_quantile: float, smooth_sigma: float) -> np.ndarray:
    h, w = s_channel.shape
    right_edge = max(8, int(round(w * 0.10)))
    right_low = np.percentile(s_channel[:, w - right_edge :], low_quantile, axis=1).astype(np.float32)
    right_low = ndi.gaussian_filter1d(right_low, sigma=smooth_sigma, mode="nearest")
    right_limit = np.full(h, w - 1, dtype=np.float32)
    x = np.arange(w, dtype=np.float32)
    for row in range(h):
        low_band = s_channel[row] <= (right_low[row] + 2.0)
        run = 0
        cut = w - 1
        for col in range(w - 1, -1, -1):
            if low_band[col]:
                run += 1
                if run >= max(5, int(round(w * 0.03))):
                    cut = col
            else:
                if run >= max(5, int(round(w * 0.03))):
                    break
                run = 0
        right_limit[row] = float(cut)
    right_limit = ndi.gaussian_filter1d(right_limit, sigma=smooth_sigma, mode="nearest")
    return right_limit


def segment_s(rgb: np.ndarray, params: dict[str, float]) -> np.ndarray:
    ds = int(params["downsample"])
    rgb_small = rgb[::ds, ::ds]
    hsv_small = cv2.cvtColor(rgb_small[..., ::-1], cv2.COLOR_BGR2HSV)
    s = hsv_small[..., 1].astype(np.float32)

    h, w = s.shape
    left_edge = max(8, int(round(w * 0.08)))
    left_s = np.median(s[:, :left_edge], axis=1).astype(np.float32)
    left_s = ndi.gaussian_filter1d(left_s, sigma=3.0, mode="nearest")
    right_limit = right_limit_from_s(s, low_quantile=params["right_low_quantile"], smooth_sigma=3.0)

    x = np.arange(w, dtype=np.float32)[None, :]
    x_gate = (x >= (w * 0.04)) & (x <= (w * 0.92))
    left_of_right = x <= (right_limit[:, None] - params["right_margin"])

    core = (
        x_gate
        & left_of_right
        & (x >= (w * params["seed_left_frac"]))
        & (x <= (w * params["seed_right_frac"]))
        & (s > (left_s[:, None] + params["core_s_delta"]))
    )
    core = ndi.binary_opening(core, structure=VERTICAL_STRUCT)
    core = central_component(core)

    cover = (
        x_gate
        & left_of_right
        & (s > (left_s[:, None] + params["cover_s_delta"]))
    )
    cover = ndi.binary_opening(cover, iterations=1)
    cover = ndi.binary_closing(cover, iterations=2)

    grown = core.copy()
    if core.any():
        grown = ndi.binary_propagation(ndi.binary_dilation(core, iterations=1), mask=(cover | core))
    else:
        grown = cover

    if params["recall_s_delta"] > 0:
        recall = x_gate & left_of_right & (s > (left_s[:, None] + params["recall_s_delta"]))
        envelope = ndi.binary_dilation(grown, iterations=3)
        grown = ndi.binary_propagation(grown, mask=(recall & envelope) | grown)

    grown = finalize_mask(grown)

    dist = ndi.distance_transform_edt(grown)
    right_seed = np.zeros_like(grown, dtype=bool)
    xmap = np.broadcast_to(np.arange(w, dtype=np.float32)[None, :], grown.shape)
    for row in range(h):
        cut = int(max(0, min(w - 1, np.floor(right_limit[row] - 2.0))))
        right_seed[row, cut:] = grown[row, cut:]
    prune_mask = grown & ((dist < params["thin_dist"]) | (xmap >= (right_limit[:, None] - 3.0)))
    artifact = ndi.binary_propagation(right_seed, mask=prune_mask)
    grown = finalize_mask(grown & ~artifact)

    return BASE.resize_mask_nearest(grown, rgb.shape[:2]) if ds > 1 else grown


def overlay_image(rgb_u8: np.ndarray, mask: np.ndarray) -> Image.Image:
    base = rgb_u8.copy()
    mask_u8 = (mask.astype(np.uint8) * 255)
    overlay = base.copy()
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 0, 0), thickness=3)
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
    for path in sorted(IMAGES_DIR.glob("*.jpg")):
        rgb, rgb_u8 = load_image(path)
        start = time.perf_counter()
        mask = segment_s(rgb, params)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        Image.fromarray((mask.astype(np.uint8) * 255)).save(folder / f"{path.stem}__mask.png")
        overlay = overlay_image(rgb_u8, mask)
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
        "s_v1_ds2": {
            "downsample": 2,
            "right_low_quantile": 35.0,
            "right_margin": 4.0,
            "seed_left_frac": 0.12,
            "seed_right_frac": 0.80,
            "core_s_delta": 18.0,
            "cover_s_delta": 8.0,
            "recall_s_delta": 4.0,
            "thin_dist": 4.5,
        },
        "s_v2_ds3": {
            "downsample": 3,
            "right_low_quantile": 35.0,
            "right_margin": 4.0,
            "seed_left_frac": 0.12,
            "seed_right_frac": 0.80,
            "core_s_delta": 18.0,
            "cover_s_delta": 8.0,
            "recall_s_delta": 4.0,
            "thin_dist": 4.5,
        },
        "s_v3_ds3_relax": {
            "downsample": 3,
            "right_low_quantile": 40.0,
            "right_margin": 5.0,
            "seed_left_frac": 0.10,
            "seed_right_frac": 0.82,
            "core_s_delta": 14.0,
            "cover_s_delta": 6.0,
            "recall_s_delta": 2.0,
            "thin_dist": 5.0,
        },
    }

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for name, params in variants.items():
        run_variant(name, params)


if __name__ == "__main__":
    main()
