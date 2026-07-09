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
OUT_ROOT = ROOT / "resultados_debug_carcaca_revisao_2026-03-24" / "benchmark_carcaca_lsh_rotulacao"
BASE_SCRIPT = ROOT / "scripts" / "testar_percentual_gordura.py"

CONTACT_W = 120
CONTACT_H = 220
CONTACT_COLS = 4
VERTICAL_STRUCT = np.ones((7, 2), dtype=bool)


def load_base_module():
    spec = importlib.util.spec_from_file_location("prima_tp_lsh", BASE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BASE = load_base_module()


def load_image(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb, ycbcr, rgb_u8 = BASE.carregar_arrays(path)
    return rgb, ycbcr[..., 0], np.asarray(rgb_u8, dtype=np.uint8)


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


def segment_lsh(rgb: np.ndarray, params: dict[str, float]) -> np.ndarray:
    ds = int(params["downsample"])
    rgb_small = rgb[::ds, ::ds].astype(np.uint8)
    bgr_small = rgb_small[..., ::-1]
    y_small = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2YCrCb)[..., 0].astype(np.float32)
    hsv_small = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    lab_small = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2LAB)

    h = hsv_small[..., 0].astype(np.float32)
    s = hsv_small[..., 1].astype(np.float32)
    l = lab_small[..., 0].astype(np.float32)

    right_edge = max(8, int(round(y_small.shape[1] * 0.08)))
    right_y = np.median(y_small[:, y_small.shape[1] - right_edge :], axis=1).astype(np.float32)
    right_y = ndi.gaussian_filter1d(right_y, sigma=3.0, mode="nearest")
    left_l = np.median(l[:, :right_edge], axis=1).astype(np.float32)
    left_s = np.median(s[:, :right_edge], axis=1).astype(np.float32)
    left_l = ndi.gaussian_filter1d(left_l, sigma=3.0, mode="nearest")
    left_s = ndi.gaussian_filter1d(left_s, sigma=3.0, mode="nearest")
    right_limit = BASE.calcular_limite_faixa_clara_direita(y_small, right_y)

    rows, cols = y_small.shape
    x = np.arange(cols, dtype=np.float32)[None, :]
    left_of_bright = x <= (right_limit[:, None] - params["right_margin"])
    x_gate = (x >= (cols * 0.04)) & (x <= (cols * 0.90))
    tissue_hue = ((h <= params["hue_high"]) | (h >= params["hue_wrap"])) & (s >= params["seed_s_min"])

    core = (
        left_of_bright
        & x_gate
        & (x >= (cols * params["seed_left_frac"]))
        & (x <= (cols * params["seed_right_frac"]))
        & (l > (left_l[:, None] + params["core_l_delta"]))
        & (s > (left_s[:, None] + params["core_s_delta"]))
        & tissue_hue
    )
    core = ndi.binary_opening(core, structure=VERTICAL_STRUCT)
    core = central_component(core)

    cover = left_of_bright & x_gate & (
        (
            (l > (left_l[:, None] + params["cover_l_delta"]))
            & (s > (left_s[:, None] + params["cover_s_delta"]))
        )
        | (
            (l > (left_l[:, None] + params["bright_l_delta"]))
            & (s > (left_s[:, None] + params["bright_s_delta"]))
        )
        | (
            (s > (left_s[:, None] + params["hue_s_delta"]))
            & tissue_hue
        )
    )
    cover = ndi.binary_opening(cover, iterations=1)
    cover = ndi.binary_closing(cover, iterations=2)

    if core.any():
        grown = ndi.binary_propagation(ndi.binary_dilation(core, iterations=1), mask=(cover | core))
    else:
        grown = cover

    lower_recall = left_of_bright & x_gate & (
        (l > (left_l[:, None] + params["recall_l_delta"]))
        & (s > (left_s[:, None] + params["recall_s_delta"]))
    )
    envelope = ndi.binary_dilation(grown, iterations=3)
    grown = ndi.binary_propagation(grown, mask=(lower_recall & envelope) | grown)
    grown = finalize_mask(grown)

    dist = ndi.distance_transform_edt(grown)
    right_seed = np.zeros_like(grown, dtype=bool)
    xmap = np.broadcast_to(np.arange(cols, dtype=np.float32)[None, :], grown.shape)
    for row in range(rows):
        cut = int(max(0, min(cols - 1, np.floor(right_limit[row] - 2.0))))
        right_seed[row, cut:] = grown[row, cut:]
    prune_mask = grown & ((dist < params["thin_dist"]) | (xmap >= (right_limit[:, None] - 3.0)))
    artifact = ndi.binary_propagation(right_seed, mask=prune_mask)
    grown = finalize_mask(grown & ~artifact)

    return BASE.resize_mask_nearest(grown, rgb.shape[:2]) if ds > 1 else grown


def run_variant(name: str, params: dict[str, float]) -> None:
    folder = OUT_ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    overlays = []
    for path in sorted(IMAGES_DIR.glob("*.jpg")):
        rgb, _, rgb_u8 = load_image(path)
        start = time.perf_counter()
        mask = segment_lsh(rgb, params)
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
        "lsh_v1_ds2": {
            "downsample": 2,
            "right_margin": 5.0,
            "hue_high": 28.0,
            "hue_wrap": 165.0,
            "seed_s_min": 18.0,
            "seed_left_frac": 0.12,
            "seed_right_frac": 0.80,
            "core_l_delta": 12.0,
            "core_s_delta": 14.0,
            "cover_l_delta": 10.0,
            "cover_s_delta": 4.0,
            "bright_l_delta": 24.0,
            "bright_s_delta": 4.0,
            "hue_s_delta": 18.0,
            "recall_l_delta": 6.0,
            "recall_s_delta": 2.0,
            "thin_dist": 4.5,
        },
        "lsh_v2_ds3": {
            "downsample": 3,
            "right_margin": 5.0,
            "hue_high": 28.0,
            "hue_wrap": 165.0,
            "seed_s_min": 18.0,
            "seed_left_frac": 0.12,
            "seed_right_frac": 0.80,
            "core_l_delta": 12.0,
            "core_s_delta": 14.0,
            "cover_l_delta": 9.0,
            "cover_s_delta": 4.0,
            "bright_l_delta": 24.0,
            "bright_s_delta": 4.0,
            "hue_s_delta": 18.0,
            "recall_l_delta": 6.0,
            "recall_s_delta": 2.0,
            "thin_dist": 4.5,
        },
        "lsh_v3_ds3_relax": {
            "downsample": 3,
            "right_margin": 6.0,
            "hue_high": 30.0,
            "hue_wrap": 162.0,
            "seed_s_min": 16.0,
            "seed_left_frac": 0.10,
            "seed_right_frac": 0.82,
            "core_l_delta": 10.0,
            "core_s_delta": 12.0,
            "cover_l_delta": 7.0,
            "cover_s_delta": 2.0,
            "bright_l_delta": 20.0,
            "bright_s_delta": 2.0,
            "hue_s_delta": 14.0,
            "recall_l_delta": 5.0,
            "recall_s_delta": 1.0,
            "thin_dist": 5.0,
        },
    }

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for name, params in variants.items():
        run_variant(name, params)


if __name__ == "__main__":
    main()
