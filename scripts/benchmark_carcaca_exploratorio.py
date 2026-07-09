from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGES_DIR = ROOT / "banco de dados" / "2026-03-27-resultados"
DEFAULT_OUTPUT_DIR = ROOT / "resultados_debug_carcaca_rotulacao_2026-03-30" / "benchmark_exploratorio_2026-03-27"
BASE_SCRIPT = ROOT / "scripts" / "testar_percentual_gordura.py"
OTSU_SCRIPT = ROOT / "scripts" / "benchmark_carcaca_otsu_plate_atipicos.py"
DUALBG_SCRIPT = ROOT / "scripts" / "benchmark_carcaca_plate_dualbg_rotulacao.py"
S_SCRIPT = ROOT / "scripts" / "benchmark_carcaca_s_rotulacao.py"

CONTACT_W = 120
CONTACT_H = 220
CONTACT_COLS = 4

OTSU_PARAMS = {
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
}

DUALBG_PARAMS = {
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
}

S_PARAMS = {
    "downsample": 3,
    "right_low_quantile": 40.0,
    "right_margin": 5.0,
    "seed_left_frac": 0.10,
    "seed_right_frac": 0.82,
    "core_s_delta": 14.0,
    "cover_s_delta": 6.0,
    "recall_s_delta": 2.0,
    "thin_dist": 5.0,
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BASE = load_module("prima_exp_base", BASE_SCRIPT)
OTSU = load_module("prima_exp_otsu", OTSU_SCRIPT)
DUALBG = load_module("prima_exp_dualbg", DUALBG_SCRIPT)
SSEG = load_module("prima_exp_s", S_SCRIPT)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", default=str(DEFAULT_IMAGES_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--sample-per-orientation", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260330)
    parser.add_argument("--input-list")
    parser.add_argument("--methods", nargs="*", default=None)
    return parser.parse_args()


def list_image_paths(images_dir: Path) -> list[Path]:
    paths = []
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        paths.extend(images_dir.glob(pattern))
    return sorted(paths, key=lambda path: path.name)


def orient_from_name(path: Path) -> str:
    stem = path.stem.upper()
    for suffix in ("-CE", "-CD", "-CV", "_CE", "_CD", "_CV"):
        if stem.endswith(suffix):
            return suffix[-2:]
    return "UNK"


def pick_inputs(args: argparse.Namespace) -> list[Path]:
    if args.input_list:
        items = [Path(line.strip()) for line in Path(args.input_list).read_text(encoding="utf-8").splitlines() if line.strip()]
        return items

    all_paths = list_image_paths(Path(args.images_dir))
    by_orient: dict[str, list[Path]] = {"CE": [], "CD": [], "CV": [], "UNK": []}
    for path in all_paths:
        by_orient.setdefault(orient_from_name(path), []).append(path)

    rng = random.Random(args.seed)
    selected: list[Path] = []
    for orient in ("CE", "CD", "CV"):
        bucket = by_orient.get(orient, [])
        if not bucket:
            continue
        sample_n = min(len(bucket), max(1, args.sample_per_orientation))
        selected.extend(sorted(rng.sample(bucket, sample_n), key=lambda path: path.name))
    return sorted(selected, key=lambda path: path.name)


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if xs.size == 0:
        return 0, 0, 0, 0
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def contour_overlay(rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
    base = rgb.astype(np.uint8).copy()
    mask_u8 = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlay = base.copy()
    cv2.drawContours(overlay, contours, -1, (70, 255, 140), thickness=3)
    dim = (base * 0.65).astype(np.uint8)
    composed = np.where(mask_u8[..., None] > 0, overlay, dim)
    bbox = mask_bbox(mask)
    if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
        cv2.rectangle(composed, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (255, 220, 70), 2)
    return Image.fromarray(composed)


def segment_bgdiff_band(rgb: np.ndarray, y: np.ndarray) -> np.ndarray:
    warm = (rgb[..., 0] - rgb[..., 2]) + (0.45 * (rgb[..., 1] - rgb[..., 2]))
    left_y, right_y, left_warm = BASE.calcular_medianas_laterais_por_linha(rgb, y)
    edge = max(8, int(round(y.shape[1] * BASE.CARCACA_LATERAL_EDGE_FRAC)))
    right_warm = np.median(warm[:, y.shape[1] - edge :], axis=1).astype(np.float32)
    right_warm = BASE.ndi.gaussian_filter1d(right_warm, sigma=BASE.CARCACA_LATERAL_SMOOTH_SIGMA, mode="nearest")
    right_limit = BASE.calcular_limite_faixa_clara_direita(y, right_y)

    y_mean = BASE.ndi.uniform_filter(y, size=9)
    y_mean2 = BASE.ndi.uniform_filter(y * y, size=9)
    y_std = np.sqrt(np.maximum(y_mean2 - (y_mean * y_mean), 0.0))

    dist_left = (0.55 * np.abs(y - left_y[:, None])) + (0.90 * np.abs(warm - left_warm[:, None])) + (0.45 * y_std)
    dist_right = (0.55 * np.abs(y - right_y[:, None])) + (0.90 * np.abs(warm - right_warm[:, None])) + (0.45 * y_std)
    score = np.minimum(dist_left, dist_right)

    h, w = y.shape
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    gate = (x_coords >= (w * 0.05)) & (x_coords <= (right_limit[:, None] - 3.0))
    candidate = gate & (score > 12.0) & ((y > 42.0) | (y_std > 4.0))
    seed = candidate & (score > 19.0) & (x_coords >= (w * 0.14)) & (x_coords <= (w * 0.82))
    seed = BASE.componente_central(BASE.ndi.binary_opening(seed, iterations=1))
    if not seed.any():
        return np.zeros_like(y, dtype=bool)

    mask = BASE.crescer_mascara_conectada(seed, candidate, dilation_iterations=1)
    if not mask.any():
        return mask
    mask = BASE.refinar_carcaca_por_roi(rgb, y, mask)
    return BASE.componente_central(mask)


def save_contact_sheet(folder: Path, overlays: list[tuple[str, Image.Image]]) -> None:
    if not overlays:
        return
    rows = math.ceil(len(overlays) / CONTACT_COLS)
    sheet = Image.new("RGB", (CONTACT_COLS * CONTACT_W, rows * CONTACT_H), (18, 18, 18))
    for idx, (label, image) in enumerate(overlays):
        thumb = image.resize((CONTACT_W, CONTACT_H))
        draw = ImageDraw.Draw(thumb)
        draw.rectangle((0, 0, CONTACT_W - 1, 16), fill=(0, 0, 0))
        draw.text((3, 2), label, fill=(255, 255, 255))
        x = (idx % CONTACT_COLS) * CONTACT_W
        y = (idx // CONTACT_COLS) * CONTACT_H
        sheet.paste(thumb, (x, y))
    sheet.save(folder / "contato_overlays.jpg", quality=90)


def run_method(method: str, rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    rgb_u8 = rgb.astype(np.uint8)
    if method == "grabcut_crop":
        return BASE.segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)
    if method == "bgdiff_band":
        return segment_bgdiff_band(rgb, y)
    if method == "watershed_lateral":
        return BASE.segmentar_carcaca_visualizacao_lateral(rgb, y)
    if method == "otsu_plate":
        mask, _ = OTSU.segment_variant(rgb_u8, OTSU_PARAMS)
        return mask
    if method == "dualbg_plate":
        mask, _ = DUALBG.segment_plate_dualbg(rgb_u8, DUALBG_PARAMS)
        return mask
    if method == "s_channel":
        return SSEG.segment_s(rgb_u8, S_PARAMS)
    raise ValueError(f"Metodo invalido: {method}")


def save_summary(rows: list[dict[str, object]], folder: Path) -> None:
    with (folder / "resumo.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["arquivo", "orientacao", "elapsed_ms", "carcaca_px", "area_ratio", "bbox_xyxy"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs = pick_inputs(args)
    if not inputs:
        raise FileNotFoundError("Nenhuma imagem encontrada para o benchmark exploratorio.")

    methods = [
        "grabcut_crop",
        "bgdiff_band",
        "watershed_lateral",
        "otsu_plate",
        "dualbg_plate",
        "s_channel",
    ]
    if args.methods:
        methods = args.methods

    for method in methods:
        method_dir = output_dir / method
        method_dir.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, object]] = []
        overlays: list[tuple[str, Image.Image]] = []
        for path in inputs:
            rgb, ycbcr, _ = BASE.carregar_arrays(path)
            y, cb, cr = [ycbcr[..., idx] for idx in range(3)]
            start = time.perf_counter()
            mask = run_method(method, rgb, y, cb, cr)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            overlay = contour_overlay(rgb, mask)
            overlay.save(method_dir / f"{path.stem}__overlay_contorno.png")
            overlays.append((path.stem.split("-")[-1], overlay))
            bbox = mask_bbox(mask)
            rows.append(
                {
                    "arquivo": path.name,
                    "orientacao": orient_from_name(path),
                    "elapsed_ms": f"{elapsed_ms:.3f}",
                    "carcaca_px": int(mask.sum()),
                    "area_ratio": f"{float(mask.sum()) / max(1, mask.shape[0] * mask.shape[1]):.6f}",
                    "bbox_xyxy": f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}",
                }
            )
        save_summary(rows, method_dir)
        save_contact_sheet(method_dir, overlays)


if __name__ == "__main__":
    main()
