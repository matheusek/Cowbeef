from __future__ import annotations

import argparse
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
OUT_ROOT = ROOT / "resultados_debug_carcaca_revisao_2026-03-24" / "benchmark_carcaca_grabcut_plate_seed_atipicos"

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


def segment_variant(rgb: np.ndarray, params: dict[str, float]) -> tuple[np.ndarray, dict[str, int]]:
    ds = int(params["downsample"])
    rgb_small = rgb[::ds, ::ds]
    gray = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape

    plate_left, bright_x, plate_sample_left = infer_plate_columns(gray, params)
    crop_left = int(round(w * params["crop_left_frac"]))
    crop_right = min(w, bright_x + max(3, int(round(w * params["crop_right_pad_frac"] * w))))
    crop_rgb = rgb_small[:, crop_left:crop_right]
    ch, cw = crop_rgb.shape[:2]
    crop_gray_ref = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    if params["use_gray"]:
        crop_for_gc = np.repeat(crop_gray_ref[:, :, None].astype(np.uint8), 3, axis=2)
    else:
        crop_for_gc = crop_rgb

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

    if params.get("seed_mode", "band") == "graydiff":
        left_ref = np.median(crop_gray_ref[:, :left_bg], axis=1).astype(np.float32)
        plate_sample = crop_gray_ref[:, sample_left_c:sample_right_c]
        if plate_sample.shape[1] == 0:
            plate_sample = crop_gray_ref[:, max(plate_left_c - 2, 0) : max(plate_left_c + 1, 1)]
        plate_ref = np.median(plate_sample, axis=1).astype(np.float32)
        diff_left = np.abs(crop_gray_ref - left_ref[:, None])
        diff_plate = np.abs(crop_gray_ref - plate_ref[:, None])
        x = np.arange(cw, dtype=np.float32)[None, :]
        search = (x >= max(left_bg + 2, int(round(cw * params["seed_left_frac"])))) & (x <= max(left_bg + 6, plate_left_c - 2))
        seed = search & (diff_left >= params["fg_diff_left"]) & (diff_plate >= params["fg_diff_plate"])
        seed = ndi.binary_opening(seed, iterations=1)
        seed = ndi.binary_closing(seed, iterations=2)
        seed = ndi.binary_fill_holes(seed)
        if seed.any():
            labels, total = ndi.label(seed)
            if total > 0:
                areas = ndi.sum(seed, labels, np.arange(1, total + 1))
                keep = int(np.argmax(areas)) + 1
                seed = labels == keep
            seed = ndi.binary_dilation(seed, iterations=int(params["seed_dilate"]))
            mask[seed] = cv2.GC_FGD
        else:
            fg_left = max(left_bg + 2, int(round(cw * params["fg_left_frac"])))
            fg_right = min(max(fg_left + 8, plate_left_c - 2), int(round(cw * params["fg_right_frac"])))
            y0 = int(round(ch * params["fg_top_frac"]))
            y1 = int(round(ch * params["fg_bottom_frac"]))
            if fg_right > fg_left and y1 > y0:
                mask[y0:y1, fg_left:fg_right] = cv2.GC_FGD
    else:
        fg_left = max(left_bg + 2, int(round(cw * params["fg_left_frac"])))
        fg_right = min(max(fg_left + 8, plate_left_c - 2), int(round(cw * params["fg_right_frac"])))
        y0 = int(round(ch * params["fg_top_frac"]))
        y1 = int(round(ch * params["fg_bottom_frac"]))
        if fg_right > fg_left and y1 > y0:
            mask[y0:y1, fg_left:fg_right] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(
        crop_for_gc[..., ::-1],
        mask,
        None,
        bgd_model,
        fgd_model,
        int(params["iterations"]),
        cv2.GC_INIT_WITH_MASK,
    )

    small_mask = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
    small_mask = finalize_mask(small_mask)
    full_mask = np.zeros((h, w), dtype=bool)
    full_mask[:, crop_left:crop_right] = small_mask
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
    if not overlays:
        return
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


def list_image_paths(images_dir: Path) -> list[Path]:
    paths = []
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        paths.extend(images_dir.glob(pattern))
    return sorted({path.resolve(): path for path in paths}.values(), key=lambda path: path.name)


def run_variant(name: str, params: dict[str, float], image_paths: list[Path], out_root: Path) -> None:
    folder = out_root / name
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    overlays = []
    ds = int(params["downsample"])

    for idx, path in enumerate(image_paths):
        rgb = load_image(path)
        start = time.perf_counter()
        mask, debug = segment_variant(rgb, params)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        Image.fromarray((mask.astype(np.uint8) * 255)).save(folder / f"{path.stem}__mask.png")
        overlay = overlay_image(rgb, mask, debug, ds)
        overlay.save(folder / f"{path.stem}__overlay.png")
        if idx < 100:
            overlays.append((path.stem.split("_")[-1][:10], overlay))
        rows.append({"image": path.name, "elapsed_ms": f"{elapsed_ms:.6f}", "area_px": int(mask.sum())})

    with open(folder / "metrics.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image", "elapsed_ms", "area_px"])
        writer.writeheader()
        writer.writerows(rows)

    save_contact_sheet(folder, overlays)
    if not rows:
        print(name, "no_images")
        return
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark de segmentacao de carcaca com GrabCut crop+seed.")
    parser.add_argument("--images-dir", type=Path, default=IMAGES_DIR, help="Diretorio com as imagens de entrada.")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT, help="Diretorio base para saidas de debug.")
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Lista opcional de variantes para rodar. Se omitido, roda todas.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    variants = {
        "rgb_ds5_i1": {
            "use_gray": False,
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
        "gray_ds5_i1": {
            "use_gray": True,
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
        "gray_ds6_i1": {
            "use_gray": True,
            "seed_mode": "band",
            "downsample": 6,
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
        "rgb_ds5_i1_widefg": {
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
            "fg_left_frac": 0.16,
            "fg_right_frac": 0.82,
            "fg_top_frac": 0.06,
            "fg_bottom_frac": 0.97,
        },
        "gray_ds5_seedmap_i1": {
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
        },
    }

    selected = variants
    if args.variants:
        selected = {name: variants[name] for name in args.variants if name in variants}
        missing = [name for name in args.variants if name not in variants]
        if missing:
            raise SystemExit(f"Variantes desconhecidas: {', '.join(missing)}")

    image_paths = list_image_paths(args.images_dir)
    args.out_root.mkdir(parents=True, exist_ok=True)
    print("images", len(image_paths), "from", args.images_dir)
    for name, params in selected.items():
        run_variant(name, params, image_paths, args.out_root)


if __name__ == "__main__":
    main()
