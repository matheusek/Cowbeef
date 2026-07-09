from __future__ import annotations

import csv
import importlib.util
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = ROOT / "scripts" / "testar_percentual_gordura.py"
INPUT_DIR = ROOT / "banco de dados" / "2026-03-27-resultados"
REFERENCE_CSV = ROOT / "resultados" / "gordura_20_paineis_2026-04-01_2026-03-27-resultados" / "grabcut_crop" / "resumo.csv"
OUTPUT_DIR = ROOT / "resultados" / "estudo_carcaca_2026-04-01_2026-03-27-resultados"
CONTACT_COLS = 4
CONTACT_W = 180
CONTACT_H = 300
RETRY_RECT_FRACS = (0.10, 0.04, 0.80, 0.92)
FALLBACK_IMAGE_NAMES = [
    "2026-03-27-13-30-27-885872-CE.png",
    "2026-03-27-13-47-28-214392-CE.png",
    "2026-03-27-13-49-17-689615-CV.png",
    "2026-03-27-13-48-55-817968-CV.png",
    "2026-03-27-13-36-53-007833-CE.png",
    "2026-03-27-13-38-20-803382-CD.png",
    "2026-03-27-13-43-39-971810-CV.png",
    "2026-03-27-13-43-08-124002-CV.png",
    "2026-03-27-13-50-23-250900-CV.png",
    "2026-03-27-13-45-07-756525-CV.png",
    "2026-03-27-13-48-01-320544-CV.png",
    "2026-03-27-13-31-22-368113-CD.png",
    "2026-03-27-13-37-36-987271-CD.png",
    "2026-03-27-13-47-50-347173-CV.png",
    "2026-03-27-13-38-09-515543-CD.png",
    "2026-03-27-13-44-45-996225-CV.png",
    "2026-03-27-13-42-57-237314-CE.png",
    "2026-03-27-13-28-37-788987-CE.png",
    "2026-03-27-13-34-15-250120-CE.png",
    "2026-03-27-13-37-15-036961-CE.png",
]


@dataclass
class StudyResult:
    mask: np.ndarray
    plate_bg: np.ndarray
    bright_bg: np.ndarray
    seed_primary: np.ndarray
    seed_contrast: np.ndarray
    crop_bbox: tuple[int, int, int, int]
    elapsed_ms: float
    area_px: int
    area_ratio: float
    score: float
    selection: str


def load_base_module():
    spec = importlib.util.spec_from_file_location("prima_estudo_base", BASE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BASE = load_base_module()


def load_image_paths() -> list[Path]:
    if REFERENCE_CSV.exists():
        with REFERENCE_CSV.open(newline="", encoding="utf-8") as fp:
            rows = list(csv.DictReader(fp))
        paths = [INPUT_DIR / row["arquivo"] for row in rows]
    else:
        paths = [INPUT_DIR / name for name in FALLBACK_IMAGE_NAMES]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Imagens ausentes para o estudo: {missing[:3]}")
    return paths


def mask_to_image(mask: np.ndarray) -> Image.Image:
    return Image.fromarray((mask.astype(np.uint8) * 255), mode="L").convert("RGB")


def overlay_mask(rgb_u8: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> Image.Image:
    base = Image.fromarray(rgb_u8, mode="RGB").convert("RGBA")
    border = np.logical_xor(ndi.binary_dilation(mask, iterations=2), mask)
    arr = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    arr[mask] = np.array([color[0], color[1], color[2], 85], dtype=np.uint8)
    arr[border] = np.array([40, 255, 120, 255], dtype=np.uint8)
    return Image.alpha_composite(base, Image.fromarray(arr, mode="RGBA")).convert("RGB")


def add_label(image: Image.Image, label: str) -> Image.Image:
    canvas = Image.new("RGB", (image.width, image.height + 28), (18, 18, 18))
    canvas.paste(image.convert("RGB"), (0, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), label, fill=(240, 240, 240))
    return canvas


def save_contact_sheet(folder: Path, overlays: list[tuple[str, Image.Image]]) -> None:
    rows = int(np.ceil(len(overlays) / CONTACT_COLS))
    sheet = Image.new("RGB", (CONTACT_COLS * CONTACT_W, rows * CONTACT_H), (18, 18, 18))
    for idx, (label, image) in enumerate(overlays):
        thumb = image.resize((CONTACT_W, CONTACT_H))
        draw = ImageDraw.Draw(thumb)
        draw.rectangle((0, 0, CONTACT_W - 1, 18), fill=(0, 0, 0))
        draw.text((4, 2), label, fill=(255, 255, 255))
        x = (idx % CONTACT_COLS) * CONTACT_W
        y = (idx // CONTACT_COLS) * CONTACT_H
        sheet.paste(thumb, (x, y))
    sheet.save(folder / "contato_overlays.jpg", quality=92)


def estimate_bright_background(small_y: np.ndarray, small_cb: np.ndarray, small_cr: np.ndarray, small_y_std: np.ndarray) -> np.ndarray:
    hs, ws = small_y.shape
    side_w = max(3, int(round(ws * 0.08)))
    border_sample = np.zeros((hs, ws), dtype=bool)
    border_sample[:, :side_w] = True
    border_sample[:, max(ws - side_w, 0):] = True
    border_y = small_y[border_sample]
    border_chroma = (np.abs(small_cb - 128.0) + np.abs(small_cr - 128.0))[border_sample]
    y_thr = float(max(132.0, np.percentile(border_y, 82)))
    chroma_thr = float(min(42.0, max(10.0, np.percentile(border_chroma, 60) + 4.0)))
    bright_bg = (small_y >= y_thr) & ((np.abs(small_cb - 128.0) + np.abs(small_cr - 128.0)) <= chroma_thr)
    bright_bg &= small_y_std <= max(8.0, np.percentile(small_y_std[border_sample], 88) + 1.5)
    bright_seed = np.zeros((hs, ws), dtype=bool)
    bright_seed[:, : max(2, side_w // 2)] = bright_bg[:, : max(2, side_w // 2)]
    bright_seed[:, max(ws - max(2, side_w // 2), 0):] = bright_bg[:, max(ws - max(2, side_w // 2), 0):]
    top_h = max(3, int(round(hs * 0.08)))
    bright_seed[:top_h, :] |= bright_bg[:top_h, :]
    bright_bg = ndi.binary_propagation(bright_seed, mask=bright_bg)
    return ndi.binary_closing(bright_bg, iterations=1)


def segmentar_carcaca_estudo(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> StudyResult:
    t0 = time.perf_counter()
    h, w = y.shape
    x0, y0, x1, y1 = BASE.calcular_bbox_grabcut_crop(rgb, y)
    x0 = max(0, x0 - int(BASE.GRABCUT_CROP_PAD_X))
    x1 = min(w, x1 + int(BASE.GRABCUT_CROP_PAD_X))
    y0 = 0
    y1 = h
    crop = rgb[y0:y1, x0:x1].astype(np.uint8)
    if crop.size == 0:
        empty = np.zeros_like(y, dtype=bool)
        return StudyResult(empty, empty, empty, empty, empty, (x0, y0, x1, y1), 0.0, 0, 0.0, -1e9, "vazio")

    ch, cw = crop.shape[:2]
    downsample = max(1, int(BASE.GRABCUT_CROP_DOWNSAMPLE))
    small = cv2.resize(
        crop,
        (max(8, cw // downsample), max(8, ch // downsample)),
        interpolation=cv2.INTER_AREA,
    )
    hs, ws = small.shape[:2]
    small_rgb = small.astype(np.float32)
    small_ycbcr = np.asarray(Image.fromarray(small, mode="RGB").convert("YCbCr"), dtype=np.float32)
    small_y = small_ycbcr[..., 0]
    small_cb = small_ycbcr[..., 1]
    small_cr = small_ycbcr[..., 2]
    small_warm = (small_rgb[..., 0] - small_rgb[..., 2]) + (0.45 * (small_rgb[..., 1] - small_rgb[..., 2]))
    small_y_mean = ndi.uniform_filter(small_y, size=5)
    small_y_mean2 = ndi.uniform_filter(small_y * small_y, size=5)
    small_y_std = np.sqrt(np.maximum(small_y_mean2 - (small_y_mean * small_y_mean), 0.0))
    small_y_grad = np.hypot(ndi.sobel(small_y, axis=0), ndi.sobel(small_y, axis=1))

    def finalize_candidate(crop_mask: np.ndarray) -> np.ndarray:
        carcaca = np.zeros((h, w), dtype=bool)
        carcaca[y0:y1, x0:x1] = crop_mask
        carcaca = ndi.binary_closing(carcaca, iterations=1)
        carcaca = ndi.binary_fill_holes(carcaca)
        carcaca = BASE.componente_maior(carcaca)
        return ndi.binary_fill_holes(carcaca)

    def estimate_plate_background() -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        top_h = max(6, int(round(hs * 0.22)))
        side_w = max(4, int(round(ws * 0.18)))
        inner_off = max(1, int(round(ws * 0.02)))
        sample = np.zeros((hs, ws), dtype=bool)
        sample[:top_h, inner_off:side_w] = True
        sample[:top_h, max(ws - side_w, 0): max(ws - inner_off, 1)] = True
        if not sample.any():
            sample[:top_h, : max(2, ws // 6)] = True
            sample[:top_h, max(ws - max(2, ws // 6), 0):] = True

        plate_y_vals = small_y[sample]
        plate_warm_vals = small_warm[sample]
        plate_std_vals = small_y_std[sample]
        plate_grad_vals = small_y_grad[sample]
        y_med = float(np.median(plate_y_vals))
        warm_med = float(np.median(plate_warm_vals))
        y_tol = float(max(9.0, np.percentile(np.abs(plate_y_vals - y_med), 85) + 4.0))
        warm_tol = float(max(6.0, np.percentile(np.abs(plate_warm_vals - warm_med), 85) + 3.5))
        std_tol = float(max(4.5, np.percentile(plate_std_vals, 90) + 1.8))
        grad_tol = float(max(10.0, np.percentile(plate_grad_vals, 90) + 4.0))

        plate_like = (np.abs(small_y - y_med) <= y_tol) & (np.abs(small_warm - warm_med) <= warm_tol)
        plate_like &= (small_y_std <= std_tol) & (small_y_grad <= grad_tol)

        bg_seed = np.zeros((hs, ws), dtype=bool)
        border = max(2, int(round(ws * 0.025)))
        top_seed_h = max(2, int(round(hs * 0.05)))
        top_side_w = max(border + 2, int(round(ws * 0.34)))
        bg_seed[:, :border] = plate_like[:, :border]
        bg_seed[:, max(ws - border, 0):] = plate_like[:, max(ws - border, 0):]
        bg_seed[:top_seed_h, :top_side_w] |= plate_like[:top_seed_h, :top_side_w]
        bg_seed[:top_seed_h, max(ws - top_side_w, 0):] |= plate_like[:top_seed_h, max(ws - top_side_w, 0):]

        plate_bg = ndi.binary_propagation(bg_seed, mask=plate_like)
        plate_bg = ndi.binary_closing(plate_bg, iterations=1)
        plate_like_soft = (np.abs(small_y - y_med) <= (y_tol * 1.45)) & (np.abs(small_warm - warm_med) <= (warm_tol * 1.35))
        plate_like_soft &= (small_y_std <= (std_tol * 1.35)) & (small_y_grad <= (grad_tol * 1.25))
        stats = {
            "y_med": y_med,
            "warm_med": warm_med,
            "y_tol": y_tol,
            "warm_tol": warm_tol,
        }
        return plate_bg, plate_like_soft, stats

    def build_seed_primary(plate_bg: np.ndarray, bright_bg: np.ndarray, plate_stats: dict[str, float]) -> np.ndarray:
        edge = max(2, int(round(ws * 0.06)))
        left_y = np.median(small_y[:, :edge], axis=1).astype(np.float32)
        right_y = np.median(small_y[:, ws - edge:], axis=1).astype(np.float32)
        left_warm = np.median(small_warm[:, :edge], axis=1).astype(np.float32)
        right_warm = np.median(small_warm[:, ws - edge:], axis=1).astype(np.float32)
        left_y = ndi.gaussian_filter1d(left_y, sigma=2.0, mode="nearest")
        right_y = ndi.gaussian_filter1d(right_y, sigma=2.0, mode="nearest")
        left_warm = ndi.gaussian_filter1d(left_warm, sigma=2.0, mode="nearest")
        right_warm = ndi.gaussian_filter1d(right_warm, sigma=2.0, mode="nearest")
        x_coords = np.arange(ws, dtype=np.float32)[None, :]
        central = (x_coords >= (ws * 0.06)) & (x_coords <= (ws * 0.90))
        core = (
            (small_y > (left_y[:, None] + 4.0))
            & ((small_warm > (left_warm[:, None] + 1.0)) | (small_y > (left_y[:, None] + 11.0)))
        )
        core |= (
            (small_y > (right_y[:, None] + 4.0))
            & ((small_warm > (right_warm[:, None] + 1.0)) | (small_y > (right_y[:, None] + 11.0)))
        )
        core &= central & ~plate_bg & ~bright_bg
        core = ndi.binary_opening(core, iterations=1)
        core = BASE.componente_central(core)
        if not core.any():
            fallback = central & ~plate_bg & ~bright_bg & (small_y > max(34.0, plate_stats["y_med"] - 8.0))
            fallback = ndi.binary_opening(fallback, iterations=1)
            return BASE.componente_central(fallback)

        ring = ndi.binary_dilation(core, iterations=2) & ~ndi.binary_erosion(core, iterations=1)
        if ring.any():
            std_thr = float(max(3.0, np.percentile(small_y_std[ring], 15) * 0.82))
            grad_thr = float(max(8.0, np.percentile(small_y_grad[ring], 15) * 0.80))
            y_thr = float(np.percentile(small_y[ring], 8) - 14.0)
            warm_thr = float(np.percentile(small_warm[ring], 10) - 6.0)
        else:
            std_thr = 3.0
            grad_thr = 8.0
            y_thr = float(np.percentile(small_y[core], 8) - 14.0)
            warm_thr = float(np.percentile(small_warm[core], 10) - 6.0)

        support = (central & ~plate_bg & ~bright_bg) & (small_y > np.maximum(34.0, y_thr))
        support &= (
            (small_warm > warm_thr)
            | (small_y_std >= std_thr)
            | (small_y_grad >= grad_thr)
            | (small_y > np.maximum(left_y[:, None], right_y[:, None]) + 6.0)
        )
        support[:, : max(2, int(round(ws * 0.02)))] = False
        support[:, max(ws - max(2, int(round(ws * 0.06))), 0):] = False
        seed = ndi.binary_dilation(core, iterations=1)
        seed = ndi.binary_propagation(seed, mask=(support | seed))
        return BASE.componente_central(seed)

    def build_seed_contrast(plate_bg: np.ndarray, bright_bg: np.ndarray) -> np.ndarray:
        edge = max(2, int(round(ws * 0.08)))
        left_y = np.median(small_y[:, :edge], axis=1).astype(np.float32)
        right_y = np.median(small_y[:, ws - edge:], axis=1).astype(np.float32)
        left_warm = np.median(small_warm[:, :edge], axis=1).astype(np.float32)
        right_warm = np.median(small_warm[:, ws - edge:], axis=1).astype(np.float32)
        left_y = ndi.gaussian_filter1d(left_y, sigma=2.0, mode="nearest")
        right_y = ndi.gaussian_filter1d(right_y, sigma=2.0, mode="nearest")
        left_warm = ndi.gaussian_filter1d(left_warm, sigma=2.0, mode="nearest")
        right_warm = ndi.gaussian_filter1d(right_warm, sigma=2.0, mode="nearest")
        score_left = (0.55 * np.abs(small_y - left_y[:, None])) + (0.90 * np.abs(small_warm - left_warm[:, None])) + (0.45 * small_y_std)
        score_right = (0.55 * np.abs(small_y - right_y[:, None])) + (0.90 * np.abs(small_warm - right_warm[:, None])) + (0.45 * small_y_std)
        score = np.minimum(score_left, score_right)
        x_coords = np.arange(ws, dtype=np.float32)[None, :]
        candidate = (score > 10.5) & ((small_y > 40.0) | (small_y_std > 3.5))
        candidate &= (x_coords >= (ws * 0.04)) & (x_coords <= (ws * 0.92))
        candidate &= ~plate_bg & ~bright_bg
        seed = (score > 17.0) & candidate
        seed &= (x_coords >= (ws * 0.10)) & (x_coords <= (ws * 0.86))
        seed = ndi.binary_opening(seed, iterations=1)
        if seed.any():
            support = ndi.binary_closing(candidate, iterations=1)
            support = ndi.binary_dilation(support, iterations=1)
            seed = ndi.binary_dilation(seed, iterations=1)
            seed = ndi.binary_propagation(seed, mask=support | seed)
        return BASE.componente_central(seed)

    def score_candidate(mask: np.ndarray) -> float:
        if not mask.any():
            return -1e9
        ys, xs = np.where(mask)
        area = float(mask.sum())
        area_ratio = area / max(1.0, float(h * w))
        bbox_h = float(ys.max() - ys.min() + 1)
        bbox_w = float(xs.max() - xs.min() + 1)
        bbox_fill = area / max(1.0, bbox_h * bbox_w)
        height_cov = bbox_h / max(1.0, float(h))
        width_cov = bbox_w / max(1.0, float(w))
        bottom_reach = float(ys.max() + 1) / max(1.0, float(h))
        score = 0.0
        score += 3.0 * min(area_ratio / 0.35, 1.0)
        score += 2.0 * min(height_cov / 0.82, 1.0)
        score += 0.8 * min(width_cov / 0.70, 1.0)
        score += 0.8 * min(bbox_fill / 0.45, 1.0)
        score += 1.0 * min(bottom_reach / 0.90, 1.0)
        if area_ratio < 0.10:
            score -= 4.0
        if height_cov < 0.70:
            score -= 2.5
        if bottom_reach < 0.78:
            score -= 2.0
        return score

    def remove_plate_artifacts(mask: np.ndarray, plate_like_soft_crop: np.ndarray) -> np.ndarray:
        if not mask.any():
            return mask
        base_area = int(mask.sum())
        crop_mask = mask[y0:y1, x0:x1].copy()
        edge = max(3, int(round(cw * 0.025)))
        seed = np.zeros_like(crop_mask, dtype=bool)
        seed[:, :edge] = crop_mask[:, :edge]
        seed[:, max(cw - edge, 0):] = crop_mask[:, max(cw - edge, 0):]
        top_h = max(3, int(round(ch * 0.05)))
        top_side_w = max(edge + 2, int(round(cw * 0.30)))
        seed[:top_h, :top_side_w] |= crop_mask[:top_h, :top_side_w]
        seed[:top_h, max(cw - top_side_w, 0):] |= crop_mask[:top_h, max(cw - top_side_w, 0):]
        removable = crop_mask & plate_like_soft_crop
        artifact = ndi.binary_propagation(seed, mask=removable)
        cleaned_crop = crop_mask & ~artifact
        if not cleaned_crop.any():
            return mask
        cleaned = np.zeros_like(mask, dtype=bool)
        cleaned[y0:y1, x0:x1] = cleaned_crop
        cleaned = BASE.componente_central(cleaned)
        cleaned = ndi.binary_closing(cleaned, iterations=1)
        cleaned = ndi.binary_fill_holes(cleaned)
        if int(cleaned.sum()) < int(base_area * 0.58):
            return mask
        return cleaned

    def run_grabcut_mask_seed(seed_mask: np.ndarray, plate_bg: np.ndarray, bright_bg: np.ndarray) -> np.ndarray:
        if not seed_mask.any():
            return np.zeros((h, w), dtype=bool)
        gc_mask = np.full((hs, ws), cv2.GC_PR_BGD, dtype=np.uint8)
        border = 2
        gc_mask[:border, :] = cv2.GC_BGD
        gc_mask[-border:, :] = cv2.GC_BGD
        gc_mask[:, :border] = cv2.GC_BGD
        gc_mask[:, -border:] = cv2.GC_BGD
        gc_mask[:, int(ws * 0.94):] = cv2.GC_BGD
        gc_mask[(plate_bg | bright_bg) & ~seed_mask] = cv2.GC_BGD
        gc_mask[seed_mask] = cv2.GC_PR_FGD
        core = ndi.binary_erosion(seed_mask, iterations=2)
        if core.any():
            gc_mask[core] = cv2.GC_FGD
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(small, gc_mask, None, bgd_model, fgd_model, 1, cv2.GC_INIT_WITH_MASK)
        crop_mask = np.isin(gc_mask, [cv2.GC_FGD, cv2.GC_PR_FGD])
        crop_mask = BASE.componente_maior(crop_mask)
        crop_mask = cv2.resize(crop_mask.astype(np.uint8) * 255, (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
        return finalize_candidate(crop_mask)

    def run_grabcut_rect(rect_fracs: tuple[float, float, float, float]) -> np.ndarray:
        mask = np.zeros((hs, ws), dtype=np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        rect = (
            max(1, int(round(ws * rect_fracs[0]))),
            max(1, int(round(hs * rect_fracs[1]))),
            max(4, int(round(ws * rect_fracs[2]))),
            max(4, int(round(hs * rect_fracs[3]))),
        )
        cv2.grabCut(small, mask, rect, bgd_model, fgd_model, 1, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((1, 1), np.uint8), iterations=1)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return np.zeros((h, w), dtype=bool)
        largest = max(contours, key=cv2.contourArea)
        clean = np.zeros_like(fg)
        cv2.drawContours(clean, [largest], -1, 255, thickness=cv2.FILLED)
        crop_mask = cv2.resize(clean, (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
        return finalize_candidate(crop_mask)

    plate_bg, plate_like_soft, plate_stats = estimate_plate_background()
    bright_bg = estimate_bright_background(small_y, small_cb, small_cr, small_y_std)
    seed_primary = build_seed_primary(plate_bg, bright_bg, plate_stats)
    seed_contrast = build_seed_contrast(plate_bg, bright_bg)
    plate_like_soft_crop = cv2.resize(plate_like_soft.astype(np.uint8) * 255, (cw, ch), interpolation=cv2.INTER_NEAREST) > 0

    best_mask = run_grabcut_mask_seed(seed_primary, plate_bg, bright_bg)
    best_score = score_candidate(best_mask)
    contrast_mask = run_grabcut_mask_seed(seed_contrast, plate_bg, bright_bg)
    contrast_score = score_candidate(contrast_mask)
    if contrast_score > (best_score + 0.12):
        best_mask = contrast_mask
        best_score = contrast_score

    rect_candidates = [
        (BASE.GRABCUT_CROP_RECT_X_FRAC, BASE.GRABCUT_CROP_RECT_Y_FRAC, BASE.GRABCUT_CROP_RECT_W_FRAC, BASE.GRABCUT_CROP_RECT_H_FRAC),
        RETRY_RECT_FRACS,
        (0.04, 0.02, 0.92, 0.96),
        (0.08, 0.02, 0.84, 0.96),
    ]
    for rect_fracs in rect_candidates:
        candidate = run_grabcut_rect(rect_fracs)
        score = score_candidate(candidate)
        if score > best_score:
            best_mask = candidate
            best_score = score

    cleaned_mask = remove_plate_artifacts(best_mask, plate_like_soft_crop)
    cleaned_score = score_candidate(cleaned_mask)
    if cleaned_score >= (best_score - 0.18):
        best_mask = cleaned_mask
        best_score = cleaned_score

    best_mask = BASE.suavizar_contorno_carcaca(best_mask)
    area_px = int(best_mask.sum())
    area_ratio = float(area_px) / max(1.0, float(h * w))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    plate_bg_full = np.zeros((h, w), dtype=bool)
    bright_bg_full = np.zeros((h, w), dtype=bool)
    seed_primary_full = np.zeros((h, w), dtype=bool)
    seed_contrast_full = np.zeros((h, w), dtype=bool)
    plate_bg_full[y0:y1, x0:x1] = cv2.resize(plate_bg.astype(np.uint8) * 255, (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
    bright_bg_full[y0:y1, x0:x1] = cv2.resize(bright_bg.astype(np.uint8) * 255, (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
    seed_primary_full[y0:y1, x0:x1] = cv2.resize(seed_primary.astype(np.uint8) * 255, (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
    seed_contrast_full[y0:y1, x0:x1] = cv2.resize(seed_contrast.astype(np.uint8) * 255, (cw, ch), interpolation=cv2.INTER_NEAREST) > 0

    return StudyResult(
        mask=best_mask,
        plate_bg=plate_bg_full,
        bright_bg=bright_bg_full,
        seed_primary=seed_primary_full,
        seed_contrast=seed_contrast_full,
        crop_bbox=(x0, y0, x1, y1),
        elapsed_ms=elapsed_ms,
        area_px=area_px,
        area_ratio=area_ratio,
        score=best_score,
        selection="estudo",
    )


def compose_panel(path: Path, rgb_u8: np.ndarray, base_mask: np.ndarray, study: StudyResult) -> Image.Image:
    tiles = [
        add_label(Image.fromarray(rgb_u8, mode="RGB"), "original"),
        add_label(mask_to_image(base_mask), f"base_grabcut area={int(base_mask.sum())}"),
        add_label(mask_to_image(study.mask), f"{study.selection} area={study.area_px}"),
        add_label(mask_to_image(study.plate_bg), "placa_fundo"),
        add_label(mask_to_image(study.bright_bg), "fundo_claro"),
        add_label(mask_to_image(study.seed_primary), "seed_principal"),
        add_label(mask_to_image(study.seed_contrast), "seed_contraste"),
        add_label(overlay_mask(rgb_u8, study.mask, (255, 70, 70)), f"overlay {study.selection} score={study.score:.2f}"),
    ]
    tile_w = max(tile.width for tile in tiles)
    tile_h = max(tile.height for tile in tiles)
    cols = 4
    rows = 2
    panel = Image.new("RGB", (cols * tile_w, rows * tile_h), (24, 24, 24))
    for idx, tile in enumerate(tiles):
        x = (idx % cols) * tile_w
        y = (idx // cols) * tile_h
        panel.paste(tile, (x, y))
    draw = ImageDraw.Draw(panel)
    x0, y0, x1, y1 = study.crop_bbox
    draw.text((12, panel.height - 24), f"{path.name} | crop=({x0},{y0},{x1},{y1}) | ms={study.elapsed_ms:.1f}", fill=(230, 230, 230))
    return panel


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    image_paths = load_image_paths()
    rows: list[dict[str, object]] = []
    contact_items: list[tuple[str, Image.Image]] = []

    for path in image_paths:
        rgb, ycbcr, rgb_u8 = BASE.carregar_arrays(path)
        y = ycbcr[..., 0]
        cb = ycbcr[..., 1]
        cr = ycbcr[..., 2]
        base_mask = BASE.segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)
        study = segmentar_carcaca_estudo(rgb, y, cb, cr)
        base_area = int(base_mask.sum())
        if base_area > 0 and study.area_px > int(base_area * 1.12):
            study.mask = base_mask.copy()
            study.area_px = base_area
            study.area_ratio = float(base_area) / max(1.0, float(base_mask.shape[0] * base_mask.shape[1]))
            study.selection = "fallback_base"

        panel = compose_panel(path, rgb_u8, base_mask, study)
        overlay = overlay_mask(rgb_u8, study.mask, (255, 70, 70))
        mask_img = mask_to_image(study.mask)
        panel.save(OUTPUT_DIR / f"{path.stem}__painel_estudo.png", quality=95)
        overlay.save(OUTPUT_DIR / f"{path.stem}__overlay_estudo.png", quality=95)
        mask_img.save(OUTPUT_DIR / f"{path.stem}__mask_estudo.png")
        contact_items.append((path.stem[-8:], overlay))

        rows.append(
            {
                "arquivo": path.name,
                "area_base_px": int(base_mask.sum()),
                "area_estudo_px": study.area_px,
                "area_estudo_ratio": round(study.area_ratio, 6),
                "score_estudo": round(study.score, 4),
                "tempo_estudo_ms": round(study.elapsed_ms, 3),
                "selection": study.selection,
                "bbox_xyxy": ",".join(str(v) for v in study.crop_bbox),
                "output_painel": f"{path.stem}__painel_estudo.png",
            }
        )

    save_contact_sheet(OUTPUT_DIR, contact_items)

    with (OUTPUT_DIR / "resumo.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    readme_lines = [
        "# Estudo de segmentacao da carcaca",
        "",
        "Escopo:",
        "- estudo separado do pipeline principal",
        "- foco apenas na mascara da carcaca",
        "- 20 imagens de `banco de dados/2026-03-27-resultados` usadas no estudo anterior",
        "",
        "Algoritmo experimental:",
        "- crop inicial por `calcular_bbox_grabcut_crop`",
        "- modelagem explicita da placa escura de fundo",
        "- modelagem explicita do fundo claro lateral",
        "- sementes de primeiro plano para `grabCut` por contraste lateral",
        "- limpeza de artefatos conectados a placa",
        "- suavizacao final do contorno",
        "",
        "Arquivos por imagem:",
        "- `__mask_estudo.png`",
        "- `__overlay_estudo.png`",
        "- `__painel_estudo.png`",
        "",
        "Resumo tabular:",
        "- `resumo.csv` com area, score, bbox e tempo",
        "",
        "Contato geral:",
        "- `contato_overlays.jpg`",
    ]
    (OUTPUT_DIR / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
