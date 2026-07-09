from __future__ import annotations

import csv
import importlib.util
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from sklearn.linear_model import SGDClassifier


ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = ROOT / "novo_db_24_03" / "images"
OUTPUT_ROOT = ROOT / "resultados_debug_carcaca_revisao_2026-03-24" / "benchmark_formas_inteligentes_2026-03-24"
BASE_SCRIPT = ROOT / "scripts" / "testar_percentual_gordura.py"

GRABCUT_DOWNSAMPLE = 4
MODEL_SAMPLES_PER_CLASS = 3000
CONTACT_W = 120
CONTACT_H = 220
CONTACT_COLS = 4


@dataclass
class MethodResult:
    mask: np.ndarray
    elapsed_ms: float


def load_base_module():
    spec = importlib.util.spec_from_file_location("prima_tp", BASE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BASE = load_base_module()


def carregar_imagem(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb, ycbcr, rgb_u8 = BASE.carregar_arrays(path)
    return rgb, ycbcr[..., 0], np.asarray(rgb_u8, dtype=np.uint8)


def componente_maior(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    labels, total = ndi.label(mask)
    if total == 0:
        return mask
    sizes = ndi.sum(mask, labels, range(1, total + 1))
    return labels == (int(np.argmax(sizes)) + 1)


def finalizar_mascara(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    mask = ndi.binary_closing(mask, iterations=1)
    mask = ndi.binary_fill_holes(mask)
    mask = componente_maior(mask)
    return mask.astype(bool)


def mask_to_bbox(mask: np.ndarray, margin_x: int = 24, margin_y: int = 14) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    h, w = mask.shape
    if xs.size == 0:
        return 0, 0, w, h
    x0 = max(0, int(xs.min()) - margin_x)
    x1 = min(w, int(xs.max()) + margin_x + 1)
    y0 = max(0, int(ys.min()) - margin_y)
    y1 = min(h, int(ys.max()) + margin_y + 1)
    return x0, y0, x1, y1


def coarse_bbox_fast(rgb: np.ndarray, y: np.ndarray) -> tuple[int, int, int, int]:
    h, w = y.shape
    warm = (rgb[..., 0] - rgb[..., 2]) + (0.45 * (rgb[..., 1] - rgb[..., 2]))
    edge = max(8, int(round(w * 0.08)))
    left_y = np.median(y[:, :edge], axis=1).astype(np.float32)
    left_warm = np.median(warm[:, :edge], axis=1).astype(np.float32)
    left_y = ndi.gaussian_filter1d(left_y, sigma=3.0, mode="nearest")
    left_warm = ndi.gaussian_filter1d(left_warm, sigma=3.0, mode="nearest")
    x = np.arange(w, dtype=np.float32)[None, :]
    candidate = (y > (left_y[:, None] + 8.0)) & (
        (warm > (left_warm[:, None] + 2.0)) | (y > (left_y[:, None] + 18.0))
    )
    candidate &= (x >= (w * 0.06)) & (x <= (w * 0.88))
    candidate = ndi.binary_opening(candidate, iterations=1)
    candidate = ndi.binary_closing(candidate, iterations=2)
    candidate = componente_maior(candidate)
    return mask_to_bbox(candidate)


def compute_maps(rgb: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    h, w = y.shape
    left_y, right_y, left_warm = BASE.calcular_medianas_laterais_por_linha(rgb, y)
    right_limit = BASE.calcular_limite_faixa_clara_direita(y, right_y)
    warm = (rgb[..., 0] - rgb[..., 2]) + (0.45 * (rgb[..., 1] - rgb[..., 2]))
    x = np.arange(w, dtype=np.float32)[None, :]
    x_norm = np.broadcast_to(x / max(1.0, float(w - 1)), (h, w)).astype(np.float32)
    y_norm = np.broadcast_to(
        np.arange(h, dtype=np.float32)[:, None] / max(1.0, float(h - 1)),
        (h, w),
    ).astype(np.float32)
    left_of_bright = x <= (right_limit[:, None] - 2.0)
    support = left_of_bright & (y > (left_y[:, None] + 7.0)) & (
        (warm > (left_warm[:, None] + 2.0)) | (y > (left_y[:, None] + 16.0))
    )
    support &= (x_norm >= 0.06) & (x_norm <= 0.90)
    support = ndi.binary_opening(support, iterations=1)
    support = ndi.binary_closing(support, iterations=1)
    score = (y - left_y[:, None]) + (0.35 * np.clip(warm - left_warm[:, None], 0.0, None))
    score -= 1.8 * np.clip(y - (right_y[:, None] - 2.0), 0.0, None)
    score = ndi.gaussian_filter(score.astype(np.float32), sigma=(1.0, 1.0), mode="nearest")
    grad_x = ndi.sobel(score, axis=1)
    grad_y = ndi.sobel(score, axis=0)
    return {
        "left_y": left_y,
        "right_y": right_y,
        "left_warm": left_warm,
        "right_limit": right_limit,
        "warm": warm,
        "support": support,
        "score": score,
        "grad_x": grad_x,
        "grad_y": grad_y,
        "x_norm": x_norm,
        "y_norm": y_norm,
    }


def crop_from_bbox(arr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    if arr.ndim == 2:
        return arr[y0:y1, x0:x1]
    return arr[y0:y1, x0:x1, :]


def put_crop(mask_shape: tuple[int, int], crop_mask: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    out = np.zeros(mask_shape, dtype=bool)
    out[y0:y1, x0:x1] = crop_mask
    return out


def representative_edges(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = mask.shape
    row_has = mask.any(axis=1)
    left = np.argmax(mask, axis=1).astype(np.float32)
    right = (w - 1 - np.argmax(mask[:, ::-1], axis=1)).astype(np.float32)
    left[~row_has] = np.nan
    right[~row_has] = np.nan
    if row_has.any():
        ys = np.arange(h, dtype=np.float32)
        left = np.interp(ys, ys[row_has], left[row_has]).astype(np.float32)
        right = np.interp(ys, ys[row_has], right[row_has]).astype(np.float32)
    else:
        left[:] = 0.0
        right[:] = float(w - 1)
    return left, right, row_has


def build_mask_from_edges(left: np.ndarray, right: np.ndarray, row_has: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    x = np.arange(w, dtype=np.float32)[None, :]
    mask = (x >= left[:, None]) & (x <= right[:, None]) & row_has[:, None]
    return finalizar_mascara(mask)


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


def iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(inter / union) if union else 0.0


def segment_grabcut_crop_teacher(rgb: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = y.shape
    bbox = coarse_bbox_fast(rgb, y)
    x0, y0, x1, y1 = bbox
    crop = rgb[y0:y1, x0:x1].astype(np.uint8)
    ch, cw = crop.shape[:2]
    small = cv2.resize(
        crop,
        (max(8, cw // GRABCUT_DOWNSAMPLE), max(8, ch // GRABCUT_DOWNSAMPLE)),
        interpolation=cv2.INTER_AREA,
    )
    hs, ws = small.shape[:2]
    mask = np.zeros((hs, ws), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    rect = (
        max(1, int(round(ws * 0.02))),
        max(1, int(round(hs * 0.01))),
        max(4, int(round(ws * 0.96))),
        max(4, int(round(hs * 0.98))),
    )
    cv2.grabCut(small, mask, rect, bgd, fgd, 1, cv2.GC_INIT_WITH_RECT)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((1, 1), np.uint8), iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    crop_mask = np.zeros((ch, cw), dtype=bool)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        clean = np.zeros_like(fg)
        cv2.drawContours(clean, [largest], -1, 255, thickness=cv2.FILLED)
        crop_mask = cv2.resize(clean, (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
    return finalizar_mascara(put_crop((h, w), crop_mask, bbox))


def segment_hybrid_bg_edge(rgb: np.ndarray, y: np.ndarray) -> np.ndarray:
    maps = compute_maps(rgb, y)
    bbox = coarse_bbox_fast(rgb, y)
    support = crop_from_bbox(maps["support"], bbox)
    _, y0, _, y1 = bbox
    right_limit = maps["right_limit"][y0:y1]
    left, right, row_has = representative_edges(componente_maior(support))
    left = ndi.median_filter(left, size=9, mode="nearest")
    right = ndi.median_filter(right, size=9, mode="nearest")
    left = ndi.gaussian_filter1d(left, sigma=1.4, mode="nearest")
    right = ndi.gaussian_filter1d(right, sigma=1.4, mode="nearest")
    right = np.minimum(right, right_limit - bbox[0] - 2.0)
    right = np.maximum(right, left + 8.0)
    crop_mask = build_mask_from_edges(left, right, row_has, support.shape)
    return put_crop(y.shape, crop_mask, bbox)


def segment_dual_edge_track(rgb: np.ndarray, y: np.ndarray) -> np.ndarray:
    maps = compute_maps(rgb, y)
    bbox = coarse_bbox_fast(rgb, y)
    support = crop_from_bbox(maps["support"], bbox)
    score = crop_from_bbox(maps["score"], bbox)
    grad_x = crop_from_bbox(maps["grad_x"], bbox)
    x0, y0, _, y1 = bbox
    right_limit = maps["right_limit"][y0:y1] - x0
    left, right, row_has = representative_edges(componente_maior(support))
    ys = np.flatnonzero(row_has)
    if ys.size == 0:
        return np.zeros_like(y, dtype=bool)
    widths = right - left
    anchor = int(ys[np.argmax(widths[ys])])
    new_left = left.copy()
    new_right = right.copy()

    def pick_left(row: int, target: float) -> float:
        x0 = max(1, int(round(target - 10)))
        x1 = min(score.shape[1] - 2, int(round(target + 6)))
        if x1 <= x0:
            return target
        g = grad_x[row, x0:x1]
        return float(x0 + int(np.argmax(g)))

    def pick_right(row: int, target: float) -> float:
        x0 = max(1, int(round(target - 6)))
        x1 = min(score.shape[1] - 2, int(round(target + 10)))
        if x1 <= x0:
            return target
        g = -grad_x[row, x0:x1]
        penalty = np.clip(np.arange(x0, x1) - (right_limit[row] - 2.0), 0.0, None) * 4.0
        return float(x0 + int(np.argmax(g - penalty)))

    new_left[anchor] = pick_left(anchor, left[anchor])
    new_right[anchor] = pick_right(anchor, right[anchor])
    for direction in (-1, 1):
        prev_l = new_left[anchor]
        prev_r = new_right[anchor]
        row = anchor + direction
        while 0 <= row < score.shape[0]:
            if not row_has[row]:
                row += direction
                continue
            new_left[row] = pick_left(row, 0.7 * left[row] + 0.3 * prev_l)
            new_right[row] = pick_right(row, 0.7 * right[row] + 0.3 * prev_r)
            prev_l = new_left[row]
            prev_r = new_right[row]
            row += direction

    sl = slice(int(ys[0]), int(ys[-1]) + 1)
    new_left[sl] = ndi.gaussian_filter1d(ndi.median_filter(new_left[sl], size=7, mode="nearest"), sigma=1.0, mode="nearest")
    new_right[sl] = ndi.gaussian_filter1d(ndi.median_filter(new_right[sl], size=7, mode="nearest"), sigma=1.0, mode="nearest")
    new_right = np.minimum(new_right, right_limit - 2.0)
    new_right = np.maximum(new_right, new_left + 8.0)
    crop_mask = build_mask_from_edges(new_left, new_right, row_has, support.shape)
    return put_crop(y.shape, crop_mask, bbox)


def dp_track_edge(cost_map: np.ndarray, center_hint: np.ndarray, band: int) -> np.ndarray:
    rows, cols = cost_map.shape
    dp = np.full((rows, cols), np.inf, dtype=np.float32)
    back = np.full((rows, cols), -1, dtype=np.int16)
    dp[0] = cost_map[0]
    for row in range(1, rows):
        prev = dp[row - 1]
        for col in range(cols):
            start = max(0, col - band)
            end = min(cols, col + band + 1)
            local = prev[start:end]
            best_idx = int(np.argmin(local))
            back[row, col] = start + best_idx
            dp[row, col] = cost_map[row, col] + local[best_idx]
    path = np.zeros(rows, dtype=np.float32)
    last = int(np.argmin(dp[-1] + np.abs(np.arange(cols) - center_hint[-1]) * 0.2))
    path[-1] = last
    for row in range(rows - 1, 0, -1):
        last = int(back[row, last])
        path[row - 1] = last
    return path


def segment_coarse_to_fine_dp(rgb: np.ndarray, y: np.ndarray) -> np.ndarray:
    maps = compute_maps(rgb, y)
    bbox = coarse_bbox_fast(rgb, y)
    support = crop_from_bbox(maps["support"], bbox)
    if not support.any():
        return np.zeros_like(y, dtype=bool)
    left0, right0, row_has = representative_edges(componente_maior(support))
    score = crop_from_bbox(maps["score"], bbox)
    x0, y0, _, y1 = bbox
    right_limit = maps["right_limit"][y0:y1] - x0

    ds_row = 2
    rows_small = np.arange(0, score.shape[0], ds_row, dtype=np.int32)
    score_s = score[rows_small]
    left_hint = left0[rows_small] * 0.5
    right_hint = right0[rows_small] * 0.5
    right_limit_s = right_limit[rows_small] * 0.5
    score_s = cv2.resize(score_s, (max(12, score.shape[1] // 2), score_s.shape[0]), interpolation=cv2.INTER_AREA)
    grad_s = ndi.sobel(score_s, axis=1)
    cols = score_s.shape[1]
    col_idx = np.arange(cols, dtype=np.float32)[None, :]
    left_cost = -grad_s + np.abs(col_idx - left_hint[:, None]) * 0.35
    right_cost = grad_s + np.abs(col_idx - right_hint[:, None]) * 0.35
    right_cost += np.clip(col_idx - (right_limit_s[:, None] - 2.0), 0.0, None) * 6.0
    left_path_s = dp_track_edge(left_cost.astype(np.float32), left_hint.astype(np.float32), band=5)
    right_path_s = dp_track_edge(right_cost.astype(np.float32), right_hint.astype(np.float32), band=5)
    ys = np.arange(score.shape[0], dtype=np.float32)
    left_path = np.interp(ys, rows_small.astype(np.float32), left_path_s * 2.0).astype(np.float32)
    right_path = np.interp(ys, rows_small.astype(np.float32), right_path_s * 2.0).astype(np.float32)
    left_path = ndi.gaussian_filter1d(left_path, sigma=1.2, mode="nearest")
    right_path = ndi.gaussian_filter1d(right_path, sigma=1.2, mode="nearest")
    left_path = np.clip(left_path, left0 - 10.0, left0 + 4.0)
    right_path = np.clip(right_path, right0 - 4.0, np.minimum(right0 + 10.0, right_limit - 2.0))
    right_path = np.maximum(right_path, left_path + 8.0)
    crop_mask = build_mask_from_edges(left_path, right_path, row_has, support.shape)
    return put_crop(y.shape, crop_mask, bbox)


def feature_matrix(rgb: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    maps = compute_maps(rgb, y)
    grad_mag = np.hypot(maps["grad_x"], maps["grad_y"])
    left_delta = y - maps["left_y"][:, None]
    right_gap = maps["right_limit"][:, None] - np.arange(y.shape[1], dtype=np.float32)[None, :]
    feats = np.stack(
        [
            (y / 255.0).astype(np.float32),
            (maps["warm"] / 80.0).astype(np.float32),
            (left_delta / 80.0).astype(np.float32),
            (grad_mag / 50.0).astype(np.float32),
            maps["x_norm"].astype(np.float32),
            maps["y_norm"].astype(np.float32),
            (right_gap / max(1.0, float(y.shape[1]))).astype(np.float32),
        ],
        axis=-1,
    )
    return feats, maps


def train_mini_model_pseudolabel(items: list[tuple[Path, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, SGDClassifier, float]:
    samples_x: list[np.ndarray] = []
    samples_y: list[np.ndarray] = []
    rng = np.random.default_rng(42)
    start = time.perf_counter()
    for path, teacher_mask in items:
        rgb, y, _ = carregar_imagem(path)
        feats, _ = feature_matrix(rgb, y)
        pos = np.flatnonzero(teacher_mask.ravel())
        neg = np.flatnonzero(~teacher_mask.ravel())
        if pos.size == 0 or neg.size == 0:
            continue
        pos_sel = rng.choice(pos, size=min(MODEL_SAMPLES_PER_CLASS, pos.size), replace=False)
        neg_sel = rng.choice(neg, size=min(MODEL_SAMPLES_PER_CLASS, neg.size), replace=False)
        idx = np.concatenate([pos_sel, neg_sel])
        labels = np.concatenate([np.ones(pos_sel.size, dtype=np.int32), np.zeros(neg_sel.size, dtype=np.int32)])
        samples_x.append(feats.reshape(-1, feats.shape[-1])[idx])
        samples_y.append(labels)
    X = np.concatenate(samples_x, axis=0).astype(np.float32)
    y_train = np.concatenate(samples_y, axis=0).astype(np.int32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-6] = 1.0
    Xn = (X - mean) / std
    model = SGDClassifier(loss="log_loss", alpha=0.0007, max_iter=1500, tol=1e-3, random_state=42)
    model.fit(Xn, y_train)
    train_ms = (time.perf_counter() - start) * 1000.0
    return mean, std, model, train_ms


def segment_mini_model(rgb: np.ndarray, y: np.ndarray, model_bundle: tuple[np.ndarray, np.ndarray, SGDClassifier]) -> np.ndarray:
    mean, std, model = model_bundle
    feats, maps = feature_matrix(rgb, y)
    H, W, C = feats.shape
    X = feats.reshape(-1, C)
    scores = model.decision_function((X - mean) / std).reshape(H, W)
    mask = scores > 0.0
    mask &= maps["support"] | (scores > 0.7)
    mask &= (np.arange(W, dtype=np.float32)[None, :] <= (maps["right_limit"][:, None] - 2.0))
    mask = ndi.binary_opening(mask, iterations=1)
    mask = ndi.binary_closing(mask, iterations=2)
    return finalizar_mascara(mask)


METHODS = {
    "grabcut_crop_teacher": segment_grabcut_crop_teacher,
    "coarse_to_fine_dp": segment_coarse_to_fine_dp,
    "dual_edge_track": segment_dual_edge_track,
    "hybrid_bg_edge": segment_hybrid_bg_edge,
}


def run_method(
    method_name: str,
    func,
    image_paths: list[Path],
    teacher_masks: dict[str, np.ndarray],
    out_root: Path,
    extra_arg=None,
) -> dict[str, float]:
    folder = out_root / method_name
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    overlays = []
    for path in image_paths:
        rgb, y, rgb_u8 = carregar_imagem(path)
        start = time.perf_counter()
        if extra_arg is None:
            mask = func(rgb, y)
        else:
            mask = func(rgb, y, extra_arg)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        mask = finalizar_mascara(mask)
        teacher = teacher_masks[path.name]
        score_iou = iou(mask, teacher)
        rows.append(
            {
                "image": path.name,
                "elapsed_ms": elapsed_ms,
                "area_px": int(mask.sum()),
                "iou_vs_teacher": score_iou,
            }
        )
        overlay = overlay_image(rgb_u8, mask)
        overlay.save(folder / f"{path.stem}__overlay.png")
        Image.fromarray((mask.astype(np.uint8) * 255)).save(folder / f"{path.stem}__mask.png")
        overlays.append((path.stem[-8:], overlay))
    save_contact_sheet(folder, overlays)
    with (folder / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    elapsed_vals = [row["elapsed_ms"] for row in rows]
    iou_vals = [row["iou_vs_teacher"] for row in rows]
    vals_sorted = sorted(elapsed_vals)
    p90_idx = min(len(vals_sorted) - 1, max(0, int(round((len(vals_sorted) - 1) * 0.9))))
    return {
        "method": method_name,
        "mean_ms": float(np.mean(elapsed_vals)),
        "p90_ms": float(vals_sorted[p90_idx]),
        "max_ms": float(np.max(elapsed_vals)),
        "mean_iou_vs_teacher": float(np.mean(iou_vals)),
    }


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(IMAGES_DIR.glob("*.jpg"))

    teacher_masks: dict[str, np.ndarray] = {}
    teacher_rows = []
    teacher_overlays = []
    teacher_folder = OUTPUT_ROOT / "grabcut_crop_teacher"
    teacher_folder.mkdir(parents=True, exist_ok=True)
    for path in image_paths:
        rgb, y, rgb_u8 = carregar_imagem(path)
        start = time.perf_counter()
        mask = finalizar_mascara(segment_grabcut_crop_teacher(rgb, y))
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        teacher_masks[path.name] = mask
        teacher_rows.append(
            {
                "image": path.name,
                "elapsed_ms": elapsed_ms,
                "area_px": int(mask.sum()),
                "iou_vs_teacher": 1.0,
            }
        )
        overlay = overlay_image(rgb_u8, mask)
        overlay.save(teacher_folder / f"{path.stem}__overlay.png")
        Image.fromarray((mask.astype(np.uint8) * 255)).save(teacher_folder / f"{path.stem}__mask.png")
        teacher_overlays.append((path.stem[-8:], overlay))
    save_contact_sheet(teacher_folder, teacher_overlays)
    with (teacher_folder / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(teacher_rows[0].keys()))
        writer.writeheader()
        writer.writerows(teacher_rows)

    summary_rows = []
    teacher_elapsed = [row["elapsed_ms"] for row in teacher_rows]
    teacher_sorted = sorted(teacher_elapsed)
    teacher_p90_idx = min(len(teacher_sorted) - 1, max(0, int(round((len(teacher_sorted) - 1) * 0.9))))
    summary_rows.append(
        {
            "method": "grabcut_crop_teacher",
            "mean_ms": float(np.mean(teacher_elapsed)),
            "p90_ms": float(teacher_sorted[teacher_p90_idx]),
            "max_ms": float(np.max(teacher_elapsed)),
            "mean_iou_vs_teacher": 1.0,
        }
    )

    for method_name, func in METHODS.items():
        if method_name == "grabcut_crop_teacher":
            continue
        summary_rows.append(run_method(method_name, func, image_paths, teacher_masks, OUTPUT_ROOT))

    mean, std, model, train_ms = train_mini_model_pseudolabel([(path, teacher_masks[path.name]) for path in image_paths])
    summary_rows.append(
        run_method(
            "mini_model_pseudolabel",
            segment_mini_model,
            image_paths,
            teacher_masks,
            OUTPUT_ROOT,
            extra_arg=(mean, std, model),
        )
    )

    with (OUTPUT_ROOT / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    with (OUTPUT_ROOT / "training_info.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "train_ms"])
        writer.writeheader()
        writer.writerow({"method": "mini_model_pseudolabel", "train_ms": train_ms})

    print("OUTPUT_ROOT", OUTPUT_ROOT)
    for row in summary_rows:
        print(row)
    print("mini_model_train_ms", train_ms)


if __name__ == "__main__":
    main()
