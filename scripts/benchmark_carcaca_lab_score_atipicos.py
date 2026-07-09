#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = ROOT / "rotulacao_manual_orientacao_15_2026-03-17" / "lote_focado_atipicos_100_2026-03-17" / "imagens"
OUT_ROOT = ROOT / "resultados_debug_carcaca_revisao_2026-03-24" / "benchmark_carcaca_lab_score_atipicos"
CONTACT_W = 120
CONTACT_H = 220
CONTACT_COLS = 5


@dataclass
class Timing:
    crop_ms: float = 0.0
    score_ms: float = 0.0
    threshold_ms: float = 0.0
    morph_ms: float = 0.0
    largest_cc_ms: float = 0.0
    contour_ms: float = 0.0
    total_ms: float = 0.0


def crop_lateral_borders(img: np.ndarray, crop_left: int, crop_right: int) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = img.shape[:2]
    x1 = max(0, crop_left)
    x2 = min(w, w - crop_right)
    if x2 <= x1:
        raise ValueError(f"Crop invalido: x1={x1}, x2={x2}, largura={w}")
    roi = img[:, x1:x2].copy()
    return roi, (x1, x2)


def build_segmentation_score_lab(roi_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    _, a, b = cv2.split(lab)
    da = cv2.absdiff(a, np.full_like(a, 128))
    db = cv2.absdiff(b, np.full_like(b, 128))
    score = cv2.addWeighted(da, 0.5, db, 0.5, 0)
    score = cv2.GaussianBlur(score, (5, 5), 0)
    return score


def threshold_score(score: np.ndarray, use_otsu: bool = True, fixed_threshold: int = 18) -> np.ndarray:
    if use_otsu:
        _, mask = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(score, fixed_threshold, 255, cv2.THRESH_BINARY)
    return mask


def postprocess_mask(mask: np.ndarray, open_ksize: int = 5, close_ksize: int = 11, fill_holes: bool = True) -> np.ndarray:
    open_ksize = max(1, open_ksize | 1)
    close_ksize = max(1, close_ksize | 1)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))

    out = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k_close)

    if fill_holes:
        ff = out.copy()
        h, w = out.shape[:2]
        flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        cv2.floodFill(ff, flood_mask, (0, 0), 255)
        holes = cv2.bitwise_not(ff)
        out = cv2.bitwise_or(out, holes)

    return out


def keep_largest_component(mask: np.ndarray, min_area: int = 1000) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask

    areas = stats[:, cv2.CC_STAT_AREA].copy()
    areas[0] = 0
    largest_idx = int(np.argmax(areas))
    if areas[largest_idx] < min_area:
        return np.zeros_like(mask)

    out = np.zeros_like(mask)
    out[labels == largest_idx] = 255
    return out


def extract_main_contour(mask: np.ndarray, use_hull: bool = False) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if use_hull:
        c = cv2.convexHull(c)
    return c


def draw_contour(roi_bgr: np.ndarray, contour: np.ndarray | None, thickness: int = 2) -> np.ndarray:
    out = roi_bgr.copy()
    if contour is not None:
        cv2.drawContours(out, [contour], -1, (0, 0, 255), thickness)
    return out


def process_image(
    img_bgr: np.ndarray,
    crop_left: int = 20,
    crop_right: int = 40,
    use_otsu: bool = True,
    fixed_threshold: int = 18,
    open_ksize: int = 5,
    close_ksize: int = 11,
    min_area: int = 1000,
    use_hull: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, Timing]:
    t_all_0 = time.perf_counter()
    timing = Timing()

    t0 = time.perf_counter()
    roi, _ = crop_lateral_borders(img_bgr, crop_left, crop_right)
    timing.crop_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    score = build_segmentation_score_lab(roi)
    timing.score_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    mask = threshold_score(score, use_otsu=use_otsu, fixed_threshold=fixed_threshold)
    timing.threshold_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    mask = postprocess_mask(mask, open_ksize=open_ksize, close_ksize=close_ksize, fill_holes=True)
    timing.morph_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    mask = keep_largest_component(mask, min_area=min_area)
    timing.largest_cc_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    contour = extract_main_contour(mask, use_hull=False)
    contour_img = draw_contour(roi, contour, thickness=2)
    contour_hull_img = None
    if use_hull:
        contour_hull = extract_main_contour(mask, use_hull=True)
        contour_hull_img = draw_contour(roi, contour_hull, thickness=2)
    timing.contour_ms = (time.perf_counter() - t0) * 1000.0
    timing.total_ms = (time.perf_counter() - t_all_0) * 1000.0

    return roi, score, mask, contour_img, contour_hull_img, timing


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


def run_variant(name: str, params: dict[str, int | bool]) -> None:
    folder = OUT_ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    overlays = []

    for idx, path in enumerate(sorted(IMAGES_DIR.glob("*.jpg"))):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            continue

        roi, score, mask, contour_img, contour_hull_img, timing = process_image(
            img_bgr=img,
            crop_left=int(params["crop_left"]),
            crop_right=int(params["crop_right"]),
            use_otsu=bool(params["use_otsu"]),
            fixed_threshold=int(params["fixed_threshold"]),
            open_ksize=int(params["open_ksize"]),
            close_ksize=int(params["close_ksize"]),
            min_area=int(params["min_area"]),
            use_hull=bool(params["use_hull"]),
        )

        cv2.imwrite(str(folder / f"{path.stem}__roi.png"), roi)
        cv2.imwrite(str(folder / f"{path.stem}__score.png"), score)
        cv2.imwrite(str(folder / f"{path.stem}__mask.png"), mask)
        cv2.imwrite(str(folder / f"{path.stem}__contorno.png"), contour_img)
        if contour_hull_img is not None:
            cv2.imwrite(str(folder / f"{path.stem}__contorno_hull.png"), contour_hull_img)

        overlay = Image.fromarray(cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB))
        if idx < 100:
            overlays.append((path.stem.split("_")[-1][:10], overlay))

        rows.append(
            {
                "image": path.name,
                "crop_ms": f"{timing.crop_ms:.6f}",
                "score_ms": f"{timing.score_ms:.6f}",
                "threshold_ms": f"{timing.threshold_ms:.6f}",
                "morph_ms": f"{timing.morph_ms:.6f}",
                "largest_cc_ms": f"{timing.largest_cc_ms:.6f}",
                "contour_ms": f"{timing.contour_ms:.6f}",
                "total_ms": f"{timing.total_ms:.6f}",
                "area_px": int((mask > 0).sum()),
            }
        )

    with open(folder / "metrics.csv", "w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "image",
                "crop_ms",
                "score_ms",
                "threshold_ms",
                "morph_ms",
                "largest_cc_ms",
                "contour_ms",
                "total_ms",
                "area_px",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    save_contact_sheet(folder, overlays)

    times = np.array([float(row["total_ms"]) for row in rows], dtype=float)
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
        "lab_otsu_default": {
            "crop_left": 20,
            "crop_right": 40,
            "use_otsu": True,
            "fixed_threshold": 18,
            "open_ksize": 5,
            "close_ksize": 11,
            "min_area": 1000,
            "use_hull": False,
        },
        "lab_otsu_hull": {
            "crop_left": 20,
            "crop_right": 40,
            "use_otsu": True,
            "fixed_threshold": 18,
            "open_ksize": 5,
            "close_ksize": 11,
            "min_area": 1000,
            "use_hull": True,
        },
        "lab_fixed18_hull": {
            "crop_left": 20,
            "crop_right": 40,
            "use_otsu": False,
            "fixed_threshold": 18,
            "open_ksize": 5,
            "close_ksize": 11,
            "min_area": 1000,
            "use_hull": True,
        },
        "lab_otsu_widecrop_hull": {
            "crop_left": 0,
            "crop_right": 25,
            "use_otsu": True,
            "fixed_threshold": 18,
            "open_ksize": 5,
            "close_ksize": 13,
            "min_area": 1000,
            "use_hull": True,
        },
    }

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for name, params in variants.items():
        run_variant(name, params)


if __name__ == "__main__":
    main()
