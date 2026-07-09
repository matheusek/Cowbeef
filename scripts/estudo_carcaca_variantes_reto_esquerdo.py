from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


ROOT = Path(__file__).resolve().parents[1]
STUDY_SCRIPT = ROOT / "scripts" / "estudo_carcaca_2026_03_27.py"
OUTPUT_DIR = ROOT / "resultados" / "estudo_carcaca_variantes_reto_esquerdo_2026-04-01_2026-03-27-resultados"
VARIANT_NAMES = ("base_estudo", "left_plate_guard", "left_gradient_lock")
CONTACT_COLS = 4
CONTACT_W = 180
CONTACT_H = 300


def load_study_module():
    spec = importlib.util.spec_from_file_location("prima_carcaca_study", STUDY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


STUDY = load_study_module()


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


def extract_edges(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    mask = ndi.binary_closing(mask, iterations=1)
    mask = ndi.binary_fill_holes(mask)
    mask = STUDY.BASE.componente_maior(mask)
    return STUDY.BASE.suavizar_contorno_carcaca(mask)


def left_plate_ratio(plate_bg: np.ndarray, left: np.ndarray, row_has: np.ndarray, band_width: int = 18) -> np.ndarray:
    ratios = np.zeros_like(left, dtype=np.float32)
    for row in np.flatnonzero(row_has):
        edge_x = int(round(left[row]))
        x0 = max(0, edge_x - band_width)
        x1 = max(0, edge_x - 2)
        if x1 > x0:
            ratios[row] = float(np.mean(plate_bg[row, x0:x1]))
    return ratios


def variant_left_plate_guard(mask: np.ndarray, plate_bg: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    if not mask.any():
        return mask, {"rows_adjusted": 0.0, "mean_shift_px": 0.0}
    left, right, row_has = extract_edges(mask)
    width = right - left + 1.0
    width_smooth = ndi.gaussian_filter1d(ndi.median_filter(width, size=41, mode="nearest"), sigma=5.0, mode="nearest")
    left_grad = np.abs(np.gradient(left))
    left_flat = ndi.uniform_filter1d(left_grad.astype(np.float32), size=25, mode="nearest") < 0.55
    plate_ratio = left_plate_ratio(plate_bg, left, row_has, band_width=20)
    too_wide = width > (width_smooth + 6.0)
    suspicious = row_has & left_flat & (plate_ratio >= 0.72) & too_wide
    if not suspicious.any():
        return mask, {"rows_adjusted": 0.0, "mean_shift_px": 0.0}

    shift = np.clip((width - width_smooth) * 0.65, 0.0, 18.0)
    left_new = left.copy()
    left_new[suspicious] = np.minimum(left_new[suspicious] + shift[suspicious], right[suspicious] - 12.0)
    valid = np.flatnonzero(row_has)
    sl = slice(int(valid[0]), int(valid[-1]) + 1)
    left_new[sl] = ndi.gaussian_filter1d(ndi.median_filter(left_new[sl], size=17, mode="nearest"), sigma=2.2, mode="nearest")
    left_new = np.clip(left_new, left - 2.0, np.minimum(left + 20.0, right - 12.0))
    out_mask = build_mask_from_edges(left_new, right, row_has, mask.shape)
    return out_mask, {"rows_adjusted": float(np.sum(suspicious)), "mean_shift_px": float(np.mean((left_new - left)[suspicious]))}


def variant_left_gradient_lock(rgb: np.ndarray, y: np.ndarray, mask: np.ndarray, plate_bg: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    if not mask.any():
        return mask, {"rows_adjusted": 0.0, "mean_shift_px": 0.0}
    left, right, row_has = extract_edges(mask)
    warm = (rgb[..., 0] - rgb[..., 2]) + (0.45 * (rgb[..., 1] - rgb[..., 2]))
    edge_score = ndi.sobel(y, axis=1) + (0.28 * ndi.sobel(warm, axis=1))
    plate_ratio = left_plate_ratio(plate_bg, left, row_has, band_width=18)

    left_new = left.copy()
    adjusted_rows = []
    shifts = []
    for row in np.flatnonzero(row_has):
        edge_x = int(round(left[row]))
        search_x0 = max(1, edge_x - 6)
        search_x1 = min(mask.shape[1] - 2, edge_x + 24)
        if search_x1 <= search_x0:
            continue
        xs = np.arange(search_x0, search_x1, dtype=np.int32)
        local = edge_score[row, search_x0:search_x1].astype(np.float32)
        dist_penalty = np.abs(xs.astype(np.float32) - left[row]) * 0.12
        plate_bonus = np.zeros_like(local)
        for idx, x_val in enumerate(xs):
            px0 = max(0, int(x_val) - 12)
            px1 = max(0, int(x_val) - 1)
            if px1 > px0:
                plate_bonus[idx] = float(np.mean(plate_bg[row, px0:px1])) * 1.6
        local_score = local - dist_penalty + plate_bonus
        best_idx = int(np.argmax(local_score))
        best_x = float(xs[best_idx])
        if local_score[best_idx] >= 2.0 or plate_ratio[row] >= 0.66:
            new_left = min(best_x, right[row] - 12.0)
            if new_left > (left[row] + 0.75):
                left_new[row] = new_left
                adjusted_rows.append(row)
                shifts.append(float(new_left - left[row]))

    if adjusted_rows:
        valid = np.flatnonzero(row_has)
        sl = slice(int(valid[0]), int(valid[-1]) + 1)
        left_new[sl] = ndi.gaussian_filter1d(ndi.median_filter(left_new[sl], size=15, mode="nearest"), sigma=1.8, mode="nearest")
        left_new = np.clip(left_new, left - 2.0, np.minimum(left + 22.0, right - 12.0))

    out_mask = build_mask_from_edges(left_new, right, row_has, mask.shape)
    mean_shift = float(np.mean(shifts)) if shifts else 0.0
    return out_mask, {"rows_adjusted": float(len(adjusted_rows)), "mean_shift_px": mean_shift}


def compose_comparison_panel(
    rgb_u8: np.ndarray,
    image_name: str,
    masks: dict[str, np.ndarray],
    stats: dict[str, dict[str, float]],
) -> Image.Image:
    tiles = [add_label(Image.fromarray(rgb_u8, mode="RGB"), "original")]
    for name in VARIANT_NAMES:
        area = int(masks[name].sum())
        label = f"{name} area={area}"
        if name != "base_estudo":
            label += f" rows={int(round(stats[name]['rows_adjusted']))}"
        tiles.append(add_label(STUDY.overlay_mask(rgb_u8, masks[name], (255, 70, 70)), label))
    tile_w = max(tile.width for tile in tiles)
    tile_h = max(tile.height for tile in tiles)
    panel = Image.new("RGB", (tile_w * len(tiles), tile_h), (24, 24, 24))
    for idx, tile in enumerate(tiles):
        panel.paste(tile, (idx * tile_w, 0))
    draw = ImageDraw.Draw(panel)
    draw.text((12, panel.height - 22), image_name, fill=(235, 235, 235))
    return panel


def save_variant_outputs(
    folder: Path,
    image_name: str,
    rgb_u8: np.ndarray,
    mask: np.ndarray,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    STUDY.mask_to_image(mask).save(folder / f"{Path(image_name).stem}__mask.png")
    STUDY.overlay_mask(rgb_u8, mask, (255, 70, 70)).save(folder / f"{Path(image_name).stem}__overlay.png", quality=95)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    variant_dirs = {name: OUTPUT_DIR / name for name in VARIANT_NAMES}
    for folder in variant_dirs.values():
        folder.mkdir(parents=True, exist_ok=True)
    comparison_dir = OUTPUT_DIR / "comparativo"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    image_paths = STUDY.load_image_paths()
    rows: list[dict[str, object]] = []
    contact_items: dict[str, list[tuple[str, Image.Image]]] = {name: [] for name in VARIANT_NAMES}

    for path in image_paths:
        rgb, ycbcr, rgb_u8 = STUDY.BASE.carregar_arrays(path)
        y = ycbcr[..., 0]
        cb = ycbcr[..., 1]
        cr = ycbcr[..., 2]

        base_grabcut = STUDY.BASE.segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)
        study = STUDY.segmentar_carcaca_estudo(rgb, y, cb, cr)
        if int(base_grabcut.sum()) > 0 and study.area_px > int(base_grabcut.sum() * 1.12):
            study.mask = base_grabcut.copy()
            study.area_px = int(base_grabcut.sum())
            study.selection = "fallback_base"

        masks = {"base_estudo": study.mask}
        stats = {"base_estudo": {"rows_adjusted": 0.0, "mean_shift_px": 0.0}}

        plate_mask, plate_stats = variant_left_plate_guard(study.mask, study.plate_bg)
        grad_mask, grad_stats = variant_left_gradient_lock(rgb, y, study.mask, study.plate_bg)
        masks["left_plate_guard"] = plate_mask
        masks["left_gradient_lock"] = grad_mask
        stats["left_plate_guard"] = plate_stats
        stats["left_gradient_lock"] = grad_stats

        for name in VARIANT_NAMES:
            save_variant_outputs(variant_dirs[name], path.name, rgb_u8, masks[name])
            contact_items[name].append((path.stem[-8:], STUDY.overlay_mask(rgb_u8, masks[name], (255, 70, 70))))

        panel = compose_comparison_panel(rgb_u8, path.name, masks, stats)
        panel.save(comparison_dir / f"{path.stem}__comparativo.png", quality=95)

        row = {
            "arquivo": path.name,
            "base_estudo_px": int(masks["base_estudo"].sum()),
            "left_plate_guard_px": int(masks["left_plate_guard"].sum()),
            "left_gradient_lock_px": int(masks["left_gradient_lock"].sum()),
            "plate_rows_adjusted": int(round(stats["left_plate_guard"]["rows_adjusted"])),
            "plate_mean_shift_px": round(stats["left_plate_guard"]["mean_shift_px"], 3),
            "gradient_rows_adjusted": int(round(stats["left_gradient_lock"]["rows_adjusted"])),
            "gradient_mean_shift_px": round(stats["left_gradient_lock"]["mean_shift_px"], 3),
        }
        rows.append(row)

    for name in VARIANT_NAMES:
        save_contact_sheet(variant_dirs[name], contact_items[name])

    with (OUTPUT_DIR / "summary.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    readme_lines = [
        "# Variantes para borda esquerda reta",
        "",
        "Objetivo:",
        "- testar duas correcoes locais sobre a mascara atual do estudo da carcaca",
        "",
        "Variantes:",
        "- `left_plate_guard`: comprime trechos esquerdos retos quando a placa domina o fundo imediato",
        "- `left_gradient_lock`: reposiciona a borda esquerda pela melhor transicao local de gradiente",
        "",
        "Pastas:",
        "- `base_estudo/`",
        "- `left_plate_guard/`",
        "- `left_gradient_lock/`",
        "- `comparativo/` com painel lado a lado por imagem",
        "",
        "Resumo:",
        "- `summary.csv` com area e quantidade de linhas ajustadas por variante",
    ]
    (OUTPUT_DIR / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
