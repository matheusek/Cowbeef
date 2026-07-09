from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.testar_percentual_gordura as base
import scripts.estudar_zonas_dinamicas_carcaca as zonas


DEFAULT_INPUT = Path(
    "banco de dados/Abate 18-02-26 - Versão 7C5JT2S4/"
    "_TZ-0300_2026_02_18_09-20-43.700465_r1-2_r2-3_r3-3_r4-3_r5-1_Excessiva.jpg"
)
DEFAULT_OUTPUT_DIR = Path("resultados/diagnostico_gordura_carcaca_2026-06-16")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compara variantes de segmentacao de gordura.")
    parser.add_argument("--inputs", nargs="*", type=Path, default=[DEFAULT_INPUT])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--contorno-refino", choices=("nenhum", "anti_placa_percentil"), default="anti_placa_percentil")
    return parser.parse_args()


def carregar(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rgb_img = Image.open(path).convert("RGB")
    rgb_uint8 = np.asarray(rgb_img, dtype=np.uint8)
    rgb = rgb_uint8.astype(np.float32)
    ycbcr = np.asarray(rgb_img.convert("YCbCr"), dtype=np.float32)
    return rgb, ycbcr[..., 0], ycbcr[..., 1], ycbcr[..., 2], rgb_uint8


def q(channel: np.ndarray, mask: np.ndarray, quantile: float) -> float:
    return base.quantile_clip(channel, mask, quantile)


def fat_feature_maps(
    rgb: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
    carcaca: np.ndarray,
) -> dict[str, np.ndarray]:
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    red_delta = cr - cb
    rg = r - g
    gb = g - b
    max_channel = np.maximum(np.maximum(r, g), b)
    min_channel = np.minimum(np.minimum(r, g), b)
    sat_norm = (max_channel - min_channel) / np.maximum(max_channel, 1.0)
    hsv_v = max_channel / 255.0
    hls_l = ((max_channel + min_channel) * 0.5) / 255.0
    chroma_l1 = np.abs(cb - 128.0) + np.abs(cr - 128.0)
    lab_l, lab_b = base.rgb_to_lab_l_b(rgb)

    warm_score = (0.64 * base.robust_norm_in_mask(lab_b, carcaca)) + (
        0.36 * base.robust_norm_in_mask(gb, carcaca)
    )
    bright_score = (
        0.34 * base.robust_norm_in_mask(y, carcaca)
        + 0.28 * base.robust_norm_in_mask(lab_l, carcaca)
        + 0.22 * base.robust_norm_in_mask(hsv_v, carcaca)
        + 0.16 * base.robust_norm_in_mask(hls_l, carcaca)
    )
    red_penalty = base.robust_norm_in_mask(np.maximum(red_delta, rg), carcaca)

    return {
        "red_delta": red_delta,
        "rg": rg,
        "gb": gb,
        "sat_norm": sat_norm,
        "chroma_l1": chroma_l1,
        "lab_l": lab_l,
        "lab_b": lab_b,
        "warm_score": warm_score,
        "bright_score": bright_score,
        "red_penalty": red_penalty,
    }


def refinar_gordura_sem_carne_escura(
    rgb: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
    carcaca: np.ndarray,
    gordura: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if not gordura.any():
        return gordura, {}

    f = fat_feature_maps(rgb, y, cb, cr, carcaca)
    warm_score = f["warm_score"]
    bright_score = f["bright_score"]
    red_penalty = f["red_penalty"]
    lab_b = f["lab_b"]
    gb = f["gb"]
    red_delta = f["red_delta"]
    sat_norm = f["sat_norm"]
    chroma_l1 = f["chroma_l1"]

    bright_anchor = gordura & (
        (
            (bright_score >= q(bright_score, carcaca, 0.58))
            & (warm_score >= q(warm_score, carcaca, 0.34))
            & (chroma_l1 <= q(chroma_l1, carcaca, 0.90))
        )
        | (
            (warm_score >= q(warm_score, carcaca, 0.66))
            & (bright_score >= q(bright_score, carcaca, 0.32))
        )
    )

    cold_shadow = gordura & (
        (bright_score <= q(bright_score, carcaca, 0.46))
        & (warm_score <= q(warm_score, carcaca, 0.54))
        & (lab_b <= q(lab_b, carcaca, 0.46))
    )
    blue_gray_shadow = gordura & (
        (lab_b <= q(lab_b, carcaca, 0.40))
        & (gb <= q(gb, carcaca, 0.42))
        & (bright_score <= q(bright_score, carcaca, 0.60))
    )
    red_dark_meat = gordura & (
        (red_delta >= q(red_delta, carcaca, 0.68))
        & (sat_norm >= q(sat_norm, carcaca, 0.48))
        & (bright_score <= q(bright_score, carcaca, 0.62))
        & (warm_score <= q(warm_score, carcaca, 0.64))
    )
    suspicious = cold_shadow | blue_gray_shadow | red_dark_meat

    near_bright_anchor = ndi.binary_dilation(bright_anchor, iterations=2) & gordura
    removable = suspicious & ~near_bright_anchor

    labels, total = ndi.label(gordura)
    cleaned = gordura.copy()
    for label_idx in range(1, total + 1):
        component = labels == label_idx
        area = int(component.sum())
        if area < 24:
            continue
        rem_area = int((removable & component).sum())
        anchor_area = int((bright_anchor & component).sum())
        if rem_area <= 0:
            continue
        rem_frac = rem_area / max(float(area), 1.0)
        anchor_frac = anchor_area / max(float(area), 1.0)
        if area >= 1000 and anchor_frac >= 0.25 and rem_frac <= 0.28:
            continue
        if rem_frac >= 0.30 and anchor_frac <= 0.12:
            cleaned &= ~component
        elif rem_frac >= 0.16 and anchor_frac <= 0.08:
            cleaned &= ~(removable & component)
        else:
            continue

    cleaned = ndi.binary_opening(cleaned, iterations=1)
    cleaned = ndi.binary_closing(cleaned, iterations=1)
    cleaned = base.filtrar_componentes(cleaned, min_area=base.FAT_RELATIVE_MIN_COMPONENT_AREA)
    return cleaned & carcaca, {
        "bright_anchor": bright_anchor,
        "cold_shadow": cold_shadow,
        "blue_gray_shadow": blue_gray_shadow,
        "red_dark_meat": red_dark_meat,
        "removable": removable,
    }


def draw_overlay(
    rgb_uint8: np.ndarray,
    carcaca: np.ndarray,
    gordura: np.ndarray,
    label: str,
    color: tuple[int, int, int],
) -> Image.Image:
    arr = np.dstack([rgb_uint8, np.full(rgb_uint8.shape[:2], 255, dtype=np.uint8)]).copy()
    fat_color = np.array([color[0], color[1], color[2], 255], dtype=np.float32)
    arr[gordura] = (arr[gordura].astype(np.float32) * 0.40 + fat_color * 0.60).astype(np.uint8)
    border = ndi.binary_dilation(carcaca, iterations=2) ^ carcaca
    arr[border] = np.array([40, 235, 95, 255], dtype=np.uint8)
    out = Image.fromarray(arr, mode="RGBA").convert("RGB")
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    draw.rectangle((8, 8, 8 + len(label) * 7 + 10, 28), fill=(10, 10, 10))
    draw.text((13, 13), label, fill=color, font=font)
    return out


def montar_painel(
    path: Path,
    rgb_uint8: np.ndarray,
    carcaca: np.ndarray,
    masks: dict[str, np.ndarray],
    out_dir: Path,
) -> tuple[Path, list[dict[str, object]]]:
    colors = {
        "gordura_atual": (0, 210, 255),
        "sem_carne_escura": (255, 215, 55),
        "removido": (255, 65, 65),
        "cold_shadow": (115, 155, 255),
        "blue_gray_shadow": (80, 220, 255),
        "red_dark_meat": (255, 95, 95),
        "bright_anchor": (90, 240, 95),
    }
    items = [("original", None)] + list(masks.items())
    thumb_w, thumb_h = 260, 560
    cols = 3
    rows = (len(items) + cols - 1) // cols
    panel = Image.new("RGB", (cols * thumb_w, rows * thumb_h), (20, 20, 20))
    csv_rows: list[dict[str, object]] = []
    for idx, (label, mask) in enumerate(items):
        if mask is None:
            img = Image.fromarray(rgb_uint8, mode="RGB")
        else:
            img = draw_overlay(rgb_uint8, carcaca, mask, label, colors.get(label, (255, 255, 255)))
            csv_rows.append(
                {
                    "arquivo": str(path),
                    "mascara": label,
                    "px": int(mask.sum()),
                    "pct_carcaca": round((float(mask.sum()) / max(float(carcaca.sum()), 1.0)) * 100.0, 4),
                }
            )
        img.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        x = (idx % cols) * thumb_w + (thumb_w - img.width) // 2
        y = (idx // cols) * thumb_h
        panel.paste(img, (x, y))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{path.stem}_diagnostico_gordura.jpg"
    panel.save(out_path, quality=92)
    return out_path, csv_rows


def processar(path: Path, out_dir: Path, contorno_refino: str) -> list[dict[str, object]]:
    rgb, y, cb, cr, rgb_uint8 = carregar(path)
    runtime = zonas.get_runtime_module()
    carcaca = runtime.segmentar_carcaca(rgb, y, cb, cr)
    if contorno_refino == "anti_placa_percentil":
        carcaca = zonas.refinar_contorno_anti_placa_percentil(carcaca)

    gordura_atual = base.segmentar_gordura_por_metodo("relative_warm", rgb, y, cb, cr, carcaca)
    gordura_refinada, debug = refinar_gordura_sem_carne_escura(rgb, y, cb, cr, carcaca, gordura_atual)
    removido = gordura_atual & ~gordura_refinada
    masks = {
        "gordura_atual": gordura_atual,
        "sem_carne_escura": gordura_refinada,
        "removido": removido,
        **debug,
    }
    out_path, rows = montar_painel(path, rgb_uint8, carcaca, masks, out_dir)
    print(f"painel={out_path}")
    return rows


def main() -> None:
    args = parse_args()
    all_rows: list[dict[str, object]] = []
    for path in args.inputs:
        all_rows.extend(processar(path, args.output_dir, args.contorno_refino))
    csv_path = args.output_dir / "metricas_gordura.csv"
    if all_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
    print(f"csv={csv_path}")


if __name__ == "__main__":
    main()
