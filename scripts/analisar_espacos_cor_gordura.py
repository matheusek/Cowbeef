from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


ROOT_DIR = Path(__file__).resolve().parents[1]
TESTER_PATH = ROOT_DIR / "scripts" / "testar_percentual_gordura.py"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "resultados" / "analise_espacos_cor_gordura_2026-04-01"
DEFAULT_INPUT_LIST = Path("/tmp/prima_20_inputs_20260327_resultados_20260401.txt")


def load_tester_module():
    spec = importlib.util.spec_from_file_location("prima_tester", TESTER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Falha ao carregar modulo: {TESTER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="*", help="Imagens para analisar")
    parser.add_argument("--input-list", dest="input_list", help="Arquivo com uma imagem por linha")
    parser.add_argument("--output-dir", dest="output_dir", default=str(DEFAULT_OUTPUT_DIR), help="Pasta de saida")
    parser.add_argument("--max-images", dest="max_images", type=int, default=20, help="Limite de imagens")
    return parser.parse_args()


def resolve_inputs(args: argparse.Namespace) -> list[Path]:
    if args.inputs:
        paths = [Path(item) for item in args.inputs]
    elif args.input_list:
        lines = Path(args.input_list).read_text(encoding="utf-8").splitlines()
        paths = [Path(item.strip()) for item in lines if item.strip()]
    elif DEFAULT_INPUT_LIST.exists():
        lines = DEFAULT_INPUT_LIST.read_text(encoding="utf-8").splitlines()
        paths = [Path(item.strip()) for item in lines if item.strip()]
    else:
        paths = sorted((ROOT_DIR / "banco de dados" / "2026-03-27-resultados").glob("*.png"))
    limit = max(1, args.max_images)
    return paths[:limit]


def rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb_norm = rgb.astype(np.float32) / 255.0
    r = rgb_norm[..., 0]
    g = rgb_norm[..., 1]
    b = rgb_norm[..., 2]
    maxc = np.max(rgb_norm, axis=2)
    minc = np.min(rgb_norm, axis=2)
    delta = maxc - minc

    h = np.zeros_like(maxc, dtype=np.float32)
    s = np.zeros_like(maxc, dtype=np.float32)
    v = maxc.astype(np.float32)

    nonzero = maxc > 1e-6
    s[nonzero] = delta[nonzero] / maxc[nonzero]

    mask = delta > 1e-6
    r_mask = mask & (maxc == r)
    g_mask = mask & (maxc == g)
    b_mask = mask & (maxc == b)
    h[r_mask] = ((g[r_mask] - b[r_mask]) / delta[r_mask]) % 6.0
    h[g_mask] = ((b[g_mask] - r[g_mask]) / delta[g_mask]) + 2.0
    h[b_mask] = ((r[b_mask] - g[b_mask]) / delta[b_mask]) + 4.0
    h = (h / 6.0).astype(np.float32)
    return h, s, v


def rgb_to_hls(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb_norm = rgb.astype(np.float32) / 255.0
    r = rgb_norm[..., 0]
    g = rgb_norm[..., 1]
    b = rgb_norm[..., 2]
    maxc = np.max(rgb_norm, axis=2)
    minc = np.min(rgb_norm, axis=2)
    delta = maxc - minc

    h = np.zeros_like(maxc, dtype=np.float32)
    l = ((maxc + minc) * 0.5).astype(np.float32)
    s = np.zeros_like(maxc, dtype=np.float32)

    mask = delta > 1e-6
    denom = 1.0 - np.abs((2.0 * l) - 1.0)
    valid = mask & (denom > 1e-6)
    s[valid] = delta[valid] / denom[valid]

    r_mask = mask & (maxc == r)
    g_mask = mask & (maxc == g)
    b_mask = mask & (maxc == b)
    h[r_mask] = ((g[r_mask] - b[r_mask]) / delta[r_mask]) % 6.0
    h[g_mask] = ((b[g_mask] - r[g_mask]) / delta[g_mask]) + 2.0
    h[b_mask] = ((r[b_mask] - g[b_mask]) / delta[b_mask]) + 4.0
    h = (h / 6.0).astype(np.float32)
    return h, l, s


def rgb_to_lab(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb_norm = rgb.astype(np.float32) / 255.0
    rgb_linear = np.where(
        rgb_norm <= 0.04045,
        rgb_norm / 12.92,
        ((rgb_norm + 0.055) / 1.055) ** 2.4,
    )

    x = (
        (0.4124564 * rgb_linear[..., 0])
        + (0.3575761 * rgb_linear[..., 1])
        + (0.1804375 * rgb_linear[..., 2])
    )
    y = (
        (0.2126729 * rgb_linear[..., 0])
        + (0.7151522 * rgb_linear[..., 1])
        + (0.0721750 * rgb_linear[..., 2])
    )
    z = (
        (0.0193339 * rgb_linear[..., 0])
        + (0.1191920 * rgb_linear[..., 1])
        + (0.9503041 * rgb_linear[..., 2])
    )

    x /= 0.95047
    z /= 1.08883

    epsilon = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > epsilon, np.cbrt(t), ((kappa * t) + 16.0) / 116.0)

    fx = f(x)
    fy = f(y)
    fz = f(z)

    l = (116.0 * fy) - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return l.astype(np.float32), a.astype(np.float32), b.astype(np.float32)


def normalize_channel(channel: np.ndarray, carcaca: np.ndarray, symmetric: bool = False) -> np.ndarray:
    valid = channel[carcaca] if carcaca.any() else channel.reshape(-1)
    if valid.size == 0:
        return np.zeros(channel.shape, dtype=np.uint8)

    if symmetric:
        limit = float(np.percentile(np.abs(valid), 98.0))
        limit = max(limit, 1e-6)
        scaled = (channel + limit) / (2.0 * limit)
    else:
        low = float(np.percentile(valid, 2.0))
        high = float(np.percentile(valid, 98.0))
        if high <= low:
            high = low + 1.0
        scaled = (channel - low) / (high - low)

    scaled = np.clip(scaled, 0.0, 1.0)
    scaled[~carcaca] = 0.0
    return np.round(scaled * 255.0).astype(np.uint8)


def gray_to_rgb(gray: np.ndarray) -> Image.Image:
    return Image.fromarray(gray, mode="L").convert("RGB")


def mask_overlay(rgb_uint8: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> Image.Image:
    base = rgb_uint8.astype(np.float32).copy()
    tint = np.asarray(color, dtype=np.float32)
    base[mask] = (0.45 * base[mask]) + (0.55 * tint)
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")


def build_grid(module, tiles: list[Image.Image], columns: int) -> Image.Image:
    if not tiles:
        raise ValueError("Nenhum tile para montar grid")
    rows = (len(tiles) + columns - 1) // columns
    tile_w = max(tile.width for tile in tiles)
    tile_h = max(tile.height for tile in tiles)
    canvas = Image.new("RGB", (columns * tile_w, rows * tile_h), (12, 12, 12))
    for idx, tile in enumerate(tiles):
        row = idx // columns
        col = idx % columns
        canvas.paste(tile, (col * tile_w, row * tile_h))
    return canvas


def prepare_tile(module, image: Image.Image, label: str) -> Image.Image:
    return module.add_label(image.convert("RGB"), label)


def clean_candidate(module, mask: np.ndarray, min_area: int = 36) -> np.ndarray:
    mask = ndi.binary_opening(mask, iterations=1)
    mask = ndi.binary_closing(mask, iterations=1)
    mask = ndi.binary_fill_holes(mask)
    return module.filtrar_componentes(mask, min_area=min_area)


def build_candidate_masks(
    module,
    carcaca: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
    hsv_s: np.ndarray,
    hsv_v: np.ndarray,
    hls_l: np.ndarray,
    hls_s: np.ndarray,
    lab_l: np.ndarray,
    lab_a: np.ndarray,
    lab_b: np.ndarray,
) -> dict[str, np.ndarray]:
    chroma_l1 = np.abs(cb - 128.0) + np.abs(cr - 128.0)
    red_delta = cr - cb
    if not carcaca.any():
        empty = np.zeros_like(carcaca, dtype=bool)
        return {
            "gordura_ycbcr": empty,
            "gordura_hsv": empty,
            "gordura_hls": empty,
            "gordura_lab": empty,
            "gordura_union": empty,
        }

    y_valid = y[carcaca]
    chroma_valid = chroma_l1[carcaca]
    red_valid = red_delta[carcaca]
    hsv_s_valid = hsv_s[carcaca]
    hsv_v_valid = hsv_v[carcaca]
    hls_l_valid = hls_l[carcaca]
    hls_s_valid = hls_s[carcaca]
    lab_l_valid = lab_l[carcaca]
    lab_a_valid = lab_a[carcaca]
    lab_b_valid = lab_b[carcaca]

    ycbcr = carcaca & (y >= np.quantile(y_valid, 0.62))
    ycbcr &= chroma_l1 <= np.quantile(chroma_valid, 0.52)
    ycbcr &= red_delta <= np.quantile(red_valid, 0.68)

    hsv = carcaca & (hsv_v >= np.quantile(hsv_v_valid, 0.62))
    hsv &= hsv_s <= np.quantile(hsv_s_valid, 0.42)

    hls = carcaca & (hls_l >= np.quantile(hls_l_valid, 0.62))
    hls &= hls_s <= np.quantile(hls_s_valid, 0.44)

    a_center = float(np.median(lab_a_valid))
    a_distance = np.abs(lab_a - a_center)
    a_distance_valid = a_distance[carcaca]
    lab = carcaca & (lab_l >= np.quantile(lab_l_valid, 0.62))
    lab &= a_distance <= np.quantile(a_distance_valid, 0.52)
    lab &= lab_b >= np.quantile(lab_b_valid, 0.36)
    lab &= lab_b <= np.quantile(lab_b_valid, 0.90)

    ycbcr = clean_candidate(module, ycbcr)
    hsv = clean_candidate(module, hsv)
    hls = clean_candidate(module, hls)
    lab = clean_candidate(module, lab)
    union = clean_candidate(module, ycbcr | hsv | hls | lab, min_area=48)

    return {
        "gordura_ycbcr": ycbcr,
        "gordura_hsv": hsv,
        "gordura_hls": hls,
        "gordura_lab": lab,
        "gordura_union": union,
    }


def save_image(path: Path, image: Image.Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def analyze_image(module, image_path: Path, output_dir: Path) -> dict[str, str]:
    rgb, ycbcr, rgb_uint8 = module.carregar_arrays(image_path)
    y = ycbcr[..., 0].astype(np.float32)
    cb = ycbcr[..., 1].astype(np.float32)
    cr = ycbcr[..., 2].astype(np.float32)

    carcaca = module.segmentar_carcaca(rgb, y, cb, cr)
    gordura = module.segmentar_gordura(rgb, y, cb, cr, carcaca)

    hsv_h, hsv_s, hsv_v = rgb_to_hsv(rgb_uint8)
    hls_h, hls_l, hls_s = rgb_to_hls(rgb_uint8)
    lab_l, lab_a, lab_b = rgb_to_lab(rgb_uint8)

    chroma_l1 = np.abs(cb - 128.0) + np.abs(cr - 128.0)
    red_delta = cr - cb
    candidate_masks = build_candidate_masks(
        module=module,
        carcaca=carcaca,
        y=y,
        cb=cb,
        cr=cr,
        hsv_s=hsv_s,
        hsv_v=hsv_v,
        hls_l=hls_l,
        hls_s=hls_s,
        lab_l=lab_l,
        lab_a=lab_a,
        lab_b=lab_b,
    )

    original = Image.fromarray(rgb_uint8, mode="RGB")
    carcaca_img = module.mask_to_image(carcaca).convert("RGB")
    gordura_img = module.mask_to_image(gordura).convert("RGB")
    gordura_overlay = mask_overlay(rgb_uint8, gordura, (245, 245, 245))
    union_overlay = mask_overlay(rgb_uint8, candidate_masks["gordura_union"], (255, 235, 160))

    channel_tiles = [
        prepare_tile(module, original, "Original"),
        prepare_tile(module, carcaca_img, "Mascara carcaca"),
        prepare_tile(module, gordura_img, "Gordura atual"),
        prepare_tile(module, gordura_overlay, "Overlay gordura"),
        prepare_tile(module, gray_to_rgb(normalize_channel(y, carcaca)), "YCbCr Y"),
        prepare_tile(module, gray_to_rgb(normalize_channel(chroma_l1, carcaca)), "YCbCr chroma L1"),
        prepare_tile(module, gray_to_rgb(normalize_channel(red_delta, carcaca, symmetric=True)), "YCbCr Cr-Cb"),
        prepare_tile(module, gray_to_rgb(normalize_channel(hsv_s, carcaca)), "HSV S"),
        prepare_tile(module, gray_to_rgb(normalize_channel(hsv_v, carcaca)), "HSV V"),
        prepare_tile(module, gray_to_rgb(normalize_channel(hls_l, carcaca)), "HLS L"),
        prepare_tile(module, gray_to_rgb(normalize_channel(hls_s, carcaca)), "HLS S"),
        prepare_tile(module, gray_to_rgb(normalize_channel(lab_l, carcaca)), "Lab L*"),
        prepare_tile(module, gray_to_rgb(normalize_channel(lab_a, carcaca, symmetric=True)), "Lab a*"),
        prepare_tile(module, gray_to_rgb(normalize_channel(lab_b, carcaca, symmetric=True)), "Lab b*"),
        prepare_tile(module, gray_to_rgb(normalize_channel(hsv_h, carcaca)), "HSV H"),
        prepare_tile(module, union_overlay, "Union candidatos"),
    ]
    channel_panel = build_grid(module, channel_tiles, columns=4)

    mask_tiles = [
        prepare_tile(module, gordura_img, "Gordura atual"),
        prepare_tile(module, module.mask_to_image(candidate_masks["gordura_ycbcr"]).convert("RGB"), "Candidato YCbCr"),
        prepare_tile(module, module.mask_to_image(candidate_masks["gordura_hsv"]).convert("RGB"), "Candidato HSV"),
        prepare_tile(module, module.mask_to_image(candidate_masks["gordura_hls"]).convert("RGB"), "Candidato HLS"),
        prepare_tile(module, module.mask_to_image(candidate_masks["gordura_lab"]).convert("RGB"), "Candidato Lab"),
        prepare_tile(module, module.mask_to_image(candidate_masks["gordura_union"]).convert("RGB"), "Uniao candidatos"),
        prepare_tile(module, mask_overlay(rgb_uint8, candidate_masks["gordura_ycbcr"], (160, 220, 255)), "Overlay YCbCr"),
        prepare_tile(module, union_overlay, "Overlay uniao"),
    ]
    mask_panel = build_grid(module, mask_tiles, columns=4)

    image_output_dir = output_dir / "espacos_cor"
    channels_path = image_output_dir / f"{image_path.stem}__espacos_cor_canais.png"
    masks_path = image_output_dir / f"{image_path.stem}__espacos_cor_mascaras.png"
    save_image(channels_path, channel_panel)
    save_image(masks_path, mask_panel)

    return {
        "nome": image_path.name,
        "canais_path": str(channels_path.relative_to(ROOT_DIR)),
        "mascaras_path": str(masks_path.relative_to(ROOT_DIR)),
        "carcaca_px": str(int(carcaca.sum())),
        "gordura_px": str(int(gordura.sum())),
        "ycbcr_px": str(int(candidate_masks["gordura_ycbcr"].sum())),
        "hsv_px": str(int(candidate_masks["gordura_hsv"].sum())),
        "hls_px": str(int(candidate_masks["gordura_hls"].sum())),
        "lab_px": str(int(candidate_masks["gordura_lab"].sum())),
        "union_px": str(int(candidate_masks["gordura_union"].sum())),
    }


def save_summary(rows: list[dict[str, str]], output_dir: Path) -> None:
    summary_path = output_dir / "espacos_cor" / "resumo.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "nome",
                "canais_path",
                "mascaras_path",
                "carcaca_px",
                "gordura_px",
                "ycbcr_px",
                "hsv_px",
                "hls_px",
                "lab_px",
                "union_px",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    module = load_tester_module()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT_DIR / output_dir
    inputs = resolve_inputs(args)
    rows = [analyze_image(module, image_path, output_dir) for image_path in inputs]
    save_summary(rows, output_dir)


if __name__ == "__main__":
    main()
