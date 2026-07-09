from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = ROOT / "scripts" / "testar_percentual_gordura.py"
DEFAULT_INPUT_DIR = ROOT / "banco de dados" / "rotulacao_manual_orientacao_15_2026-03-17" / "imagens"
DEFAULT_OUTPUT_DIR = ROOT / "resultados_debug_carcaca_rotulacao_2026-03-25" / "contorno_leve"
CASCADE_AREA_RATIO_MIN = 0.12
CASCADE_AREA_RATIO_MAX = 0.72
CASCADE_BORDER_TOUCH_RATIO_MAX = 0.55


def load_base_module():
    spec = importlib.util.spec_from_file_location("prima_contorno_base", BASE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BASE = load_base_module()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="*", help="Lista de imagens para processar")
    parser.add_argument("--input-list", dest="input_list", help="Arquivo texto com uma imagem por linha")
    parser.add_argument(
        "--input-dir",
        dest="input_dir",
        default=str(DEFAULT_INPUT_DIR),
        help="Pasta com imagens JPG para processar quando nenhuma entrada explicita for passada",
    )
    parser.add_argument(
        "--output-dir",
        dest="output_dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Pasta onde salvar mascaras, overlays e resumo.csv",
    )
    parser.add_argument(
        "--recursive",
        dest="recursive",
        action="store_true",
        help="Busca imagens JPG recursivamente dentro de --input-dir",
    )
    parser.add_argument(
        "--save-original",
        dest="save_original",
        action="store_true",
        help="Salva tambem a imagem original junto da mascara e do overlay",
    )
    parser.add_argument(
        "--only-overlay",
        dest="only_overlay",
        action="store_true",
        help="Salva apenas o overlay do contorno.",
    )
    parser.add_argument(
        "--method",
        dest="method",
        default="cascata",
        choices=["cascata", "heuristica", "grabcut_crop", "grabcut_crop_guard", "grabcut", "lateral_bg"],
        help="Metodo de segmentacao a usar.",
    )
    return parser.parse_args()


def resolver_inputs(args: argparse.Namespace) -> list[Path]:
    if args.inputs:
        return [Path(item) for item in args.inputs]
    if args.input_list:
        linhas = Path(args.input_list).read_text(encoding="utf-8").splitlines()
        return [Path(item.strip()) for item in linhas if item.strip()]

    input_dir = Path(args.input_dir)
    patterns = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
    if args.recursive:
        paths = []
        for pattern in patterns:
            paths.extend(input_dir.rglob(pattern))
        return sorted(paths)
    paths = []
    for pattern in patterns:
        paths.extend(input_dir.glob(pattern))
    return sorted(paths)


def calcular_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if xs.size == 0:
        return 0, 0, 0, 0
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def calcular_area_ratio(mask: np.ndarray) -> float:
    h, w = mask.shape
    return float(mask.sum()) / max(1, h * w)


def mascara_suspeita(mask: np.ndarray) -> bool:
    if not mask.any():
        return True
    area_ratio = calcular_area_ratio(mask)
    if area_ratio < CASCADE_AREA_RATIO_MIN or area_ratio > CASCADE_AREA_RATIO_MAX:
        return True
    row_has = mask.any(axis=1)
    if row_has.any():
        left_touch = float(np.mean(np.argmax(mask, axis=1)[row_has] <= 1))
        right_touch = float(
            np.mean((mask.shape[1] - 1 - np.argmax(mask[:, ::-1], axis=1))[row_has] >= (mask.shape[1] - 2))
        )
        if left_touch > CASCADE_BORDER_TOUCH_RATIO_MAX or right_touch > CASCADE_BORDER_TOUCH_RATIO_MAX:
            return True
    return bool(BASE.mascara_carcaca_ruim(mask))


def segmentar_carcaca_grabcut_crop_guard(
    rgb: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
) -> tuple[str, np.ndarray]:
    grabcut_mask = BASE.segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)
    if mascara_suspeita(grabcut_mask):
        heuristica_mask = BASE.segmentar_carcaca(rgb, y, cb, cr)
        if not mascara_suspeita(heuristica_mask):
            return "grabcut_crop_guard:heuristica", heuristica_mask
    return "grabcut_crop", grabcut_mask


def segmentar_carcaca_em_cascata(
    rgb: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
    forced_method: str,
) -> tuple[str, np.ndarray]:
    if forced_method != "cascata":
        if forced_method == "lateral_bg":
            return forced_method, segmentar_carcaca_lateral_bg(rgb, y, cb, cr)
        if forced_method == "grabcut_crop_guard":
            return segmentar_carcaca_grabcut_crop_guard(rgb, y, cb, cr)
        return forced_method, BASE.segmentar_carcaca_por_metodo(forced_method, rgb, y, cb, cr)

    metodo = "heuristica"
    carcaca = BASE.segmentar_carcaca(rgb, y, cb, cr)
    if not mascara_suspeita(carcaca) or BASE.cv2 is None:
        return metodo, carcaca

    metodo, carcaca = segmentar_carcaca_grabcut_crop_guard(rgb, y, cb, cr)
    if not mascara_suspeita(carcaca):
        return metodo, carcaca

    metodo = "grabcut"
    carcaca = BASE.segmentar_carcaca_grabcut(rgb, y, cb, cr)
    return metodo, carcaca


def segmentar_carcaca_lateral_bg(
    rgb: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
) -> np.ndarray:
    if not BASE.detectar_visualizacao_lateral(rgb, y):
        return BASE.segmentar_carcaca_heuristica(rgb, y, cb, cr)

    carcaca = BASE.segmentar_carcaca_visualizacao_lateral(rgb, y)
    if not carcaca.any():
        return carcaca
    carcaca = BASE.segmentar_carcaca_por_fundo(rgb, y, carcaca)
    carcaca = BASE.expandir_carcaca_recall(rgb, y, carcaca)
    carcaca = BASE.refinar_carcaca_por_roi(rgb, y, carcaca)
    carcaca = BASE.componente_central(carcaca)
    return BASE.suavizar_contorno_carcaca(carcaca)


def refinar_mascara_lateral(rgb: np.ndarray, y: np.ndarray, carcaca: np.ndarray) -> np.ndarray:
    if not carcaca.any():
        return carcaca
    if not mascara_apta_refino(carcaca):
        return carcaca
    refinada = expandir_tecido_conectado(rgb, y, carcaca)
    _, right_y, _ = BASE.calcular_medianas_laterais_por_linha(rgb, y)
    refinada = BASE.remover_faixa_clara_direita(refinada, y, right_y)
    refinada = regularizar_topo_lateral(refinada)
    refinada = BASE.regularizar_mascara_lateral_reduzida(refinada)
    refinada = BASE.suavizar_silhueta_lateral(refinada)
    return refinada if refinada.any() else carcaca


def mascara_apta_refino(mask: np.ndarray) -> bool:
    ys, xs = np.where(mask)
    if xs.size == 0:
        return False
    h, w = mask.shape
    bbox_h = int(ys.max() - ys.min() + 1)
    bbox_w = int(xs.max() - xs.min() + 1)
    area_ratio = float(mask.sum()) / float(h * w)
    return (
        area_ratio >= 0.18
        and area_ratio <= 0.44
        and (bbox_h / max(1, h)) >= 0.72
        and (bbox_w / max(1, w)) <= 0.92
    )


def expandir_tecido_conectado(rgb: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    h, w = mask.shape
    warm = (rgb[..., 0] - rgb[..., 2]) + (0.45 * (rgb[..., 1] - rgb[..., 2]))
    y_mean = ndi.uniform_filter(y, size=9)
    y_mean2 = ndi.uniform_filter(y * y, size=9)
    y_std = np.sqrt(np.maximum(y_mean2 - (y_mean * y_mean), 0.0))
    y_grad = np.hypot(ndi.sobel(y, axis=0), ndi.sobel(y, axis=1))
    left_y, right_y, left_warm = BASE.calcular_medianas_laterais_por_linha(rgb, y)
    right_limit = BASE.calcular_limite_faixa_clara_direita(y, right_y)

    row_has = mask.any(axis=1)
    ys = np.flatnonzero(row_has)
    if ys.size == 0:
        return mask

    left = np.argmax(mask, axis=1).astype(np.float32)
    right = (w - 1 - np.argmax(mask[:, ::-1], axis=1)).astype(np.float32)
    left[~row_has] = np.nan
    right[~row_has] = np.nan
    y_coords = np.arange(h, dtype=np.float32)
    left = np.interp(y_coords, y_coords[row_has], left[row_has]).astype(np.float32)
    right = np.interp(y_coords, y_coords[row_has], right[row_has]).astype(np.float32)
    left = ndi.median_filter(left, size=19, mode="nearest")
    right = ndi.median_filter(right, size=19, mode="nearest")

    inner_ring = mask & ~ndi.binary_erosion(mask, iterations=18)
    if not inner_ring.any():
        return mask
    warm_min = float(np.percentile(warm[inner_ring], 20))
    std_min = float(np.percentile(y_std[inner_ring], 20))
    grad_min = float(np.percentile(y_grad[inner_ring], 20))
    y_min = float(np.percentile(y[inner_ring], 10))

    x_coords = np.arange(w, dtype=np.float32)[None, :]
    upper = ys[0] + int(round((ys[-1] - ys[0] + 1) * 0.28))
    lower = ys[0] + int(round((ys[-1] - ys[0] + 1) * 0.82))
    margin_left = np.where(y_coords < upper, 12.0, np.where(y_coords < lower, 26.0, 18.0))
    margin_right = np.where(y_coords < upper, 12.0, np.where(y_coords < lower, 34.0, 24.0))
    envelope = (x_coords >= (left - margin_left)[:, None]) & (x_coords <= (right + margin_right)[:, None])
    envelope &= x_coords <= (right_limit[:, None] - 3.0)

    warm_thr = np.maximum(warm_min, left_warm[:, None] - 4.0)
    std_thr = max(3.8, std_min * 0.90)
    grad_thr = max(10.0, grad_min * 0.92)
    candidates = envelope & (y > max(40.0, y_min - 18.0))
    candidates &= (
        ((warm >= warm_thr) & (y_std >= std_thr))
        | (y_grad >= grad_thr)
        | ((warm >= (warm_min + 3.0)) & (y >= (y_min - 8.0)))
    )
    candidates[:, : max(4, int(round(w * 0.015)))] = False
    candidates[:, max(w - 4, 0):] = False

    grown = ndi.binary_dilation(mask, iterations=2)
    grown = ndi.binary_propagation(grown, mask=(candidates | grown))
    grown = ndi.binary_closing(grown, iterations=1)
    grown = ndi.binary_fill_holes(grown)
    return BASE.componente_central(grown)


def regularizar_topo_lateral(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    h, w = mask.shape
    row_has = mask.any(axis=1)
    ys = np.flatnonzero(row_has)
    if ys.size == 0:
        return mask
    top = int(ys[0])
    bottom = int(ys[-1])
    body_h = bottom - top + 1
    if body_h < 120:
        return mask

    head_end = min(bottom, top + int(round(body_h * 0.22)))
    warmup_end = min(head_end, top + max(6, int(round(body_h * 0.05))))
    left = np.argmax(mask, axis=1).astype(np.float32)
    right = (w - 1 - np.argmax(mask[:, ::-1], axis=1)).astype(np.float32)
    centers = (left + right) * 0.5
    widths = (right - left + 1.0).astype(np.float32)

    base_width = float(np.percentile(widths[top:warmup_end + 1], 75))
    max_step = 1.2
    clamped_widths = widths.copy()
    clamped_widths[top] = min(clamped_widths[top], base_width)
    for row_idx in range(top + 1, head_end + 1):
        allowed = max(base_width, clamped_widths[row_idx - 1] + max_step)
        clamped_widths[row_idx] = min(clamped_widths[row_idx], allowed)

    centers[top:head_end + 1] = ndi.median_filter(centers[top:head_end + 1], size=11, mode="nearest")
    centers[top:head_end + 1] = ndi.gaussian_filter1d(centers[top:head_end + 1], sigma=1.8, mode="nearest")

    out = mask.copy()
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    top_rows = np.arange(h)[:, None]
    left_new = centers - ((clamped_widths - 1.0) * 0.5)
    right_new = centers + ((clamped_widths - 1.0) * 0.5)
    top_mask = (
        (top_rows >= top)
        & (top_rows <= head_end)
        & (x_coords >= left_new[:, None])
        & (x_coords <= right_new[:, None])
    )
    out[top:head_end + 1, :] = top_mask[top:head_end + 1, :]
    out = ndi.binary_closing(out, iterations=1)
    out = ndi.binary_fill_holes(out)
    return BASE.componente_central(out)


def montar_overlay_contorno(rgb: np.ndarray, carcaca: np.ndarray, bbox: tuple[int, int, int, int]) -> Image.Image:
    base = Image.fromarray(rgb.astype(np.uint8), mode="RGB").convert("RGBA")
    overlay = np.zeros((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    fill = ndi.binary_erosion(carcaca, iterations=1)
    border = ndi.binary_dilation(carcaca, iterations=2) ^ fill
    overlay[fill] = np.array([40, 210, 100, 48], dtype=np.uint8)
    overlay[border] = np.array([70, 255, 140, 255], dtype=np.uint8)
    composed = Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA")).convert("RGB")

    x0, y0, x1, y1 = bbox
    if (x1 > x0) and (y1 > y0):
        draw = ImageDraw.Draw(composed)
        draw.rectangle([(x0, y0), (x1, y1)], outline=(255, 220, 70), width=2)
    return composed


def salvar_resultados(
    path: Path,
    rgb: np.ndarray,
    carcaca: np.ndarray,
    output_dir: Path,
    save_original: bool,
    only_overlay: bool,
) -> dict[str, object]:
    nome_base = path.stem
    prefixo = f"{nome_base}__"
    bbox = calcular_bbox(carcaca)
    overlay = montar_overlay_contorno(rgb, carcaca, bbox)
    if save_original and not only_overlay:
        Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(output_dir / f"{prefixo}original.jpg", quality=95)
    overlay.save(output_dir / f"{prefixo}overlay_contorno.png", quality=95)
    if not only_overlay:
        BASE.mask_to_image(carcaca).save(output_dir / f"{prefixo}mascara_carcaca.png")

    carcaca_px = int(carcaca.sum())
    area_ratio = calcular_area_ratio(carcaca)
    return {
        "arquivo": path.name,
        "carcaca_px": carcaca_px,
        "area_ratio": area_ratio,
        "bbox_xyxy": f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}",
    }


def salvar_resumo(rows: list[dict[str, object]], output_dir: Path) -> None:
    csv_path = output_dir / "resumo.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["arquivo", "metodo", "elapsed_ms", "carcaca_px", "area_ratio", "bbox_xyxy"])
        for row in rows:
            writer.writerow(
                [
                    row["arquivo"],
                    row["metodo"],
                    f"{float(row['elapsed_ms']):.3f}",
                    row["carcaca_px"],
                    f"{float(row['area_ratio']):.6f}",
                    row["bbox_xyxy"],
                ]
            )

    has_original = rows and any((output_dir / f"{Path(str(row['arquivo'])).stem}__original.jpg").exists() for row in rows)
    has_mask = rows and any((output_dir / f"{Path(str(row['arquivo'])).stem}__mascara_carcaca.png").exists() for row in rows)
    readme = [
        "Extracao leve do contorno da carcaca.",
        "",
        "Pipeline usado:",
        "- `grabcut_crop` quando for escolhido explicitamente",
        "- `cascata` usa heuristica leve e so cai para outros metodos quando necessario",
        "- sem classificador e sem calculo de gordura",
        "- saida focada em mascara binaria e overlay de depuracao",
        "",
        "Arquivos por imagem:",
        "- `<nome>__overlay_contorno.png`",
    ]
    if has_mask:
        readme.append("- `<nome>__mascara_carcaca.png`")
    if has_original:
        readme.append("- `<nome>__original.jpg`")
    (output_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs = resolver_inputs(args)
    if not inputs:
        raise FileNotFoundError("Nenhuma imagem JPG/PNG encontrada para processar.")

    rows: list[dict[str, object]] = []
    for path in inputs:
        rgb, ycbcr, _ = BASE.carregar_arrays(path)
        y, cb, cr = [ycbcr[..., idx] for idx in range(3)]
        t0 = time.perf_counter()
        metodo, carcaca = segmentar_carcaca_em_cascata(rgb, y, cb, cr, forced_method=args.method)
        carcaca = refinar_mascara_lateral(rgb, y, carcaca)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        row = salvar_resultados(
            path,
            rgb,
            carcaca,
            output_dir,
            save_original=args.save_original,
            only_overlay=args.only_overlay,
        )
        row["metodo"] = metodo
        row["elapsed_ms"] = elapsed_ms
        rows.append(row)

    salvar_resumo(rows, output_dir)


if __name__ == "__main__":
    main()
