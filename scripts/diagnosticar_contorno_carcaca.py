from __future__ import annotations

import argparse
import csv
import importlib
from pathlib import Path
import random
import sys
import types

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.testar_percentual_gordura as base
import scripts.estudo_carcaca_sem_grabcut as alt


DEFAULT_INPUT = Path(
    "banco de dados/Abate 18-02-26 - Versão 7C5JT2S4/"
    "_TZ-0300_2026_02_18_09-20-43.700465_r1-2_r2-3_r3-3_r4-3_r5-1_Excessiva.jpg"
)
DEFAULT_OUTPUT_DIR = Path("resultados/diagnostico_contorno_carcaca_2026-06-15")
RUNTIME_PATH = Path("scripts/runtime_cvu300/script_prima_foods_7C5JT5S5.py")
_RUNTIME_MODULE = None
_SMART_CONTOUR_MODULE = None


def ensure_runtime_stubs() -> None:
    if "edge" not in sys.modules:
        edge = types.ModuleType("edge")

        class _Dummy:
            def __init__(self, *args, **kwargs):
                pass

            @staticmethod
            def get(*args, **kwargs):
                return None

            @staticmethod
            def set(*args, **kwargs):
                return None

            def __call__(self, *args, **kwargs):
                return None

        edge.ImageInputStream = _Dummy
        edge.ImageOutputStream = _Dummy
        edge.VarHandler = _Dummy
        sys.modules["edge"] = edge

    if "edge.utils" not in sys.modules:
        edge_utils = types.ModuleType("edge.utils")

        def get_path(*parts):
            return str(Path(*parts))

        edge_utils.get_path = get_path
        sys.modules["edge.utils"] = edge_utils

    if "system" not in sys.modules:
        sys.modules["system"] = types.ModuleType("system")

    if "system.system_vars" not in sys.modules:
        system_vars = types.ModuleType("system.system_vars")

        class SysHandler:
            @staticmethod
            def get(*args, **kwargs):
                return None

            @staticmethod
            def set(*args, **kwargs):
                return None

        system_vars.SysHandler = SysHandler
        sys.modules["system.system_vars"] = system_vars


def load_runtime_module():
    ensure_runtime_stubs()
    path = RUNTIME_PATH.resolve()
    source = path.read_text(encoding="utf-8")
    marker = "\ngarantir_variaveis_base()\n"
    if marker in source:
        source = source.split(marker, 1)[0]
    module_name = "prima_runtime_contorno_diagnostico"
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def get_runtime_module():
    global _RUNTIME_MODULE
    if _RUNTIME_MODULE is None:
        _RUNTIME_MODULE = load_runtime_module()
    return _RUNTIME_MODULE


def ensure_sklearn_stub() -> None:
    if "sklearn" not in sys.modules:
        sys.modules["sklearn"] = types.ModuleType("sklearn")
    if "sklearn.linear_model" not in sys.modules:
        linear_model = types.ModuleType("sklearn.linear_model")

        class SGDClassifier:
            pass

        linear_model.SGDClassifier = SGDClassifier
        sys.modules["sklearn.linear_model"] = linear_model


def get_smart_contour_module():
    global _SMART_CONTOUR_MODULE
    if _SMART_CONTOUR_MODULE is None:
        ensure_sklearn_stub()
        _SMART_CONTOUR_MODULE = importlib.import_module("scripts.benchmark_contorno_novo_db_24_03")
    return _SMART_CONTOUR_MODULE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compara alternativas de contorno da carcaca.")
    parser.add_argument("--inputs", nargs="*", type=Path, default=[DEFAULT_INPUT])
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--sample-size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260615)
    parser.add_argument("--include-smart", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def resolver_inputs(args: argparse.Namespace) -> list[Path]:
    if args.input_dir is None:
        return list(args.inputs)
    paths = sorted(
        p
        for p in args.input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    )
    if args.sample_size and args.sample_size < len(paths):
        rng = random.Random(args.seed)
        paths = sorted(rng.sample(paths, args.sample_size))
    return paths


def carregar(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rgb_img = Image.open(path).convert("RGB")
    rgb_uint8 = np.asarray(rgb_img, dtype=np.uint8)
    rgb = rgb_uint8.astype(np.float32)
    ycbcr = np.asarray(rgb_img.convert("YCbCr"), dtype=np.float32)
    return rgb, ycbcr[..., 0], ycbcr[..., 1], ycbcr[..., 2], rgb_uint8


def row_edges(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = mask.shape
    row_has = mask.any(axis=1)
    if not row_has.any():
        return np.zeros(h, dtype=np.float32), np.zeros(h, dtype=np.float32), row_has
    left = np.argmax(mask, axis=1).astype(np.float32)
    right = (w - 1 - np.argmax(mask[:, ::-1], axis=1)).astype(np.float32)
    y_coords = np.arange(h, dtype=np.float32)
    left = np.interp(y_coords, y_coords[row_has], left[row_has]).astype(np.float32)
    right = np.interp(y_coords, y_coords[row_has], right[row_has]).astype(np.float32)
    return left, right, row_has


def build_from_edges(h: int, w: int, left: np.ndarray, right: np.ndarray, row_has: np.ndarray) -> np.ndarray:
    x = np.arange(w, dtype=np.float32)[None, :]
    mask = (x >= left[:, None]) & (x <= right[:, None]) & row_has[:, None]
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_closing(mask, iterations=1)
    return base.componente_central(mask)


def contorno_regularizado(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    left, right, row_has = row_edges(mask)
    if not row_has.any():
        return mask
    left = ndi.percentile_filter(left, percentile=72.0, size=23, mode="nearest")
    right = ndi.percentile_filter(right, percentile=28.0, size=23, mode="nearest")
    left = ndi.gaussian_filter1d(left, sigma=2.8, mode="nearest")
    right = ndi.gaussian_filter1d(right, sigma=2.8, mode="nearest")
    right = np.maximum(right, left + 14.0)
    return build_from_edges(h, w, left, right, row_has)


def contorno_snap_gradiente(rgb: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    h, w = mask.shape
    warm = (rgb[..., 0] - rgb[..., 2]) + (0.45 * (rgb[..., 1] - rgb[..., 2]))
    score = ndi.gaussian_filter(y + (0.32 * np.maximum(warm, -20.0)), sigma=(1.0, 1.0), mode="nearest")
    grad_x = ndi.sobel(score, axis=1)
    left, right, row_has = row_edges(contorno_regularizado(mask))
    left_snap = left.copy()
    right_snap = right.copy()
    search = 18
    for row in np.flatnonzero(row_has):
        l0 = int(round(left[row]))
        r0 = int(round(right[row]))
        lx0 = max(0, l0 - search)
        lx1 = min(w - 1, l0 + search)
        rx0 = max(0, r0 - search)
        rx1 = min(w - 1, r0 + search)
        left_slice = grad_x[row, lx0:lx1 + 1]
        right_slice = -grad_x[row, rx0:rx1 + 1]
        if left_slice.size:
            left_snap[row] = float(lx0 + int(np.argmax(left_slice)))
        if right_slice.size:
            right_snap[row] = float(rx0 + int(np.argmax(right_slice)))
    left_snap = ndi.median_filter(left_snap, size=17, mode="nearest")
    right_snap = ndi.median_filter(right_snap, size=17, mode="nearest")
    left_snap = ndi.gaussian_filter1d(left_snap, sigma=2.2, mode="nearest")
    right_snap = ndi.gaussian_filter1d(right_snap, sigma=2.2, mode="nearest")
    right_snap = np.maximum(right_snap, left_snap + 14.0)
    candidate = build_from_edges(h, w, left_snap, right_snap, row_has)
    candidate &= ndi.binary_dilation(mask, iterations=18)
    candidate = ndi.binary_fill_holes(candidate)
    return base.componente_central(candidate)


def _local_std_1d(values: np.ndarray, size: int) -> np.ndarray:
    mean = ndi.uniform_filter1d(values.astype(np.float32), size=size, mode="nearest")
    mean2 = ndi.uniform_filter1d((values.astype(np.float32) ** 2), size=size, mode="nearest")
    return np.sqrt(np.maximum(mean2 - (mean * mean), 0.0))


def contorno_anti_placa_percentil(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask

    h, w = mask.shape
    left, right, row_has = row_edges(mask)
    rows = np.flatnonzero(row_has)
    if rows.size < 30:
        return mask

    y_top = int(rows[0])
    y_bottom = int(rows[-1])
    body_h = max(1, y_bottom - y_top + 1)
    rel_y = (np.arange(h, dtype=np.float32) - float(y_top)) / float(body_h)
    central_rows = row_has & (rel_y >= 0.08) & (rel_y <= 0.96)

    window = 65
    left_inward = ndi.percentile_filter(left, percentile=82.0, size=window, mode="nearest")
    right_inward = ndi.percentile_filter(right, percentile=18.0, size=window, mode="nearest")
    left_inward = ndi.gaussian_filter1d(left_inward, sigma=3.0, mode="nearest")
    right_inward = ndi.gaussian_filter1d(right_inward, sigma=3.0, mode="nearest")

    left_std = _local_std_1d(left, size=43)
    right_std = _local_std_1d(right, size=43)
    left_delta = left_inward - left
    right_delta = right - right_inward

    left_suspect = central_rows & (left_delta >= 18.0) & (left_std <= 9.0)
    right_suspect = central_rows & (right_delta >= 18.0) & (right_std <= 9.0)

    new_left = left.copy()
    new_right = right.copy()
    new_left[left_suspect] = left_inward[left_suspect]
    new_right[right_suspect] = right_inward[right_suspect]

    new_left = ndi.median_filter(new_left, size=17, mode="nearest")
    new_right = ndi.median_filter(new_right, size=17, mode="nearest")
    new_left = ndi.gaussian_filter1d(new_left, sigma=2.0, mode="nearest")
    new_right = ndi.gaussian_filter1d(new_right, sigma=2.0, mode="nearest")
    new_right = np.maximum(new_right, new_left + 18.0)

    x_coords = np.arange(w, dtype=np.float32)[None, :]
    candidate = mask & (x_coords >= new_left[:, None]) & (x_coords <= new_right[:, None])
    candidate = ndi.binary_closing(candidate, iterations=1)
    candidate = ndi.binary_fill_holes(candidate)
    candidate = base.componente_central(candidate)
    if not candidate.any():
        return mask

    old_area = float(mask.sum())
    new_area = float(candidate.sum())
    if new_area < old_area * 0.72 or new_area > old_area * 1.02:
        return mask

    old_rows = np.flatnonzero(mask.any(axis=1))
    new_rows = np.flatnonzero(candidate.any(axis=1))
    if old_rows.size and new_rows.size:
        old_h = int(old_rows[-1] - old_rows[0] + 1)
        new_h = int(new_rows[-1] - new_rows[0] + 1)
        if new_h < int(old_h * 0.96):
            return mask

    return candidate


def contorno_anti_placa_textura(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask

    h, w = mask.shape
    left, right, row_has = row_edges(mask)
    rows = np.flatnonzero(row_has)
    if rows.size < 30:
        return mask

    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    warm = (r - b) + (0.45 * (g - b))
    chroma = np.abs(cb - 128.0) + np.abs(cr - 128.0)
    y_mean = ndi.uniform_filter(y, size=9)
    y_std = np.sqrt(np.maximum(ndi.uniform_filter(y * y, size=9) - (y_mean * y_mean), 0.0))
    grad = np.hypot(ndi.sobel(y, axis=0), ndi.sobel(y, axis=1))

    plate_like = mask & (chroma <= 34.0) & (y_std <= 11.0) & (grad <= 42.0) & (warm <= 18.0)

    seed = np.zeros_like(mask, dtype=bool)
    margin = 10
    for yy in rows:
        l = int(round(left[yy]))
        rgt = int(round(right[yy]))
        seed[yy, max(0, l - 2) : min(w, l + margin)] = True
        seed[yy, max(0, rgt - margin + 1) : min(w, rgt + 3)] = True

    bottom_start = max(0, int(rows[-1]) - 18)
    top_start = int(rows[0])
    seed[bottom_start : int(rows[-1]) + 1, :] |= mask[bottom_start : int(rows[-1]) + 1, :]
    seed[top_start : min(h, top_start + 8), :] |= mask[top_start : min(h, top_start + 8), :]

    seed &= plate_like
    artifact = ndi.binary_propagation(seed, mask=ndi.binary_dilation(plate_like, iterations=1) & mask)
    if not artifact.any():
        return mask

    cleaned = mask & ~artifact
    cleaned = ndi.binary_opening(cleaned, iterations=1)
    cleaned = ndi.binary_closing(cleaned, iterations=1)
    cleaned = ndi.binary_fill_holes(cleaned)
    cleaned = base.componente_central(cleaned)
    if not cleaned.any():
        return mask

    old_area = float(mask.sum())
    new_area = float(cleaned.sum())
    if new_area < old_area * 0.74 or new_area > old_area * 1.01:
        return mask

    old_rows = np.flatnonzero(mask.any(axis=1))
    new_rows = np.flatnonzero(cleaned.any(axis=1))
    if old_rows.size and new_rows.size:
        old_h = int(old_rows[-1] - old_rows[0] + 1)
        new_h = int(new_rows[-1] - new_rows[0] + 1)
        if new_h < int(old_h * 0.94):
            return mask

    return cleaned


def _row_side_background(rgb: np.ndarray, y: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h, w = mask.shape
    warm = (rgb[..., 0] - rgb[..., 2]) + (0.45 * (rgb[..., 1] - rgb[..., 2]))
    left, right, row_has = row_edges(mask)
    left_y = np.full(h, np.nan, dtype=np.float32)
    right_y = np.full(h, np.nan, dtype=np.float32)
    left_warm = np.full(h, np.nan, dtype=np.float32)
    right_warm = np.full(h, np.nan, dtype=np.float32)
    for yy in np.flatnonzero(row_has):
        l = int(round(left[yy]))
        r = int(round(right[yy]))
        lx0 = max(0, l - 46)
        lx1 = max(0, l - 5)
        rx0 = min(w, r + 6)
        rx1 = min(w, r + 48)
        if lx1 > lx0:
            left_y[yy] = float(np.median(y[yy, lx0:lx1]))
            left_warm[yy] = float(np.median(warm[yy, lx0:lx1]))
        if rx1 > rx0:
            right_y[yy] = float(np.median(y[yy, rx0:rx1]))
            right_warm[yy] = float(np.median(warm[yy, rx0:rx1]))
    rows = np.flatnonzero(np.isfinite(left_y) | np.isfinite(right_y))
    if rows.size:
        all_rows = np.arange(h, dtype=np.float32)
        for arr in (left_y, right_y, left_warm, right_warm):
            valid = np.isfinite(arr)
            if valid.any():
                arr[:] = np.interp(all_rows, all_rows[valid], arr[valid]).astype(np.float32)
    return left_y, left_warm, right_y, right_warm


def contorno_anti_retangulo_fundo(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask

    h, w = mask.shape
    left, right, row_has = row_edges(mask)
    rows = np.flatnonzero(row_has)
    if rows.size < 30:
        return mask

    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    warm = (r - b) + (0.45 * (g - b))
    chroma = np.abs(cb - 128.0) + np.abs(cr - 128.0)
    y_mean = ndi.uniform_filter(y, size=9)
    y_std = np.sqrt(np.maximum(ndi.uniform_filter(y * y, size=9) - (y_mean * y_mean), 0.0))
    grad = np.hypot(ndi.sobel(y, axis=0), ndi.sobel(y, axis=1))

    left_bg_y, left_bg_warm, right_bg_y, right_bg_warm = _row_side_background(rgb, y, mask)
    left_bg_like = np.isfinite(left_bg_y[:, None]) & (np.abs(y - left_bg_y[:, None]) <= 24.0)
    left_bg_like &= np.abs(warm - left_bg_warm[:, None]) <= 20.0
    right_bg_like = np.isfinite(right_bg_y[:, None]) & (np.abs(y - right_bg_y[:, None]) <= 24.0)
    right_bg_like &= np.abs(warm - right_bg_warm[:, None]) <= 20.0

    low_texture_bg = (y_std <= 18.0) & (grad <= 58.0) & (chroma <= 44.0) & (warm <= 20.0)
    background_like = mask & ((left_bg_like | right_bg_like) | low_texture_bg)

    tissue_guard = (
        (warm >= np.nanpercentile(warm[mask], 55))
        | (chroma >= np.nanpercentile(chroma[mask], 70))
        | (y_std >= 24.0)
        | (grad >= 85.0)
    )
    background_like &= ~tissue_guard

    y_coords = np.arange(h, dtype=np.int32)[:, None]
    body_h = max(1, int(rows[-1] - rows[0] + 1))
    lower_body = y_coords >= (int(rows[0]) + int(round(body_h * 0.38)))

    # Remove apenas faixas conectadas a bordas laterais/rodape. Assim, manchas
    # internas escuras ou claras nao puxam uma remocao grande no miolo.
    connected_left = np.logical_and.accumulate(background_like | ~mask, axis=1) & mask
    connected_right = np.logical_and.accumulate((background_like | ~mask)[:, ::-1], axis=1)[:, ::-1] & mask
    artifact = (connected_left | connected_right) & lower_body
    artifact = ndi.binary_opening(artifact, iterations=1)
    if not artifact.any():
        return mask

    cleaned = mask & ~artifact
    cleaned = ndi.binary_opening(cleaned, iterations=1)
    cleaned = ndi.binary_closing(cleaned, iterations=1)
    cleaned = ndi.binary_fill_holes(cleaned)
    cleaned = base.componente_central(cleaned)
    if not cleaned.any():
        return mask

    old_area = float(mask.sum())
    new_area = float(cleaned.sum())
    if new_area < old_area * 0.62 or new_area > old_area * 1.01:
        return mask
    new_rows = np.flatnonzero(cleaned.any(axis=1))
    if new_rows.size:
        old_h = int(rows[-1] - rows[0] + 1)
        new_h = int(new_rows[-1] - new_rows[0] + 1)
        if new_h < int(old_h * 0.92):
            return mask
    return cleaned


def contorno_cerca_experimental(mask: np.ndarray, experimental: np.ndarray, margem_px: int = 14) -> np.ndarray:
    if not mask.any() or not experimental.any():
        return mask

    fence = ndi.binary_dilation(experimental, iterations=margem_px)
    candidate = mask & fence
    candidate = ndi.binary_closing(candidate, iterations=1)
    candidate = ndi.binary_fill_holes(candidate)
    candidate = base.componente_central(candidate)
    if not candidate.any():
        return mask

    old_area = float(mask.sum())
    new_area = float(candidate.sum())
    if new_area < old_area * 0.86 or new_area > old_area * 1.01:
        return mask

    old_rows = np.flatnonzero(mask.any(axis=1))
    new_rows = np.flatnonzero(candidate.any(axis=1))
    if old_rows.size and new_rows.size:
        old_h = int(old_rows[-1] - old_rows[0] + 1)
        new_h = int(new_rows[-1] - new_rows[0] + 1)
        if new_h < int(old_h * 0.88):
            return mask

    return candidate


def edge_jitter(mask: np.ndarray) -> float:
    left, right, row_has = row_edges(mask)
    rows = np.flatnonzero(row_has)
    if rows.size < 4:
        return 0.0
    return float(np.nanmean(np.abs(np.diff(left[rows]))) + np.nanmean(np.abs(np.diff(right[rows]))))


def metricas(mask: np.ndarray) -> dict[str, float]:
    h, w = mask.shape
    if not mask.any():
        return {
            "area_px": 0.0,
            "area_ratio": 0.0,
            "height_cov": 0.0,
            "width_cov": 0.0,
            "edge_jitter": 0.0,
        }
    ys, xs = np.where(mask)
    return {
        "area_px": float(mask.sum()),
        "area_ratio": float(mask.sum()) / float(h * w),
        "height_cov": float(ys.max() - ys.min() + 1) / float(h),
        "width_cov": float(xs.max() - xs.min() + 1) / float(w),
        "edge_jitter": edge_jitter(mask),
    }


def draw_contour(img: Image.Image, mask: np.ndarray, color: tuple[int, int, int], label: str) -> Image.Image:
    out = img.convert("RGBA")
    arr = np.asarray(out).copy()
    border = ndi.binary_dilation(mask, iterations=2) ^ ndi.binary_erosion(mask, iterations=1)
    arr[border] = np.array([color[0], color[1], color[2], 255], dtype=np.uint8)
    out = Image.fromarray(arr, mode="RGBA")
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    draw.rectangle((8, 8, 8 + len(label) * 7 + 8, 28), fill=(15, 15, 15, 210))
    draw.text((12, 13), label, fill=color, font=font)
    return out.convert("RGB")


def montar_painel(path: Path, rgb_uint8: np.ndarray, masks: dict[str, np.ndarray], out_dir: Path) -> tuple[Path, list[dict[str, object]]]:
    base_img = Image.fromarray(rgb_uint8, mode="RGB")
    items = [("original", None)] + list(masks.items())
    thumb_w, thumb_h = 260, 560
    cols = 3
    rows_n = (len(items) + cols - 1) // cols
    panel = Image.new("RGB", (cols * thumb_w, rows_n * thumb_h), (20, 20, 20))
    colors = {
        "runtime_atual": (60, 235, 95),
        "anti_placa_percentil": (255, 230, 70),
        "anti_placa_textura": (255, 170, 50),
        "anti_retangulo_fundo": (80, 255, 210),
        "cerca_grabcut_8": (80, 255, 210),
        "cerca_grabcut_14": (80, 255, 210),
        "cerca_grabcut_22": (120, 235, 255),
        "experimental_grabcut": (120, 230, 120),
        "regularizado_linhas": (245, 210, 50),
        "snap_gradiente": (60, 180, 255),
        "smart_hybrid_bg_edge": (255, 150, 80),
        "smart_dual_edge_track": (80, 220, 255),
        "smart_coarse_to_fine_dp": (255, 110, 200),
        "silhueta_snap_antigo": (220, 80, 220),
        "watershed_snap_antigo": (245, 120, 40),
    }
    rows_csv: list[dict[str, object]] = []
    for idx, (label, mask) in enumerate(items):
        if mask is None:
            img = base_img.copy()
        else:
            img = draw_contour(base_img, mask, colors.get(label, (255, 255, 255)), label)
            row = {"arquivo": str(path), "metodo": label}
            row.update(metricas(mask))
            rows_csv.append(row)
        img.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        x = (idx % cols) * thumb_w + (thumb_w - img.width) // 2
        y = (idx // cols) * thumb_h
        panel.paste(img, (x, y))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{path.stem}_comparativo_contorno.jpg"
    panel.save(out_path, quality=92)
    return out_path, rows_csv


def processar(path: Path, out_dir: Path, include_smart: bool) -> list[dict[str, object]]:
    rgb, y, cb, cr, rgb_uint8 = carregar(path)
    runtime = get_runtime_module()
    atual = runtime.segmentar_carcaca(rgb, y, cb, cr)
    experimental = base.segmentar_carcaca(rgb, y, cb, cr)
    masks = {
        "runtime_atual": atual,
        "anti_placa_percentil": contorno_anti_placa_percentil(atual),
        "anti_placa_textura": contorno_anti_placa_textura(rgb, y, cb, cr, atual),
        "anti_retangulo_fundo": contorno_anti_retangulo_fundo(rgb, y, cb, cr, atual),
        "cerca_grabcut_8": contorno_cerca_experimental(atual, experimental, margem_px=8),
        "cerca_grabcut_14": contorno_cerca_experimental(atual, experimental, margem_px=14),
        "cerca_grabcut_22": contorno_cerca_experimental(atual, experimental, margem_px=22),
        "experimental_grabcut": experimental,
        "regularizado_linhas": contorno_regularizado(atual),
        "snap_gradiente": contorno_snap_gradiente(rgb, y, atual),
        "silhueta_snap_antigo": alt.method_silhueta_snap(rgb, y, cb, cr),
        "watershed_snap_antigo": alt.method_watershed_snap(rgb, y, cb, cr),
    }
    if include_smart:
        smart = get_smart_contour_module()
        masks.update(
            {
                "smart_hybrid_bg_edge": smart.segment_hybrid_bg_edge(rgb, y),
                "smart_dual_edge_track": smart.segment_dual_edge_track(rgb, y),
                "smart_coarse_to_fine_dp": smart.segment_coarse_to_fine_dp(rgb, y),
            }
        )
    out_path, rows = montar_painel(path, rgb_uint8, masks, out_dir)
    print(f"painel={out_path}")
    return rows


def main() -> None:
    args = parse_args()
    all_rows: list[dict[str, object]] = []
    for path in resolver_inputs(args):
        all_rows.extend(processar(path, args.output_dir, args.include_smart))
    csv_path = args.output_dir / "metricas_contorno.csv"
    if all_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
    print(f"csv={csv_path}")


if __name__ == "__main__":
    main()
