from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import os
from pathlib import Path
import random
import sys
import time
import types

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.testar_percentual_gordura as base


DEFAULT_INPUT_DIR = Path("banco de dados/Abate 18-02-26 - Versão 7C5JT2S4")
DEFAULT_OUTPUT_DIR = Path("resultados/zonas_dinamicas_carcaca_2026-06-15")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
TRIAGEM_MODEL_PATH = Path("models/prima_triagem_carcaca_4classes_sgd_runtime.npz")
RUNTIME_PATH = Path("scripts/runtime_cvu300/script_prima_foods_7C5JT5S5.py")
_RUNTIME_MODULE = None
TRIAGEM_FEATURE_RESIZE_DEFAULT = (28, 64)
TRIAGEM_FEATURE_HIST_BINS_DEFAULT = 12
SURFACE_DEPTH_MAX = 0.18
FAT_OVERLAY_COLOR = np.array([0, 210, 255, 255], dtype=np.uint8)
SURFACE_OVERLAY_ALPHA = 0.08
ZONE_OVERLAY_ALPHA = 0.14
FAT_OVERLAY_ALPHA = 0.24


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


def get_runtime_module():
    global _RUNTIME_MODULE
    if _RUNTIME_MODULE is None:
        ensure_runtime_stubs()
        path = RUNTIME_PATH.resolve()
        source = path.read_text(encoding="utf-8")
        marker = "\ngarantir_variaveis_base()\n"
        if marker in source:
            source = source.split(marker, 1)[0]
        module = types.ModuleType("prima_runtime_zonas_dinamicas")
        module.__file__ = str(path)
        sys.modules[module.__name__] = module
        exec(compile(source, str(path), "exec"), module.__dict__)
        _RUNTIME_MODULE = module
    return _RUNTIME_MODULE


@dataclass(frozen=True)
class ZonaDinamica:
    name: str
    label: str
    top: int
    bottom: int
    color: tuple[int, int, int]
    side: str = "full"


AREA4_ZONE_SPECS = [
    ("zona_1_superior", "Z1 superior", 0.00, 0.20, (230, 60, 60)),
    ("zona_2_medio_superior", "Z2 medio sup.", 0.20, 0.45, (60, 105, 235)),
    ("zona_3_medio_inferior", "Z3 medio inf.", 0.45, 0.73, (60, 190, 95)),
    ("zona_4_inferior", "Z4 inferior", 0.73, 1.00, (230, 185, 55)),
]

ANATOMICAL7_ZONE_SPECS = [
    ("z1_paleta_acem_pescoco", "Z1 paleta", 0.66, 1.00, "coluna", (86, 135, 230)),
    ("z2_peito", "Z2 peito", 0.66, 1.00, "barriga", (245, 177, 72)),
    ("z3_contrafile", "Z3 contrafile", 0.43, 0.66, "coluna", (214, 64, 82)),
    ("z4_picanha", "Z4 picanha", 0.22, 0.43, "coluna", (145, 76, 210)),
    ("z5_coxao", "Z5 coxao", 0.00, 0.22, "full", (238, 214, 70)),
    ("z6_costelas_vazio", "Z6 costelas/vazio", 0.43, 0.66, "barriga", (79, 184, 168)),
    ("z7_maminha_virilha", "Z7 maminha", 0.22, 0.43, "barriga", (229, 83, 183)),
]


CLASS_BY_TOKEN = {
    "Ausente": "01-Ausente",
    "Escassa-Mais": "03-Escassa Mais",
    "Escassa Mais": "03-Escassa Mais",
    "Escassa": "02-Escassa",
    "Mediana": "04-Mediana",
    "Uniforme": "05-Uniforme",
    "Excessiva": "06-Excessiva",
    "Nao-Identificada": "07-Nao Identificada",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estudo offline de zonas dinamicas baseadas na mascara da carcaca."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--inputs", nargs="*", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-images", type=int, default=12)
    parser.add_argument("--sample-seed", type=int, default=20260615)
    parser.add_argument("--glob", default="**/*")
    parser.add_argument("--surface-depth", type=float, default=SURFACE_DEPTH_MAX)
    parser.add_argument("--gordura-metodo", choices=("relative_warm", "runtime"), default="relative_warm")
    parser.add_argument("--gordura-refino", choices=("nenhum", "sem_carne_escura"), default="nenhum")
    parser.add_argument("--per-class", type=int, default=0)
    parser.add_argument("--layout", choices=("area4", "anatomico7"), default="area4")
    parser.add_argument("--coluna-side", choices=("esquerda", "direita"), default="esquerda")
    parser.add_argument("--auto-coluna-side", action="store_true")
    parser.add_argument("--ce-coluna-side", choices=("esquerda", "direita"), default="direita")
    parser.add_argument("--cd-coluna-side", choices=("esquerda", "direita"), default="esquerda")
    parser.add_argument("--skip-triagem", action="store_true")
    parser.add_argument("--render-style", choices=("filled", "guide"), default="filled")
    parser.add_argument(
        "--contorno-refino",
        choices=("nenhum", "anti_placa_percentil", "regularizado_linhas"),
        default="nenhum",
    )
    return parser.parse_args()


def load_triagem_model(path: Path = TRIAGEM_MODEL_PATH) -> dict[str, object] | None:
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=False)
    resize_arr = data["resize_wh"] if "resize_wh" in data.files else np.asarray(TRIAGEM_FEATURE_RESIZE_DEFAULT, dtype=np.int32)
    hist_arr = data["hist_bins"] if "hist_bins" in data.files else np.asarray([TRIAGEM_FEATURE_HIST_BINS_DEFAULT], dtype=np.int32)
    return {
        "classes": data["classes"].astype(str),
        "mean": data["mean"].astype(np.float32),
        "scale": np.where(data["scale"].astype(np.float32) == 0.0, 1.0, data["scale"].astype(np.float32)),
        "coef": data["coef"].astype(np.float32),
        "intercept": data["intercept"].astype(np.float32),
        "resize_wh": tuple(int(v) for v in np.asarray(resize_arr).tolist()),
        "hist_bins": int(np.asarray(hist_arr).ravel()[0]),
    }


def extract_triagem_feature(rgb_uint8: np.ndarray, model_bundle: dict[str, object]) -> np.ndarray:
    resize_wh = tuple(model_bundle.get("resize_wh", TRIAGEM_FEATURE_RESIZE_DEFAULT))
    hist_bins = int(model_bundle.get("hist_bins", TRIAGEM_FEATURE_HIST_BINS_DEFAULT))
    rgb_img = Image.fromarray(rgb_uint8.astype(np.uint8), mode="RGB").resize(resize_wh)
    rgb_arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
    gray = np.asarray(rgb_img.convert("L"), dtype=np.float32) / 255.0
    grad_x = np.abs(np.gradient(gray, axis=1)).astype(np.float32)
    grad_y = np.abs(np.gradient(gray, axis=0)).astype(np.float32)
    row_mean = gray.mean(axis=1).astype(np.float32)
    col_mean = gray.mean(axis=0).astype(np.float32)
    top_band = gray[: max(1, resize_wh[1] // 4), :].mean(axis=0).astype(np.float32)
    bottom_band = gray[-max(1, resize_wh[1] // 4):, :].mean(axis=0).astype(np.float32)
    left_band = gray[:, : max(1, resize_wh[0] // 4)].mean(axis=1).astype(np.float32)
    right_band = gray[:, -max(1, resize_wh[0] // 4):].mean(axis=1).astype(np.float32)
    hist_parts: list[np.ndarray] = []
    for ch in range(3):
        hist, _ = np.histogram(rgb_arr[..., ch], bins=hist_bins, range=(0.0, 1.0), density=False)
        hist = hist.astype(np.float32)
        hist /= max(1.0, float(hist.sum()))
        hist_parts.append(hist)
    return np.concatenate(
        [
            gray.reshape(-1),
            grad_x.reshape(-1),
            grad_y.reshape(-1),
            row_mean,
            col_mean,
            top_band,
            bottom_band,
            left_band,
            right_band,
            *hist_parts,
        ]
    ).astype(np.float32)


def predict_triagem_model(model_bundle: dict[str, object], rgb_uint8: np.ndarray) -> tuple[str, np.ndarray]:
    x = extract_triagem_feature(rgb_uint8, model_bundle)
    x_norm = (x - model_bundle["mean"]) / model_bundle["scale"]
    scores = ((model_bundle["coef"] @ x_norm) + model_bundle["intercept"]).astype(np.float32)
    classes = model_bundle["classes"].astype(str)
    return str(classes[int(np.argmax(scores))]).upper(), scores


def listar_imagens(args: argparse.Namespace) -> list[Path]:
    if args.inputs:
        return [p for p in args.inputs if p.suffix.lower() in IMAGE_SUFFIXES]
    paths = sorted(
        p for p in args.input_dir.glob(args.glob)
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if args.per_class > 0:
        rng = random.Random(args.sample_seed)
        groups: dict[str, list[Path]] = {}
        for path in paths:
            groups.setdefault(classe_esperada(path) or "sem_classe", []).append(path)
        sampled: list[Path] = []
        for classe in sorted(groups):
            values = groups[classe]
            sample_size = min(args.per_class, len(values))
            sampled.extend(rng.sample(values, sample_size))
        return sampled
    if args.max_images and len(paths) > args.max_images:
        rng = random.Random(args.sample_seed)
        paths = rng.sample(paths, args.max_images)
    return paths


def classe_esperada(path: Path) -> str:
    parent = path.parent.name.strip()
    if parent[:2].isdigit():
        return parent.replace(" ", "")
    name = path.stem
    for token, label in CLASS_BY_TOKEN.items():
        if token in name:
            return label
    return ""


def calcular_base_geometrica(carcaca: np.ndarray) -> tuple[int, int, int, np.ndarray, dict[str, float]]:
    row_has = carcaca.any(axis=1)
    ys = np.flatnonzero(row_has)
    if ys.size == 0:
        return 0, 0, 1, row_has, {}

    top_body = int(ys[0])
    bottom_body = int(ys[-1] + 1)
    body_h = max(1, bottom_body - top_body)
    width = np.zeros(carcaca.shape[0], dtype=np.float32)
    left = np.zeros(carcaca.shape[0], dtype=np.float32)
    right = np.zeros(carcaca.shape[0], dtype=np.float32)
    left[row_has] = np.argmax(carcaca, axis=1)[row_has]
    right[row_has] = (carcaca.shape[1] - 1 - np.argmax(carcaca[:, ::-1], axis=1))[row_has]
    width[row_has] = right[row_has] - left[row_has] + 1.0
    width_smooth = ndi.gaussian_filter1d(width, sigma=9.0, mode="nearest")
    valid_width = width_smooth[row_has]
    max_width_y = int(np.flatnonzero(row_has)[int(np.argmax(valid_width))])
    meta = {
        "body_top": float(top_body),
        "body_bottom": float(bottom_body),
        "body_h": float(body_h),
        "body_area_px": float(carcaca.sum()),
        "max_width_y": float(max_width_y),
        "max_width_px": float(width_smooth[max_width_y]),
        "median_width_px": float(np.median(valid_width)) if valid_width.size else 0.0,
    }
    return top_body, bottom_body, body_h, row_has, meta


def calcular_zonas_area4(carcaca: np.ndarray) -> tuple[list[ZonaDinamica], dict[str, float]]:
    top_body, bottom_body, body_h, _, meta = calcular_base_geometrica(carcaca)
    if not meta:
        return [], {}

    row_area = carcaca.sum(axis=1).astype(np.float32)
    cumulative_area = np.cumsum(row_area)
    total_area = float(cumulative_area[-1]) if cumulative_area.size else 0.0

    def cut_for_area(frac: float) -> int:
        if total_area <= 0.0:
            return top_body + int(round(body_h * frac))
        target = total_area * float(frac)
        return int(np.searchsorted(cumulative_area, target, side="left"))

    zonas: list[ZonaDinamica] = []
    for name, label, start_frac, end_frac, color in AREA4_ZONE_SPECS:
        z_top = cut_for_area(start_frac)
        z_bottom = cut_for_area(end_frac)
        z_top = max(top_body, min(z_top, bottom_body - 1))
        z_bottom = max(z_top + 1, min(z_bottom, bottom_body))
        zonas.append(ZonaDinamica(name=name, label=label, top=z_top, bottom=z_bottom, color=color))

    meta["layout_area4_area_accumulated"] = 1.0
    return zonas, meta


def calcular_zonas_anatomico7(carcaca: np.ndarray) -> tuple[list[ZonaDinamica], dict[str, float]]:
    top_body, bottom_body, body_h, _, meta = calcular_base_geometrica(carcaca)
    if not meta:
        return [], {}

    zonas: list[ZonaDinamica] = []
    for name, label, start_frac, end_frac, side, color in ANATOMICAL7_ZONE_SPECS:
        z_top = top_body + int(round(body_h * start_frac))
        z_bottom = top_body + int(round(body_h * end_frac))
        z_top = max(top_body, min(z_top, bottom_body - 1))
        z_bottom = max(z_top + 1, min(z_bottom, bottom_body))
        zonas.append(ZonaDinamica(name=name, label=label, top=z_top, bottom=z_bottom, color=color, side=side))

    meta.update(
        {
            "layout_anatomico7": 1.0,
            "z5_bottom_frac": 0.22,
            "z4_z7_bottom_frac": 0.43,
            "risco_branco_frac": 0.66,
        }
    )
    return zonas, meta


def calcular_zonas(carcaca: np.ndarray, layout: str) -> tuple[list[ZonaDinamica], dict[str, float]]:
    if layout == "anatomico7":
        return calcular_zonas_anatomico7(carcaca)
    return calcular_zonas_area4(carcaca)


def pct(mask_ref: np.ndarray, mask_gordura: np.ndarray) -> tuple[int, int, float, int]:
    ref_px = int(mask_ref.sum())
    fat_px = int((mask_gordura & mask_ref).sum())
    value = (fat_px / ref_px * 100.0) if ref_px else 0.0
    return ref_px, fat_px, value, base.clamp_modbus_int(value)


def selecionar_lado_anatomico(
    esquerda: np.ndarray,
    direita: np.ndarray,
    coluna_side: str,
) -> tuple[np.ndarray, np.ndarray]:
    if coluna_side == "direita":
        return direita, esquerda
    return esquerda, direita


def zone_mask(
    shape: tuple[int, int],
    zona: ZonaDinamica,
    carcaca: np.ndarray,
    coluna_mask: np.ndarray | None = None,
    barriga_mask: np.ndarray | None = None,
) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[zona.top:zona.bottom, :] = True
    if zona.side == "coluna" and coluna_mask is not None:
        return mask & coluna_mask
    if zona.side == "barriga" and barriga_mask is not None:
        return mask & barriga_mask
    return mask & carcaca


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


def local_std_1d(values: np.ndarray, size: int) -> np.ndarray:
    values = values.astype(np.float32)
    mean = ndi.uniform_filter1d(values, size=size, mode="nearest")
    mean2 = ndi.uniform_filter1d(values * values, size=size, mode="nearest")
    return np.sqrt(np.maximum(mean2 - (mean * mean), 0.0))


def refinar_contorno_anti_placa_percentil(mask: np.ndarray) -> np.ndarray:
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

    left_inward = ndi.percentile_filter(left, percentile=82.0, size=65, mode="nearest")
    right_inward = ndi.percentile_filter(right, percentile=18.0, size=65, mode="nearest")
    left_inward = ndi.gaussian_filter1d(left_inward, sigma=3.0, mode="nearest")
    right_inward = ndi.gaussian_filter1d(right_inward, sigma=3.0, mode="nearest")

    left_suspect = central_rows & ((left_inward - left) >= 18.0) & (local_std_1d(left, 43) <= 9.0)
    right_suspect = central_rows & ((right - right_inward) >= 18.0) & (local_std_1d(right, 43) <= 9.0)

    new_left = left.copy()
    new_right = right.copy()
    new_left[left_suspect] = left_inward[left_suspect]
    new_right[right_suspect] = right_inward[right_suspect]
    new_left = ndi.gaussian_filter1d(ndi.median_filter(new_left, size=17, mode="nearest"), sigma=2.0, mode="nearest")
    new_right = ndi.gaussian_filter1d(ndi.median_filter(new_right, size=17, mode="nearest"), sigma=2.0, mode="nearest")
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

    new_rows = np.flatnonzero(candidate.any(axis=1))
    if new_rows.size:
        old_h = int(rows[-1] - rows[0] + 1)
        new_h = int(new_rows[-1] - new_rows[0] + 1)
        if new_h < int(old_h * 0.96):
            return mask

    return candidate


def build_mask_from_edges(h: int, w: int, left: np.ndarray, right: np.ndarray, row_has: np.ndarray) -> np.ndarray:
    x = np.arange(w, dtype=np.float32)[None, :]
    mask = (x >= left[:, None]) & (x <= right[:, None]) & row_has[:, None]
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_closing(mask, iterations=1)
    return base.componente_central(mask)


def refinar_contorno_regularizado_linhas(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask

    h, w = mask.shape
    left, right, row_has = row_edges(mask)
    rows = np.flatnonzero(row_has)
    if rows.size < 30:
        return mask

    left_smooth = ndi.percentile_filter(left, percentile=72.0, size=23, mode="nearest")
    right_smooth = ndi.percentile_filter(right, percentile=28.0, size=23, mode="nearest")
    left_smooth = ndi.gaussian_filter1d(left_smooth, sigma=2.8, mode="nearest")
    right_smooth = ndi.gaussian_filter1d(right_smooth, sigma=2.8, mode="nearest")
    right_smooth = np.maximum(right_smooth, left_smooth + 14.0)

    candidate = build_mask_from_edges(h, w, left_smooth, right_smooth, row_has)
    if not candidate.any():
        return mask

    old_area = float(mask.sum())
    new_area = float(candidate.sum())
    if new_area < old_area * 0.94 or new_area > old_area * 1.035:
        return mask

    new_rows = np.flatnonzero(candidate.any(axis=1))
    if new_rows.size:
        old_h = int(rows[-1] - rows[0] + 1)
        new_h = int(new_rows[-1] - new_rows[0] + 1)
        if new_h < int(old_h * 0.98):
            return mask

    return candidate


def q_mask(channel: np.ndarray, mask: np.ndarray, quantile: float) -> float:
    return base.quantile_clip(channel, mask, quantile)


def refinar_gordura_sem_carne_escura(
    rgb: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
    carcaca: np.ndarray,
    gordura: np.ndarray,
) -> np.ndarray:
    if not gordura.any():
        return gordura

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

    bright_anchor = gordura & (
        (
            (bright_score >= q_mask(bright_score, carcaca, 0.58))
            & (warm_score >= q_mask(warm_score, carcaca, 0.34))
            & (chroma_l1 <= q_mask(chroma_l1, carcaca, 0.90))
        )
        | (
            (warm_score >= q_mask(warm_score, carcaca, 0.66))
            & (bright_score >= q_mask(bright_score, carcaca, 0.32))
        )
    )
    cold_shadow = gordura & (
        (bright_score <= q_mask(bright_score, carcaca, 0.46))
        & (warm_score <= q_mask(warm_score, carcaca, 0.54))
        & (lab_b <= q_mask(lab_b, carcaca, 0.46))
    )
    blue_gray_shadow = gordura & (
        (lab_b <= q_mask(lab_b, carcaca, 0.40))
        & (gb <= q_mask(gb, carcaca, 0.42))
        & (bright_score <= q_mask(bright_score, carcaca, 0.60))
    )
    red_dark_meat = gordura & (
        (red_delta >= q_mask(red_delta, carcaca, 0.68))
        & (sat_norm >= q_mask(sat_norm, carcaca, 0.48))
        & (bright_score <= q_mask(bright_score, carcaca, 0.62))
        & (warm_score <= q_mask(warm_score, carcaca, 0.64))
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

    depth = base.calcular_profundidade_borda_carcaca(carcaca)
    lateral_keep = cleaned & (
        (depth >= 0.0)
        & (depth <= 0.28)
        & (warm_score >= q_mask(warm_score, carcaca, 0.10))
        & (bright_score >= q_mask(bright_score, carcaca, 0.18))
        & (chroma_l1 <= q_mask(chroma_l1, carcaca, 0.96))
        & (sat_norm <= q_mask(sat_norm, carcaca, 0.95))
    )
    lateral_keep = base.filtrar_componentes(lateral_keep, min_area=18)

    refino_variant = os.environ.get("PRIMA_ZONAS_GORDURA_REFINO_VARIANT", "anchor")
    dark_suspicious = cleaned & (cold_shadow | blue_gray_shadow | red_dark_meat)
    if dark_suspicious.any() and refino_variant != "sem_bloco":
        protected_dark = base.componentes_que_tocam_referencia(
            dark_suspicious,
            bright_anchor | lateral_keep,
            dilation=3,
        )
        cleaned &= ~(dark_suspicious & ~protected_dark)
    if dark_suspicious.any() and refino_variant in {"anchor", "atual"}:
        anchor_iterations = int(os.environ.get("PRIMA_ZONAS_GORDURA_ANCHOR_RING", "9"))
        anchor_ring = ndi.binary_dilation(bright_anchor, iterations=anchor_iterations)
        cleaned &= ~(dark_suspicious & ~anchor_ring)
    if dark_suspicious.any() and refino_variant == "atual":
        labels_dark, total_dark = ndi.label(cleaned)
        dark_map = cold_shadow | blue_gray_shadow | red_dark_meat
        for label_idx in range(1, total_dark + 1):
            component = labels_dark == label_idx
            area = int(component.sum())
            if area < 220:
                continue
            bright_frac = float((bright_anchor & component).sum()) / max(float(area), 1.0)
            dark_frac = float((dark_map & component).sum()) / max(float(area), 1.0)
            if dark_frac >= 0.24 and bright_frac <= 0.08:
                cleaned &= ~component
            elif dark_frac >= 0.14 and bright_frac <= 0.04:
                cleaned &= ~(dark_map & component)
        cleaned = ndi.binary_opening(cleaned, iterations=1)
        cleaned = ndi.binary_closing(cleaned, iterations=1)
        cleaned = base.filtrar_componentes(cleaned, min_area=base.FAT_RELATIVE_MIN_COMPONENT_AREA)

    if os.environ.get("PRIMA_ZONAS_EDGE_YELLOW_RESCUE", "1") == "1":
        rows = np.flatnonzero(carcaca.any(axis=1))
        if rows.size:
            body_top = int(rows[0])
            body_bottom = int(rows[-1])
            y_frac = (np.arange(carcaca.shape[0], dtype=np.float32)[:, None] - body_top) / max(
                float(body_bottom - body_top),
                1.0,
            )
            edge_yellow = carcaca & ~cleaned
            edge_yellow &= depth >= 0.0
            edge_yellow &= depth <= 0.16
            edge_yellow &= y_frac >= 0.18
            edge_yellow &= y_frac <= 0.70
            edge_yellow &= warm_score >= q_mask(warm_score, carcaca, 0.42)
            edge_yellow &= bright_score >= q_mask(bright_score, carcaca, 0.20)
            edge_yellow &= lab_b >= q_mask(lab_b, carcaca, 0.34)
            edge_yellow &= red_delta <= q_mask(red_delta, carcaca, 0.98)
            edge_yellow &= sat_norm <= q_mask(sat_norm, carcaca, 0.99)
            edge_yellow &= chroma_l1 <= q_mask(chroma_l1, carcaca, 0.99)
            edge_yellow &= ndi.binary_dilation(cleaned, iterations=12)
            edge_yellow = ndi.binary_closing(edge_yellow, iterations=1) & carcaca & ~cleaned
            edge_yellow = base.filtrar_componentes(edge_yellow, min_area=10)

            labels_edge, total_edge = ndi.label(edge_yellow)
            edge_keep = np.zeros_like(cleaned)
            warm_min = q_mask(warm_score, carcaca, 0.44)
            bright_min = q_mask(bright_score, carcaca, 0.20)
            for label_idx in range(1, total_edge + 1):
                component = labels_edge == label_idx
                area = int(component.sum())
                if area < 10:
                    continue
                if (
                    float(np.median(warm_score[component])) >= warm_min
                    and float(np.median(bright_score[component])) >= bright_min
                ):
                    edge_keep |= component
            if edge_keep.any():
                cleaned |= edge_keep

            orange_edge = carcaca & ~cleaned
            orange_edge &= depth >= 0.0
            orange_edge &= depth <= 0.18
            orange_edge &= y_frac >= 0.18
            orange_edge &= y_frac <= 0.70
            orange_edge &= warm_score >= q_mask(warm_score, carcaca, 0.44)
            orange_edge &= bright_score >= q_mask(bright_score, carcaca, 0.18)
            orange_edge &= lab_b >= q_mask(lab_b, carcaca, 0.32)
            orange_edge &= red_delta <= q_mask(red_delta, carcaca, 0.995)
            orange_edge &= sat_norm <= q_mask(sat_norm, carcaca, 0.995)
            orange_edge &= chroma_l1 <= q_mask(chroma_l1, carcaca, 0.995)
            orange_edge &= y >= q_mask(y, carcaca, 0.08)
            orange_edge &= ndi.binary_dilation(cleaned, iterations=14)
            orange_edge = ndi.binary_closing(orange_edge, iterations=1) & carcaca & ~cleaned
            orange_edge = base.filtrar_componentes(orange_edge, min_area=10)

            labels_orange, total_orange = ndi.label(orange_edge)
            orange_keep = np.zeros_like(cleaned)
            for label_idx in range(1, total_orange + 1):
                component = labels_orange == label_idx
                area = int(component.sum())
                if area < 10:
                    continue
                ys, xs = np.where(component)
                comp_h = int(ys.max() - ys.min() + 1)
                comp_w = int(xs.max() - xs.min() + 1)
                median_depth = float(np.median(depth[component]))
                median_y = float(np.median(y[component]))
                if (
                    (comp_h >= 18 or comp_w <= 28 or median_depth <= 0.13)
                    and median_y >= q_mask(y, carcaca, 0.10)
                ):
                    orange_keep |= component
            if orange_keep.any():
                cleaned |= orange_keep
    return cleaned & carcaca


def extrair_linha_central(carcaca: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    center_x, valid_rows = base.calcular_linha_central(carcaca)
    esquerda, direita = base.dividir_lados(carcaca, center_x)
    return center_x, valid_rows, esquerda, direita


def desenhar_texto(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, color: tuple[int, int, int]) -> None:
    font = ImageFont.load_default()
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 3
    draw.rectangle(
        (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad),
        fill=(18, 18, 18),
    )
    draw.text((x, y), text, fill=color, font=font)


def salvar_overlay(
    path: Path,
    rgb_uint8: np.ndarray,
    carcaca: np.ndarray,
    gordura: np.ndarray,
    zonas: list[ZonaDinamica],
    center_x: np.ndarray,
    surface_mask: np.ndarray,
    coluna_mask: np.ndarray,
    barriga_mask: np.ndarray,
    out_dir: Path,
    render_style: str,
) -> tuple[Path, Path]:
    img = Image.fromarray(rgb_uint8, mode="RGB").convert("RGBA")
    arr = np.asarray(img).copy()
    if render_style == "filled":
        arr[surface_mask] = (
            arr[surface_mask] * (1.0 - SURFACE_OVERLAY_ALPHA)
            + np.array([255, 215, 60, 255]) * SURFACE_OVERLAY_ALPHA
        ).astype(np.uint8)

        for zona in zonas:
            zmask = zone_mask(carcaca.shape, zona, carcaca, coluna_mask, barriga_mask)
            color_rgba = np.array([zona.color[0], zona.color[1], zona.color[2], 255], dtype=np.uint8)
            arr[zmask] = (arr[zmask] * (1.0 - ZONE_OVERLAY_ALPHA) + color_rgba * ZONE_OVERLAY_ALPHA).astype(np.uint8)

    border = ndi.binary_dilation(carcaca, iterations=2) ^ carcaca
    arr[border] = np.array([40, 235, 95, 255], dtype=np.uint8)

    zone_arr = arr.copy()
    arr[gordura] = (arr[gordura] * (1.0 - FAT_OVERLAY_ALPHA) + FAT_OVERLAY_COLOR * FAT_OVERLAY_ALPHA).astype(np.uint8)

    composed = Image.fromarray(arr, mode="RGBA")
    zone_composed = Image.fromarray(zone_arr, mode="RGBA")
    draw = ImageDraw.Draw(composed)
    zone_draw = ImageDraw.Draw(zone_composed)
    h, w = carcaca.shape

    for zona in zonas:
        for target_draw in (draw, zone_draw):
            width_line = 3 if render_style == "guide" else 2
            target_draw.line((0, zona.top, w, zona.top), fill=zona.color + (230,), width=width_line)
            target_draw.line((0, zona.bottom - 1, w, zona.bottom - 1), fill=zona.color + (170,), width=1)
        zmask = zone_mask(carcaca.shape, zona, carcaca, coluna_mask, barriga_mask)
        ys, xs = np.where(zmask)
        if xs.size:
            desenhar_texto(draw, (int(xs.mean()) - 38, int(ys.mean()) - 7), zona.label, zona.color)
            desenhar_texto(zone_draw, (int(xs.mean()) - 38, int(ys.mean()) - 7), zona.label, zona.color)

    for y in range(0, h, 14):
        cx = center_x[y]
        if np.isfinite(cx):
            draw.line((int(cx), y, int(cx), min(y + 8, h - 1)), fill=(245, 230, 70, 230), width=2)
            zone_draw.line((int(cx), y, int(cx), min(y + 8, h - 1)), fill=(245, 230, 70, 230), width=2)

    if render_style == "guide":
        for zona in zonas:
            zmask = zone_mask(carcaca.shape, zona, carcaca, coluna_mask, barriga_mask)
            zborder = ndi.binary_dilation(zmask, iterations=1) ^ ndi.binary_erosion(zmask, iterations=1)
            ys, xs = np.where(zborder & carcaca)
            if xs.size:
                color = zona.color + (235,)
                points = list(zip(xs.tolist()[:: max(1, len(xs) // 1800)], ys.tolist()[:: max(1, len(ys) // 1800)]))
                for x, y in points:
                    draw.point((int(x), int(y)), fill=color)
                    zone_draw.point((int(x), int(y)), fill=color)

    out_path = out_dir / "overlays" / f"{path.stem}_zonas_dinamicas_gordura.jpg"
    zones_only_path = out_dir / "overlays_zonas" / f"{path.stem}_zonas_dinamicas.jpg"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    zones_only_path.parent.mkdir(parents=True, exist_ok=True)
    composed.convert("RGB").save(out_path, quality=92)
    zone_composed.convert("RGB").save(zones_only_path, quality=92)
    return out_path, zones_only_path


def processar_imagem(
    path: Path,
    output_dir: Path,
    surface_depth: float,
    gordura_metodo: str,
    layout: str,
    coluna_side: str,
    auto_coluna_side: bool,
    ce_coluna_side: str,
    cd_coluna_side: str,
    triagem_model: dict[str, object] | None,
    skip_triagem: bool,
    render_style: str,
    contorno_refino: str,
    gordura_refino: str,
) -> dict[str, object]:
    t_total = time.perf_counter()
    rgb_img = Image.open(path).convert("RGB")
    rgb_uint8 = np.asarray(rgb_img, dtype=np.uint8)
    triagem_sigla = ""
    triagem_scores = ""
    if not skip_triagem and triagem_model is not None:
        triagem_sigla, scores = predict_triagem_model(triagem_model, rgb_uint8)
        triagem_scores = np.array2string(np.asarray(scores), precision=4, separator=" ")
    elif skip_triagem:
        triagem_sigla = "SKIP"
    else:
        triagem_sigla = "SEM_MODELO"

    row_base: dict[str, object] = {
        "arquivo": str(path),
        "classe_esperada": classe_esperada(path),
        "triagem_sigla": triagem_sigla,
        "triagem_scores": triagem_scores,
        "gordura_metodo": gordura_metodo,
        "layout": layout,
        "coluna_side": coluna_side,
        "auto_coluna_side": int(bool(auto_coluna_side)),
        "render_style": render_style,
        "contorno_refino": contorno_refino,
        "gordura_refino": gordura_refino,
    }

    if triagem_sigla in {"SC", "CV"}:
        row_base.update(
            {
                "skip_inspecao": 1,
                "skip_reason": "sem_carcaca" if triagem_sigla == "SC" else "carcaca_virada",
                "overlay_gordura": "",
                "overlay_zonas": "",
                "carcaca_px": 0,
                "gordura_px": 0,
                "gordura_pct": 0.0,
                "tempo_total_ms": round((time.perf_counter() - t_total) * 1000.0, 2),
                "tempo_segmentacao_ms": 0.0,
                "tempo_contorno_ms": 0.0,
                "tempo_gordura_ms": 0.0,
            }
        )
        return row_base

    if auto_coluna_side and triagem_sigla in {"CE", "CD"}:
        coluna_side = ce_coluna_side if triagem_sigla == "CE" else cd_coluna_side
        row_base["coluna_side"] = coluna_side

    ycbcr = np.asarray(rgb_img.convert("YCbCr"), dtype=np.float32)
    rgb = rgb_uint8.astype(np.float32)
    y = ycbcr[..., 0]
    cb = ycbcr[..., 1]
    cr = ycbcr[..., 2]
    runtime = get_runtime_module()
    t0 = time.perf_counter()
    carcaca = runtime.segmentar_carcaca(rgb, y, cb, cr)
    t_segmentacao = time.perf_counter() - t0
    t_contorno = 0.0
    if contorno_refino == "anti_placa_percentil":
        t1 = time.perf_counter()
        carcaca = refinar_contorno_anti_placa_percentil(carcaca)
        t_contorno = time.perf_counter() - t1
    elif contorno_refino == "regularizado_linhas":
        t1 = time.perf_counter()
        carcaca = refinar_contorno_regularizado_linhas(carcaca)
        t_contorno = time.perf_counter() - t1
    t2 = time.perf_counter()
    gordura = base.segmentar_gordura_por_metodo(gordura_metodo, rgb, y, cb, cr, carcaca)
    t_gordura = time.perf_counter() - t2
    if gordura_refino == "sem_carne_escura":
        t3 = time.perf_counter()
        gordura = refinar_gordura_sem_carne_escura(rgb, y, cb, cr, carcaca, gordura)
        t_gordura += time.perf_counter() - t3
    center_x, _, esquerda, direita = extrair_linha_central(carcaca)
    coluna_mask, barriga_mask = selecionar_lado_anatomico(esquerda, direita, coluna_side)
    gordura_esq = gordura & esquerda
    gordura_dir = gordura & direita
    gordura_coluna = gordura & coluna_mask
    gordura_barriga = gordura & barriga_mask
    zonas, meta = calcular_zonas(carcaca, layout)
    depth = base.calcular_profundidade_borda_carcaca(carcaca)
    surface_mask = carcaca & (depth >= 0.0) & (depth <= float(surface_depth))
    overlay, overlay_zonas = salvar_overlay(
        path,
        rgb_uint8,
        carcaca,
        gordura,
        zonas,
        center_x,
        surface_mask,
        coluna_mask,
        barriga_mask,
        output_dir,
        render_style,
    )

    row: dict[str, object] = {
        **row_base,
        "skip_inspecao": 0,
        "skip_reason": "",
        "overlay_gordura": str(overlay),
        "overlay_zonas": str(overlay_zonas),
        "carcaca_px": int(carcaca.sum()),
        "gordura_px": int(gordura.sum()),
        "gordura_pct": round((float(gordura.sum()) / max(float(carcaca.sum()), 1.0)) * 100.0, 4),
        "tempo_segmentacao_ms": round(t_segmentacao * 1000.0, 2),
        "tempo_contorno_ms": round(t_contorno * 1000.0, 2),
        "tempo_gordura_ms": round(t_gordura * 1000.0, 2),
        "tempo_total_ms": round((time.perf_counter() - t_total) * 1000.0, 2),
        **{k: round(v, 4) for k, v in meta.items()},
    }

    if layout == "area4":
        roi_fixos = base.calcular_resultados_rois(carcaca, gordura, esquerda, direita, gordura_esq, gordura_dir)
        for idx, roi in enumerate(roi_fixos, start=1):
            row[f"fixa_roi_{idx}_pct"] = round(roi.gordura_pct, 4)
            row[f"fixa_roi_{idx}_int"] = roi.gordura_int

    for idx, zona in enumerate(zonas, start=1):
        zmask = zone_mask(carcaca.shape, zona, carcaca, coluna_mask, barriga_mask)
        zsurface = zmask & surface_mask
        _, _, z_pct, z_int = pct(zmask, gordura)
        _, _, z_esq_pct, z_esq_int = pct(zmask & esquerda, gordura)
        _, _, z_dir_pct, z_dir_int = pct(zmask & direita, gordura)
        _, _, z_coluna_pct, z_coluna_int = pct(zmask & coluna_mask, gordura_coluna)
        _, _, z_barriga_pct, z_barriga_int = pct(zmask & barriga_mask, gordura_barriga)
        _, _, z_surface_pct, z_surface_int = pct(zsurface, gordura)
        prefix = zona.name
        row[f"{prefix}_top"] = zona.top
        row[f"{prefix}_bottom"] = zona.bottom
        row[f"{prefix}_side"] = zona.side
        row[f"{prefix}_area_share"] = round(float(zmask.sum()) / max(float(carcaca.sum()), 1.0), 6)
        row[f"{prefix}_pct"] = round(z_pct, 4)
        row[f"{prefix}_int"] = z_int
        if layout == "area4" and idx <= 4:
            row[f"{prefix}_delta_vs_fixa_roi_{idx}"] = round(z_pct - float(row[f"fixa_roi_{idx}_pct"]), 4)
        row[f"{prefix}_esquerda_pct"] = round(z_esq_pct, 4)
        row[f"{prefix}_esquerda_int"] = z_esq_int
        row[f"{prefix}_direita_pct"] = round(z_dir_pct, 4)
        row[f"{prefix}_direita_int"] = z_dir_int
        row[f"{prefix}_coluna_pct"] = round(z_coluna_pct, 4)
        row[f"{prefix}_coluna_int"] = z_coluna_int
        row[f"{prefix}_barriga_pct"] = round(z_barriga_pct, 4)
        row[f"{prefix}_barriga_int"] = z_barriga_int
        row[f"{prefix}_superficie_pct"] = round(z_surface_pct, 4)
        row[f"{prefix}_superficie_int"] = z_surface_int
    return row


def salvar_csv(rows: list[dict[str, object]], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "features_zonas_dinamicas.csv"
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def mean_float(rows: list[dict[str, object]], key: str) -> float | None:
    values: list[float] = []
    for row in rows:
        value = row.get(key)
        if value in ("", None):
            continue
        values.append(float(value))
    return sum(values) / len(values) if values else None


def fmt_mean(rows: list[dict[str, object]], key: str) -> str:
    value = mean_float(rows, key)
    return "-" if value is None else f"{value:.2f}"


def salvar_resumo(rows: list[dict[str, object]], output_dir: Path) -> Path:
    summary_path = output_dir / "resumo_zonas_dinamicas.md"
    classes = sorted({str(row.get("classe_esperada", "")) or "sem_classe" for row in rows})
    has_legacy_roi = any("fixa_roi_1_pct" in row for row in rows)
    zone_names: list[str] = []
    for row in rows:
        for key in row:
            if key.startswith("zona_") or key.startswith("z"):
                if key.endswith("_pct") and not key.endswith(("_esquerda_pct", "_direita_pct", "_coluna_pct", "_barriga_pct", "_superficie_pct")):
                    zone_names.append(key[:-4])
        if zone_names:
            break
    triagem_counts: dict[str, int] = {}
    for row in rows:
        sigla = str(row.get("triagem_sigla", ""))
        triagem_counts[sigla] = triagem_counts.get(sigla, 0) + 1
    tempo_total = mean_float(rows, "tempo_total_ms")
    tempo_segmentacao = mean_float(rows, "tempo_segmentacao_ms")
    tempo_contorno = mean_float(rows, "tempo_contorno_ms")
    tempo_gordura = mean_float(rows, "tempo_gordura_ms")
    lines = [
        "# Resumo do estudo de zonas dinamicas",
        "",
        f"Imagens processadas: {len(rows)}",
        f"Layout: {rows[0].get('layout', '') if rows else ''}",
        f"Lado da coluna: {rows[0].get('coluna_side', '') if rows else ''}",
        f"Triagem: {triagem_counts}",
        f"Tempo total medio (ms): {tempo_total:.2f}" if tempo_total is not None else "Tempo total medio (ms): -",
        f"Tempo segmentacao medio (ms): {tempo_segmentacao:.2f}" if tempo_segmentacao is not None else "Tempo segmentacao medio (ms): -",
        f"Tempo contorno medio (ms): {tempo_contorno:.2f}" if tempo_contorno is not None else "Tempo contorno medio (ms): -",
        f"Tempo gordura medio (ms): {tempo_gordura:.2f}" if tempo_gordura is not None else "Tempo gordura medio (ms): -",
        "",
        "## Medias por classe",
        "",
    ]
    if has_legacy_roi:
        lines.extend(
            [
                "| Classe | N | Inspec. | Puladas | Gordura global | Fixa R1 | Fixa R2 | Fixa R3 | Fixa R4 | "
                + " | ".join(zone_names)
                + " |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|" + "---:|" * len(zone_names),
            ]
        )
    else:
        lines.extend(
            [
                "| Classe | N | Inspec. | Puladas | Gordura global | " + " | ".join(zone_names) + " |",
                "|---|---:|---:|---:|---:|" + "---:|" * len(zone_names),
            ]
        )
    for classe in classes:
        subset = [row for row in rows if (str(row.get("classe_esperada", "")) or "sem_classe") == classe]
        inspected = [row for row in subset if int(row.get("skip_inspecao", 0) or 0) == 0]
        values = [
            classe,
            str(len(subset)),
            str(len(inspected)),
            str(len(subset) - len(inspected)),
            fmt_mean(inspected, "gordura_pct"),
        ]
        if has_legacy_roi:
            values.extend(
                [
                    fmt_mean(inspected, "fixa_roi_1_pct"),
                    fmt_mean(inspected, "fixa_roi_2_pct"),
                    fmt_mean(inspected, "fixa_roi_3_pct"),
                    fmt_mean(inspected, "fixa_roi_4_pct"),
                ]
            )
        values.extend(fmt_mean(inspected, f"{name}_pct") for name in zone_names)
        lines.append("| " + " | ".join(values) + " |")

    lines.extend([
        "",
        "## Observacoes",
        "",
        "- `area4`: zonas dinamicas por area acumulada da mascara da carcaca.",
        "- `anatomico7`: zonas Z1..Z7 conforme mapa de acabamento fornecido pelo usuario.",
        "- No `anatomico7`, `--coluna-side` define qual lado do stream e tratado como coluna/dorsal.",
        "- No `anatomico7`, as ROIs antigas nao sao calculadas nem usadas como referencia.",
        "- No `area4`, `fixa_roi_*` existe apenas para comparacao historica com a divisao operacional atual.",
        "- Colunas `*_coluna_*` e `*_barriga_*` ajudam a auditar inversao de lado anatomico.",
        "- Colunas de tempo em ms registram o custo da segmentacao, do refinamento de contorno e da gordura.",
        "- A gordura ainda deve ser validada visualmente; este estudo mede se as divisoes sao mais coerentes antes de integrar na runtime.",
        "",
    ])
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    paths = listar_imagens(args)
    if not paths:
        raise SystemExit(f"Nenhuma imagem encontrada em {args.input_dir}")
    triagem_model = None if args.skip_triagem else load_triagem_model()
    if triagem_model is None and not args.skip_triagem:
        print(f"aviso: modelo de triagem nao encontrado em {TRIAGEM_MODEL_PATH}; processando sem triagem")

    rows: list[dict[str, object]] = []
    failures: list[tuple[Path, str]] = []
    for path in paths:
        try:
            rows.append(
                processar_imagem(
                    path,
                    output_dir,
                    args.surface_depth,
                    args.gordura_metodo,
                    args.layout,
                    args.coluna_side,
                    args.auto_coluna_side,
                    args.ce_coluna_side,
                    args.cd_coluna_side,
                    triagem_model,
                    args.skip_triagem,
                    args.render_style,
                    args.contorno_refino,
                    args.gordura_refino,
                )
            )
            print(f"ok {path}")
        except Exception as exc:
            failures.append((path, str(exc)))
            print(f"erro {path}: {exc}")

    csv_path = salvar_csv(rows, output_dir)
    summary_path = salvar_resumo(rows, output_dir)
    if failures:
        fail_path = output_dir / "falhas.txt"
        with fail_path.open("w", encoding="utf-8") as fp:
            for path, msg in failures:
                fp.write(f"{path}\t{msg}\n")
    print(f"csv={csv_path}")
    print(f"resumo={summary_path}")
    print(f"overlays={output_dir / 'overlays'}")
    print(f"processadas={len(rows)} falhas={len(failures)}")


if __name__ == "__main__":
    main()
