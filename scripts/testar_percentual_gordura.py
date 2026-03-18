from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

try:
    import cv2
except Exception:
    cv2 = None


# Entradas e saida padrao.
INPUTS = [
    Path(
        "Abate 18-02-26 - Versão 7C5JT2S4/"
        "_TZ-0300_2026_02_18_09-59-23.059009_r1-3_r2-3_r3-3_r4-2_r5-1_Excessiva.jpg"
    ),
    Path(
        "Abate 18-02-26 - Versão 7C5JT2S4/"
        "_TZ-0300_2026_02_18_10-28-27.309927_r1-2_r2-3_r3-2_r4-2_r5-1_Mediana.jpg"
    ),
]
OUTPUT_DIR = Path("resultados_gordura_testes_2026-03-12")
DEFAULT_IMAGE_DIR = Path("Abate 18-02-26 - Versão 7C5JT2S4")
DEFAULT_RANDOM_SAMPLE_SIZE = 15
DEFAULT_RANDOM_SAMPLE_SEED = 20260317

# Heuristica de orientacao da carcaca.
ORIENTACAO_PROFILE_SAMPLES = 24
ORIENTACAO_CV_WIDTH_MAX = 0.205
ORIENTACAO_CV_TEXTURE_MIN = 2.8
ORIENTACAO_CV_WHITE_BONE_MAX = 0.60
ORIENTACAO_SIDE_LOW_ASYM_WEIGHT = 1.6
ORIENTACAO_SIDE_TIP_SHIFT_WEIGHT = 0.7
ORIENTACAO_SIDE_MEAN_ASYM_WEIGHT = 0.35
ORIENTACAO_LABEL_TO_DISPLAY = {
    "CE": "CARCACA ESQUERDA",
    "CD": "CARCACA DIREITA",
    "CARCACA_VIRADA": "CARCACA VIRADA",
}

# Janelas finais da aplicacao.
ROI_BANDS = [
    {"name": "roi_1", "label": "1", "top_frac": 0.00, "bottom_frac": 0.25, "color": (235, 55, 55)},
    {"name": "roi_2", "label": "2", "top_frac": 0.25, "bottom_frac": 0.41, "color": (55, 90, 235)},
    {"name": "roi_3", "label": "3", "top_frac": 0.41, "bottom_frac": 0.66, "color": (55, 200, 90)},
    {"name": "roi_4", "label": "4", "top_frac": 0.66, "bottom_frac": 1.00, "color": (235, 190, 40)},
]
ROI_INT_MIN = 0
ROI_INT_MAX = 100

# Linha central baseada nos extremos da mascara.
CENTERLINE_MIN_ROW_PIXELS = 8
CENTERLINE_EDGE_MEDIAN_SIZE = 31
CENTERLINE_EDGE_SMOOTH_SIGMA = 10.0
CENTERLINE_SMOOTH_SIGMA = 7.0
CENTERLINE_COLOR = (245, 220, 55)
CENTERLINE_WIDTH = 3
CENTERLINE_DASH_LENGTH = 16
CENTERLINE_DASH_GAP = 10
SIDE_PANEL_WIDTH = 252
SIDE_PANEL_BG = (18, 18, 18)
SHOW_ORIENTACAO_NO_PAINEL = True

# Faixas usadas para estimar o lado anatomico da carcaca.
PEITO_REFERENCE_TOP_FRAC = 0.24
PEITO_REFERENCE_BOTTOM_FRAC = 0.54
PEITO_CHEST_TOP_FRAC = 0.56
PEITO_CHEST_BOTTOM_FRAC = 0.86
PEITO_TIP_TOP_FRAC = 0.82
PEITO_TIP_BOTTOM_FRAC = 1.00
PEITO_CHEST_PEAK_QUANTILE = 0.80
PEITO_CHEST_WEIGHT = 0.55
PEITO_TIP_WEIGHT = 1.00
PEITO_WIDTH_DELTA_WEIGHT = 0.45
PEITO_MIN_ROWS = 24

# Segmentacao da carcaca.
CARCACA_TISSUE_THRESHOLD = 0.0
CARCACA_MIN_Y = 65.0
CARCACA_SEED_THRESHOLD = 10.0
CARCACA_EXPAND_THRESHOLD = -10.0
CARCACA_EXPAND_MIN_Y = 60.0
RIGHT_ARTIFACT_TISSUE_THRESHOLD = 12.0
RIGHT_ARTIFACT_DISTANCE = 22.0

# Segmentacao da gordura.
FAT_SCORE_THRESHOLD = 0.98
FAT_MIN_Y = 80.0
FAT_WHITE_Y = 102.0
FAT_WHITE_MAX_CHROMA = 13.0
FAT_NEIGHBOR_SCORE_THRESHOLD = 0.93
FAT_NEIGHBOR_MIN_Y = 74.0
FAT_NEIGHBOR_MAX_CHROMA = 18.0
FAT_LIGHT_Y = 96.0
FAT_LIGHT_MAX_CHROMA = 16.0
FAT_DARK_Y_CUTOFF = 88.0
FAT_DARK_SOFT_Y_CUTOFF = 96.0
FAT_DARK_SOFT_SCORE_THRESHOLD = 0.99
FAT_LOCAL_RATIO_MIN = 0.92
FAT_LOCAL_RATIO_Y_CUTOFF = 108.0
FAT_MIN_COMPONENT_AREA = 60


# Resultados por imagem e por ROI.
@dataclass
class ResultadoImagem:
    nome: str
    carcaca_px: int
    gordura_px: int
    gordura_pct: float
    bbox: tuple[int, int, int, int]
    peito_orientacao: str
    peito_score: float
    peito_esquerda_ref_px: float
    peito_direita_ref_px: float
    peito_esquerda_inf_px: float
    peito_direita_inf_px: float
    esquerda_pct: float
    esquerda_int: int
    direita_pct: float
    direita_int: int
    roi_pcts: dict[str, float]
    roi_ints: dict[str, int]
    roi_esquerda_pcts: dict[str, float]
    roi_esquerda_ints: dict[str, int]
    roi_direita_pcts: dict[str, float]
    roi_direita_ints: dict[str, int]


@dataclass
class ResultadoROI:
    name: str
    label: str
    top: int
    bottom: int
    color: tuple[int, int, int]
    centroid_x: float
    centroid_y: float
    carcaca_px: int
    gordura_px: int
    gordura_pct: float
    gordura_int: int
    carcaca_esquerda_px: int
    gordura_esquerda_px: int
    gordura_esquerda_pct: float
    gordura_esquerda_int: int
    carcaca_direita_px: int
    gordura_direita_px: int
    gordura_direita_pct: float
    gordura_direita_int: int


@dataclass
class ResultadoOrientacao:
    orientacao: str
    score: float
    esquerda_ref_px: float
    direita_ref_px: float
    esquerda_inf_px: float
    direita_inf_px: float


@dataclass
class FeaturesOrientacao:
    score: float
    tip_shift: float
    chest_shift: float
    low_asym: float
    mean_asym: float
    median_width_norm: float
    white_bone_ratio: float
    horiz_texture: float
    profile: tuple[float, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="*", help="Lista de imagens para processar")
    parser.add_argument("--input-list", dest="input_list", help="Arquivo texto com uma imagem por linha")
    parser.add_argument("--output-dir", dest="output_dir", default=str(OUTPUT_DIR), help="Pasta de saida")
    parser.add_argument("--only-panel", dest="only_panel", action="store_true", help="Salva apenas a imagem painel_resultados por entrada")
    parser.add_argument("--sample-random", dest="sample_random", type=int, default=DEFAULT_RANDOM_SAMPLE_SIZE, help="Quantidade de imagens aleatorias para usar quando nenhuma entrada explicita for passada")
    parser.add_argument("--sample-seed", dest="sample_seed", type=int, default=DEFAULT_RANDOM_SAMPLE_SEED, help="Seed da amostragem aleatoria padrao")
    return parser.parse_args()


def resolver_inputs(args: argparse.Namespace) -> list[Path]:
    if args.inputs:
        return [Path(item) for item in args.inputs]
    if args.input_list:
        linhas = Path(args.input_list).read_text(encoding="utf-8").splitlines()
        return [Path(item.strip()) for item in linhas if item.strip()]
    candidatos = sorted(DEFAULT_IMAGE_DIR.glob("*.jpg"))
    if not candidatos:
        return INPUTS
    sample_size = max(1, min(args.sample_random, len(candidatos)))
    rng = random.Random(args.sample_seed)
    return rng.sample(candidatos, sample_size)


def carregar_arrays(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb_img = Image.open(path).convert("RGB")
    rgb = np.asarray(rgb_img, dtype=np.float32)
    ycbcr = np.asarray(rgb_img.convert("YCbCr"), dtype=np.float32)
    return rgb, ycbcr, np.asarray(rgb_img)


def componente_maior(mask: np.ndarray) -> np.ndarray:
    labels, total = ndi.label(mask)
    if total == 0:
        return mask
    tamanhos = ndi.sum(mask, labels, range(1, total + 1))
    return labels == (int(np.argmax(tamanhos)) + 1)


def componente_central(mask: np.ndarray) -> np.ndarray:
    labels, total = ndi.label(mask)
    if total == 0:
        return mask

    h, w = mask.shape
    cx = w / 2.0
    cy = h / 2.0
    best_mask = mask
    best_score = None

    for idx in range(1, total + 1):
        comp = labels == idx
        ys, xs = np.where(comp)
        if xs.size == 0:
            continue
        area = xs.size
        score = abs(xs.mean() - cx) * 1.5 + abs(ys.mean() - cy) * 0.05 - area * 0.001
        if best_score is None or score < best_score:
            best_score = score
            best_mask = comp
    return best_mask


def filtrar_componentes(mask: np.ndarray, min_area: int) -> np.ndarray:
    labels, total = ndi.label(mask)
    if total == 0:
        return mask
    tamanhos = ndi.sum(mask, labels, range(1, total + 1))
    keep = np.zeros(total + 1, dtype=bool)
    for idx, tamanho in enumerate(tamanhos, start=1):
        if int(tamanho) >= min_area:
            keep[idx] = True
    return keep[labels]


def clamp_modbus_int(value: float) -> int:
    return max(ROI_INT_MIN, min(ROI_INT_MAX, int(round(value))))


def label_orientacao_para_painel(rotulo: str) -> str:
    return ORIENTACAO_LABEL_TO_DISPLAY.get(rotulo, rotulo)


def extrair_segmentos_linha(row_mask: np.ndarray) -> list[tuple[int, int]]:
    xs = np.flatnonzero(row_mask)
    if xs.size == 0:
        return []

    gaps = np.where(np.diff(xs) > 1)[0]
    starts = np.concatenate(([0], gaps + 1))
    ends = np.concatenate((gaps, [xs.size - 1]))
    return [(int(xs[start]), int(xs[end])) for start, end in zip(starts, ends)]


def calcular_linha_central(carcaca: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, _ = carcaca.shape
    center_x = np.full(h, np.nan, dtype=np.float32)
    valid_rows = np.zeros(h, dtype=bool)
    left_edge = np.full(h, np.nan, dtype=np.float32)
    right_edge = np.full(h, np.nan, dtype=np.float32)

    for y_idx in range(h):
        segments = [
            (x0, x1)
            for x0, x1 in extrair_segmentos_linha(carcaca[y_idx])
            if (x1 - x0 + 1) >= CENTERLINE_MIN_ROW_PIXELS
        ]
        if not segments:
            continue

        left_edge[y_idx] = float(min(x0 for x0, _ in segments))
        right_edge[y_idx] = float(max(x1 for _, x1 in segments))
        valid_rows[y_idx] = True

    if not valid_rows.any():
        center_x[:] = 0.0
        return center_x, valid_rows

    y_coords = np.arange(h, dtype=np.float32)
    left_edge = np.interp(y_coords, y_coords[valid_rows], left_edge[valid_rows]).astype(np.float32)
    right_edge = np.interp(y_coords, y_coords[valid_rows], right_edge[valid_rows]).astype(np.float32)
    left_edge = ndi.median_filter(left_edge, size=CENTERLINE_EDGE_MEDIAN_SIZE, mode="nearest")
    right_edge = ndi.median_filter(right_edge, size=CENTERLINE_EDGE_MEDIAN_SIZE, mode="nearest")
    left_edge = ndi.gaussian_filter1d(left_edge, sigma=CENTERLINE_EDGE_SMOOTH_SIGMA, mode="nearest")
    right_edge = ndi.gaussian_filter1d(right_edge, sigma=CENTERLINE_EDGE_SMOOTH_SIGMA, mode="nearest")
    center_x = ((left_edge + right_edge) / 2.0).astype(np.float32)
    center_x = ndi.gaussian_filter1d(center_x, sigma=CENTERLINE_SMOOTH_SIGMA, mode="nearest")
    return center_x, valid_rows


def dividir_lados(carcaca: np.ndarray, center_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, w = carcaca.shape
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    center_map = center_x[:, None]
    esquerda = carcaca & (x_coords <= center_map)
    direita = carcaca & ~esquerda
    return esquerda, direita


def extrair_profile_orientacao(carcaca: np.ndarray, center_x: np.ndarray) -> tuple[float, ...]:
    row_has_mask = carcaca.any(axis=1)
    ys = np.flatnonzero(row_has_mask)
    if ys.size == 0:
        return tuple(0.0 for _ in range(ORIENTACAO_PROFILE_SAMPLES * 3))

    h, w = carcaca.shape
    left_edges = np.argmax(carcaca, axis=1).astype(np.float32)
    right_edges = (w - 1 - np.argmax(carcaca[:, ::-1], axis=1)).astype(np.float32)
    left_edges[~row_has_mask] = np.nan
    right_edges[~row_has_mask] = np.nan

    left_reach = center_x - left_edges
    right_reach = right_edges - center_x
    width = np.maximum(left_reach + right_reach, 1e-3)

    sample_y = np.linspace(float(ys[0]), float(ys[-1]), ORIENTACAO_PROFILE_SAMPLES)
    src_y = ys.astype(np.float32)
    left_i = np.interp(sample_y, src_y, left_reach[ys]).astype(np.float32)
    right_i = np.interp(sample_y, src_y, right_reach[ys]).astype(np.float32)
    width_i = np.maximum(left_i + right_i, 1e-3)

    # As pontas muito finas da carcaca fazem a assimetria explodir por causa da
    # largura local quase zero. Aqui o objetivo e manter a forma global, nao
    # deixar um fiapo dominar a decisao lateral.
    asym = np.clip((left_i - right_i) / width_i, -1.5, 1.5).astype(np.float32)
    width_norm = (width_i / np.max(width_i)).astype(np.float32)
    asym_grad = np.clip(np.gradient(asym), -1.0, 1.0).astype(np.float32)
    profile = np.concatenate([asym, width_norm, asym_grad]).astype(np.float32)
    return tuple(float(val) for val in profile.tolist())


def extrair_features_orientacao(
    carcaca: np.ndarray,
    center_x: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
) -> tuple[FeaturesOrientacao, float, float, float, float]:
    h, w = carcaca.shape
    row_has_mask = carcaca.any(axis=1)
    valid_rows = np.flatnonzero(row_has_mask)
    if valid_rows.size == 0:
        profile = extrair_profile_orientacao(carcaca, center_x)
        return FeaturesOrientacao(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, profile), 0.0, 0.0, 0.0, 0.0

    left_edges = np.argmax(carcaca, axis=1).astype(np.float32)
    right_edges = (w - 1 - np.argmax(carcaca[:, ::-1], axis=1)).astype(np.float32)
    left_edges[~row_has_mask] = np.nan
    right_edges[~row_has_mask] = np.nan

    left_reach = center_x - left_edges
    right_reach = right_edges - center_x
    row_width = left_reach + right_reach

    y_min = int(valid_rows[0])
    y_max = int(valid_rows[-1])
    body_h = max(y_max - y_min + 1, 1)

    ref_top = y_min + int(round(body_h * PEITO_REFERENCE_TOP_FRAC))
    ref_bottom = y_min + int(round(body_h * PEITO_REFERENCE_BOTTOM_FRAC))
    chest_top = y_min + int(round(body_h * PEITO_CHEST_TOP_FRAC))
    chest_bottom = y_min + int(round(body_h * PEITO_CHEST_BOTTOM_FRAC))
    tip_top = y_min + int(round(body_h * PEITO_TIP_TOP_FRAC))
    tip_bottom = y_min + int(round(body_h * PEITO_TIP_BOTTOM_FRAC))

    ref_mask = row_has_mask & (np.arange(h) >= ref_top) & (np.arange(h) < ref_bottom)
    chest_mask = row_has_mask & (np.arange(h) >= chest_top) & (np.arange(h) < chest_bottom)
    tip_mask = row_has_mask & (np.arange(h) >= tip_top) & (np.arange(h) < tip_bottom)
    if int(ref_mask.sum()) < PEITO_MIN_ROWS or int(chest_mask.sum()) < PEITO_MIN_ROWS:
        fallback_score = float(np.nanmean(left_reach[row_has_mask]) - np.nanmean(right_reach[row_has_mask]))
        features = FeaturesOrientacao(
            score=fallback_score,
            tip_shift=0.0,
            chest_shift=0.0,
            low_asym=fallback_score,
            mean_asym=fallback_score,
            median_width_norm=0.0,
            white_bone_ratio=0.0,
            horiz_texture=0.0,
            profile=extrair_profile_orientacao(carcaca, center_x),
        )
        return features, 0.0, 0.0, 0.0, 0.0

    left_ref = float(np.nanmedian(left_reach[ref_mask]))
    right_ref = float(np.nanmedian(right_reach[ref_mask]))
    left_inf = float(np.nanmedian(left_reach[chest_mask]))
    right_inf = float(np.nanmedian(right_reach[chest_mask]))

    # 1) Projecao do peito no terco inferior, comparada com o tronco medio.
    chest_width = row_width[chest_mask]
    chest_cut = float(np.nanquantile(chest_width, PEITO_CHEST_PEAK_QUANTILE))
    chest_peak_mask = chest_mask & (row_width >= chest_cut)
    chest_asym = float(np.nanmedian((left_reach - right_reach)[chest_peak_mask])) if np.any(chest_peak_mask) else 0.0

    delta_left = left_inf - left_ref
    delta_right = right_inf - right_ref
    width_delta_score = delta_left - delta_right

    # 2) Ponta inferior: qual lado leva o centro do "bico" da carcaca na base.
    if np.any(tip_mask):
        tip_offsets = (right_edges[tip_mask] + left_edges[tip_mask]) / 2.0 - center_x[tip_mask]
        tip_score = float(np.nanmedian(tip_offsets))
    else:
        tip_score = 0.0

    if np.any(chest_mask):
        chest_shift = float(np.nanmedian(((right_edges[chest_mask] + left_edges[chest_mask]) / 2.0) - center_x[chest_mask]))
    else:
        chest_shift = 0.0

    low_mask = row_has_mask & (np.arange(h) >= (y_min + int(round(body_h * 0.60)))) & (np.arange(h) < (y_min + int(round(body_h * 0.95))))
    low_asym = float(np.nanmedian((left_reach - right_reach)[low_mask])) if np.any(low_mask) else 0.0
    mean_asym = float(np.nanmean((left_reach - right_reach)[row_has_mask])) if np.any(row_has_mask) else 0.0

    ref_mask = row_has_mask & (np.arange(h) >= (y_min + int(round(body_h * 0.22)))) & (np.arange(h) < (y_min + int(round(body_h * 0.62))))
    median_width_norm = float(np.nanmedian(row_width[ref_mask]) / max(1.0, float(body_h))) if np.any(ref_mask) else 0.0

    rib_mask = np.zeros_like(carcaca, dtype=bool)
    rib_mask[y_min + int(round(body_h * 0.18)): y_min + int(round(body_h * 0.58)), :] = True
    rib_mask &= carcaca
    dist = ndi.distance_transform_edt(carcaca)
    inner_rib = rib_mask & (dist > 10.0)
    chroma = np.sqrt((cb - 128.0) ** 2 + (cr - 128.0) ** 2)
    white_bone = inner_rib & (y > 118.0) & (chroma < 18.0)
    gx = np.abs(np.gradient(y, axis=1))
    white_bone_ratio = float(white_bone.sum() / max(1, int(inner_rib.sum()))) if np.any(inner_rib) else 0.0
    horiz_texture = float(gx[inner_rib].mean()) if np.any(inner_rib) else 0.0

    score = (
        (chest_asym * PEITO_CHEST_WEIGHT)
        + (tip_score * PEITO_TIP_WEIGHT)
        + (width_delta_score * PEITO_WIDTH_DELTA_WEIGHT)
    )
    features = FeaturesOrientacao(
        score=score,
        tip_shift=tip_score,
        chest_shift=chest_shift,
        low_asym=low_asym,
        mean_asym=mean_asym,
        median_width_norm=median_width_norm,
        white_bone_ratio=white_bone_ratio,
        horiz_texture=horiz_texture,
        profile=extrair_profile_orientacao(carcaca, center_x),
    )
    return features, left_ref, right_ref, left_inf, right_inf


def classificar_orientacao_heuristica(features: FeaturesOrientacao) -> str:
    if (
        features.median_width_norm <= ORIENTACAO_CV_WIDTH_MAX
        and features.horiz_texture >= ORIENTACAO_CV_TEXTURE_MIN
        and features.white_bone_ratio <= ORIENTACAO_CV_WHITE_BONE_MAX
    ):
        return "CARCACA_VIRADA"

    side_score = (
        (ORIENTACAO_SIDE_LOW_ASYM_WEIGHT * features.low_asym)
        - (ORIENTACAO_SIDE_TIP_SHIFT_WEIGHT * features.tip_shift)
        + (ORIENTACAO_SIDE_MEAN_ASYM_WEIGHT * features.mean_asym)
    )
    return "CD" if side_score >= 0.0 else "CE"


def calcular_orientacao_carcaca(
    carcaca: np.ndarray,
    center_x: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
) -> ResultadoOrientacao:
    features, left_ref, right_ref, left_inf, right_inf = extrair_features_orientacao(carcaca, center_x, y, cb, cr)
    rotulo = classificar_orientacao_heuristica(features)

    return ResultadoOrientacao(
        orientacao=label_orientacao_para_painel(rotulo),
        score=features.score,
        esquerda_ref_px=left_ref,
        direita_ref_px=right_ref,
        esquerda_inf_px=left_inf,
        direita_inf_px=right_inf,
    )


def calcular_percentual_regiao(carcaca_mask: np.ndarray, gordura_mask: np.ndarray) -> tuple[int, int, float, int]:
    carcaca_px = int(carcaca_mask.sum())
    gordura_px = int(gordura_mask.sum())
    gordura_pct = (gordura_px / carcaca_px) * 100.0 if carcaca_px else 0.0
    return carcaca_px, gordura_px, gordura_pct, clamp_modbus_int(gordura_pct)


def calcular_resultados_rois(
    carcaca: np.ndarray,
    gordura: np.ndarray,
    carcaca_esquerda: np.ndarray,
    carcaca_direita: np.ndarray,
    gordura_esquerda: np.ndarray,
    gordura_direita: np.ndarray,
) -> list[ResultadoROI]:
    h, w = carcaca.shape
    resultados: list[ResultadoROI] = []
    for roi in ROI_BANDS:
        top = int(round(h * roi["top_frac"]))
        bottom = int(round(h * roi["bottom_frac"]))
        roi_mask = np.zeros((h, w), dtype=bool)
        roi_mask[top:bottom, :] = True
        carcaca_roi = carcaca & roi_mask
        gordura_roi = gordura & roi_mask
        ys_roi, xs_roi = np.where(carcaca_roi)
        if xs_roi.size:
            centroid_x = float(xs_roi.mean())
            centroid_y = float(ys_roi.mean())
        else:
            centroid_x = float(w / 2.0)
            centroid_y = float((top + bottom) / 2.0)
        carcaca_px, gordura_px, gordura_pct, gordura_int = calcular_percentual_regiao(carcaca_roi, gordura_roi)
        carcaca_esquerda_roi, gordura_esquerda_roi, gordura_esquerda_pct, gordura_esquerda_int = calcular_percentual_regiao(
            carcaca_esquerda & roi_mask,
            gordura_esquerda & roi_mask,
        )
        carcaca_direita_roi, gordura_direita_roi, gordura_direita_pct, gordura_direita_int = calcular_percentual_regiao(
            carcaca_direita & roi_mask,
            gordura_direita & roi_mask,
        )
        resultados.append(
            ResultadoROI(
                name=roi["name"],
                label=roi["label"],
                top=top,
                bottom=bottom,
                color=tuple(roi["color"]),
                centroid_x=centroid_x,
                centroid_y=centroid_y,
                carcaca_px=carcaca_px,
                gordura_px=gordura_px,
                gordura_pct=gordura_pct,
                gordura_int=gordura_int,
                carcaca_esquerda_px=carcaca_esquerda_roi,
                gordura_esquerda_px=gordura_esquerda_roi,
                gordura_esquerda_pct=gordura_esquerda_pct,
                gordura_esquerda_int=gordura_esquerda_int,
                carcaca_direita_px=carcaca_direita_roi,
                gordura_direita_px=gordura_direita_roi,
                gordura_direita_pct=gordura_direita_pct,
                gordura_direita_int=gordura_direita_int,
            )
        )
    return resultados


def segmentar_carcaca_heuristica(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    warm_score = (r - b) + (0.6 * (g - b)) + (0.25 * (y - 110.0))

    local_mean = ndi.gaussian_filter(y, sigma=3)
    local_sq = ndi.gaussian_filter(y**2, sigma=3)
    local_std = np.sqrt(np.maximum(local_sq - local_mean**2, 0.0))
    tissue_score = warm_score + (1.5 * local_std)

    carcaca = (tissue_score > CARCACA_TISSUE_THRESHOLD) & (y > CARCACA_MIN_Y)
    h, w = y.shape
    central = np.zeros_like(carcaca, dtype=bool)
    central[int(h * 0.06):int(h * 0.97), int(w * 0.10):int(w * 0.82)] = True

    seed = carcaca & central & (tissue_score > CARCACA_SEED_THRESHOLD)
    seed = ndi.binary_opening(seed, iterations=1)
    seed = componente_central(seed)

    carcaca = ndi.binary_propagation(seed, mask=carcaca)
    carcaca = ndi.binary_closing(carcaca, iterations=3)
    carcaca = ndi.binary_fill_holes(carcaca)
    carcaca = ndi.binary_opening(carcaca, iterations=1)
    carcaca = componente_central(carcaca)

    # Limpa artefato fraco conectado a borda direita sem amputar a ponta da peca.
    dist = ndi.distance_transform_edt(carcaca)
    h, w = y.shape
    right_seed_col = max(w - 23, 0)
    right_seed = np.zeros_like(carcaca, dtype=bool)
    right_seed[:, right_seed_col:] = carcaca[:, right_seed_col:]
    right_removable = carcaca & (dist < 20.0) & (tissue_score < 8.0)
    right_artifact = ndi.binary_propagation(right_seed, mask=right_removable)
    carcaca = carcaca & ~right_artifact
    carcaca = ndi.binary_closing(carcaca, iterations=2)
    carcaca = ndi.binary_fill_holes(carcaca)
    carcaca = componente_central(carcaca)

    # Depois de obter um nucleo confiavel, expande a mascara para recuperar
    # carne que ficou para fora do contorno verde. Aqui a prioridade e recall:
    # a carcaca inteira precisa ficar dentro do verde antes de medir gordura.
    broad_tissue = (tissue_score > CARCACA_EXPAND_THRESHOLD) & (y > CARCACA_EXPAND_MIN_Y)
    carcaca_seed = ndi.binary_dilation(carcaca, iterations=5)
    carcaca = ndi.binary_propagation(carcaca_seed, mask=(broad_tissue | carcaca_seed))
    carcaca = ndi.binary_closing(carcaca, iterations=2)
    carcaca = ndi.binary_fill_holes(carcaca)

    # Limpa novamente o que estiver conectado a direita com score fraco,
    # preservando o miolo e a ponta inferior da peca.
    dist = ndi.distance_transform_edt(carcaca)
    right_seed = np.zeros_like(carcaca, dtype=bool)
    right_seed[:, right_seed_col:] = carcaca[:, right_seed_col:]
    right_removable = carcaca & (dist < RIGHT_ARTIFACT_DISTANCE) & (tissue_score < RIGHT_ARTIFACT_TISSUE_THRESHOLD)
    right_artifact = ndi.binary_propagation(right_seed, mask=right_removable)
    carcaca = carcaca & ~right_artifact
    carcaca = ndi.binary_closing(carcaca, iterations=2)
    carcaca = ndi.binary_fill_holes(carcaca)
    carcaca = componente_central(carcaca)
    return carcaca


def segmentar_carcaca_grabcut(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    if cv2 is None:
        return segmentar_carcaca_heuristica(rgb, y, cb, cr)

    h, w = y.shape
    base_mask = segmentar_carcaca_heuristica(rgb, y, cb, cr)

    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    border = 12
    gc_mask[:border, :] = cv2.GC_BGD
    gc_mask[-border:, :] = cv2.GC_BGD
    gc_mask[:, :border] = cv2.GC_BGD
    gc_mask[:, -border:] = cv2.GC_BGD

    # O corpo da carcaca fica quase sempre no miolo vertical da imagem.
    slab_x0 = int(w * 0.14)
    slab_x1 = int(w * 0.84)
    slab_y0 = int(h * 0.04)
    slab_y1 = int(h * 0.98)
    gc_mask[slab_y0:slab_y1, slab_x0:slab_x1] = cv2.GC_PR_FGD

    if base_mask.any():
        gc_mask[base_mask] = cv2.GC_PR_FGD
        core = ndi.binary_erosion(base_mask, iterations=8)
        if core.any():
            gc_mask[core] = cv2.GC_FGD
    else:
        core_x0 = int(w * 0.28)
        core_x1 = int(w * 0.70)
        core_y0 = int(h * 0.10)
        core_y1 = int(h * 0.90)
        gc_mask[core_y0:core_y1, core_x0:core_x1] = cv2.GC_FGD

    # A faixa muito a direita costuma ser fundo/suporte.
    gc_mask[:, int(w * 0.94):] = cv2.GC_BGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(rgb.astype(np.uint8), gc_mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)

    carcaca = np.isin(gc_mask, [cv2.GC_FGD, cv2.GC_PR_FGD])
    if not carcaca.any():
        return base_mask

    carcaca = componente_central(carcaca)
    carcaca = ndi.binary_closing(carcaca, iterations=3)
    carcaca = ndi.binary_fill_holes(carcaca)
    carcaca = ndi.binary_opening(carcaca, iterations=1)

    # Remove fiapos finos conectados diretamente a borda direita.
    right_seed = np.zeros_like(carcaca, dtype=bool)
    right_seed[:, max(w - 3, 0):] = carcaca[:, max(w - 3, 0):]
    dist = ndi.distance_transform_edt(carcaca)
    right_thin = carcaca & (dist < 10.0)
    right_artifact = ndi.binary_propagation(right_seed, mask=right_thin)
    carcaca = carcaca & ~right_artifact

    carcaca = ndi.binary_closing(carcaca, iterations=2)
    carcaca = ndi.binary_fill_holes(carcaca)
    carcaca = componente_central(carcaca)
    return carcaca


def segmentar_carcaca(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    return segmentar_carcaca_grabcut(rgb, y, cb, cr)


def segmentar_gordura(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray, carcaca: np.ndarray) -> np.ndarray:
    chroma = np.sqrt((cb - 128.0) ** 2 + (cr - 128.0) ** 2)
    local_y = ndi.gaussian_filter(y, sigma=18)
    local_ratio = y / (local_y + 1e-3)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    yellow = ((r + g) / 2.0) - b

    score = local_ratio - (0.008 * chroma) + (0.006 * yellow)
    # Combina uma regra relativa ao entorno com uma regra de branco pouco saturado
    # para captar melhor gordura superficial visivel.
    gordura_score = carcaca & (score > FAT_SCORE_THRESHOLD) & (y > FAT_MIN_Y)
    gordura_branca = carcaca & (y > FAT_WHITE_Y) & (chroma < FAT_WHITE_MAX_CHROMA)
    gordura = gordura_score | gordura_branca

    # Expande um pouco a gordura a partir do nucleo ja detectado, mas apenas
    # para vizinhos com aparencia ainda compativel com gordura.
    gordura_seed = ndi.binary_closing(gordura, iterations=1)
    gordura_vizinha = carcaca & ((score > FAT_NEIGHBOR_SCORE_THRESHOLD) & (y > FAT_NEIGHBOR_MIN_Y) & (chroma < FAT_NEIGHBOR_MAX_CHROMA))
    gordura_clara = carcaca & (y > FAT_LIGHT_Y) & (chroma < FAT_LIGHT_MAX_CHROMA)
    gordura_relaxada = gordura_vizinha | gordura_clara
    gordura = ndi.binary_propagation(gordura_seed, mask=(gordura_seed | gordura_relaxada))

    # Regioes escuras nao devem entrar como gordura, mesmo que estejam conectadas
    # a um nucleo valido por expansao.
    dark_region = (
        (y < FAT_DARK_Y_CUTOFF)
        | ((y < FAT_DARK_SOFT_Y_CUTOFF) & (score < FAT_DARK_SOFT_SCORE_THRESHOLD))
        | ((local_ratio < FAT_LOCAL_RATIO_MIN) & (y < FAT_LOCAL_RATIO_Y_CUTOFF))
    )
    gordura = gordura & ~dark_region

    gordura = ndi.binary_opening(gordura, iterations=1)
    gordura = ndi.binary_closing(gordura, iterations=3)
    gordura = filtrar_componentes(gordura, min_area=FAT_MIN_COMPONENT_AREA)
    return gordura


def mask_to_image(mask: np.ndarray) -> Image.Image:
    return Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), mode="L")


def add_label(image: Image.Image, label: str) -> Image.Image:
    canvas = Image.new("RGB", (image.width, image.height + 36), (18, 18, 18))
    canvas.paste(image.convert("RGB"), (0, 36))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), label, fill=(240, 240, 240))
    return canvas


def escurecer_cor(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return tuple(max(0, min(255, int(round(channel * factor)))) for channel in color)


def desenhar_texto_com_box(
    draw: ImageDraw.ImageDraw,
    center: tuple[float, float],
    text: str,
    font_size: int,
    text_fill: tuple[int, int, int],
    box_fill: tuple[int, int, int],
    box_outline: tuple[int, int, int],
    padding: tuple[int, int] = (10, 6),
    radius: int = 10,
    shadow_offset: tuple[int, int] = (3, 3),
) -> None:
    cx, cy = center
    try:
        bbox = draw.textbbox((cx, cy), text, anchor="mm", font_size=font_size)
    except TypeError:
        text_w = max(font_size, int(round(len(text) * font_size * 0.62)))
        text_h = int(round(font_size * 1.2))
        bbox = (
            int(round(cx - (text_w / 2))),
            int(round(cy - (text_h / 2))),
            int(round(cx + (text_w / 2))),
            int(round(cy + (text_h / 2))),
        )

    pad_x, pad_y = padding
    x0 = int(round(bbox[0] - pad_x))
    y0 = int(round(bbox[1] - pad_y))
    x1 = int(round(bbox[2] + pad_x))
    y1 = int(round(bbox[3] + pad_y))
    sx, sy = shadow_offset
    draw.rounded_rectangle([(x0 + sx, y0 + sy), (x1 + sx, y1 + sy)], radius=radius, fill=(0, 0, 0))
    draw.rounded_rectangle([(x0, y0), (x1, y1)], radius=radius, fill=box_fill, outline=box_outline, width=2)
    draw.text((cx, cy), text, fill=text_fill, font_size=font_size, anchor="mm")


def desenhar_linha_central(image: Image.Image, center_x: np.ndarray, valid_rows: np.ndarray) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    valid_idx = np.where(valid_rows)[0]
    if valid_idx.size == 0:
        return out

    start_y = int(valid_idx[0])
    end_y = int(valid_idx[-1])
    step = CENTERLINE_DASH_LENGTH + CENTERLINE_DASH_GAP

    for seg_start in range(start_y, end_y + 1, step):
        seg_end = min(seg_start + CENTERLINE_DASH_LENGTH, end_y + 1)
        pts = []
        for y_idx in range(seg_start, seg_end):
            if not valid_rows[y_idx]:
                continue
            pts.append((int(round(center_x[y_idx])), y_idx))
        if len(pts) >= 2:
            draw.line(pts, fill=CENTERLINE_COLOR, width=CENTERLINE_WIDTH)
        elif len(pts) == 1:
            x_val, y_val = pts[0]
            draw.ellipse(
                [
                    (x_val - CENTERLINE_WIDTH, y_val - CENTERLINE_WIDTH),
                    (x_val + CENTERLINE_WIDTH, y_val + CENTERLINE_WIDTH),
                ],
                fill=CENTERLINE_COLOR,
            )
    return out


def desenhar_rois(
    image: Image.Image,
    rois: list[ResultadoROI],
    total_esquerda_int: int,
    total_direita_int: int,
    orientacao: ResultadoOrientacao,
) -> Image.Image:
    out = image.copy()
    width, height = out.size
    canvas = Image.new("RGB", (width + SIDE_PANEL_WIDTH, height), SIDE_PANEL_BG)
    draw = ImageDraw.Draw(canvas)
    orientacao_label = orientacao.orientacao.upper()
    sidebar_on_right = orientacao_label == "CARCACA DIREITA"
    hide_percentuais = orientacao_label == "CARCACA VIRADA"

    if sidebar_on_right:
        canvas.paste(out, (0, 0))
        panel_x0 = width
        panel_cx = width + (SIDE_PANEL_WIDTH / 2.0)
        image_x0 = 0
        image_x1 = width - 1
        separator_x = width
    else:
        canvas.paste(out, (SIDE_PANEL_WIDTH, 0))
        panel_x0 = 0
        panel_cx = SIDE_PANEL_WIDTH / 2.0
        image_x0 = SIDE_PANEL_WIDTH
        image_x1 = SIDE_PANEL_WIDTH + width - 1
        separator_x = SIDE_PANEL_WIDTH

    draw.line([(separator_x, 0), (separator_x, height - 1)], fill=(42, 42, 42), width=2)
    topo_box_fill = escurecer_cor(CENTERLINE_COLOR, 0.18)
    if not hide_percentuais:
        desenhar_texto_com_box(
            draw,
            center=(panel_cx - 48, 22),
            text=f"{total_esquerda_int}%",
            font_size=21,
            text_fill=CENTERLINE_COLOR,
            box_fill=topo_box_fill,
            box_outline=CENTERLINE_COLOR,
            padding=(10, 6),
            radius=10,
        )
        desenhar_texto_com_box(
            draw,
            center=(panel_cx + 48, 22),
            text=f"{total_direita_int}%",
            font_size=21,
            text_fill=CENTERLINE_COLOR,
            box_fill=topo_box_fill,
            box_outline=CENTERLINE_COLOR,
            padding=(10, 6),
            radius=10,
        )
    for roi in rois:
        y0 = roi.top
        y1 = max(roi.bottom - 1, roi.top)
        color = roi.color
        draw.rectangle([(image_x0 + 1, y0), (image_x1 - 1, y1)], outline=color, width=3)
        center_y = int(round(min(max(roi.centroid_y, y0 + 30.0), y1 - 30.0)))
        step_y = min(36, max(26, (y1 - y0) // 5))
        box_fill = escurecer_cor(color, 0.18)

        desenhar_texto_com_box(
            draw,
            center=(panel_cx, center_y - step_y),
            text=roi.label,
            font_size=28,
            text_fill=color,
            box_fill=box_fill,
            box_outline=color,
            padding=(8, 5),
            radius=10,
        )
        if not hide_percentuais:
            desenhar_texto_com_box(
                draw,
                center=(panel_cx, center_y),
                text=f"{roi.gordura_int}%",
                font_size=20,
                text_fill=color,
                box_fill=box_fill,
                box_outline=color,
                padding=(10, 6),
                radius=10,
            )
            desenhar_texto_com_box(
                draw,
                center=(panel_cx, center_y + step_y),
                text=f"E{roi.gordura_esquerda_int}% D{roi.gordura_direita_int}%",
                font_size=14,
                text_fill=color,
                box_fill=box_fill,
                box_outline=color,
                padding=(10, 5),
                radius=10,
            )
    if SHOW_ORIENTACAO_NO_PAINEL:
        desenhar_texto_com_box(
            draw,
            center=(panel_cx, height - 28),
            text=orientacao.orientacao,
            font_size=20,
            text_fill=(245, 245, 245),
            box_fill=(36, 36, 36),
            box_outline=CENTERLINE_COLOR,
            padding=(12, 6),
            radius=12,
        )
    return canvas


def montar_overlay(
    rgb: np.ndarray,
    carcaca: np.ndarray,
    gordura: np.ndarray,
    rois: list[ResultadoROI],
    center_x: np.ndarray,
    valid_rows: np.ndarray,
    total_esquerda_int: int,
    total_direita_int: int,
    orientacao: ResultadoOrientacao,
) -> Image.Image:
    base = Image.fromarray(rgb.astype(np.uint8), mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    carcaca_borda = ndi.binary_dilation(carcaca, iterations=3) ^ carcaca

    arr = np.array(overlay, copy=True)
    arr[gordura] = np.array([220, 40, 40, 120], dtype=np.uint8)
    arr[carcaca_borda] = np.array([50, 220, 90, 255], dtype=np.uint8)
    overlay = Image.fromarray(arr, mode="RGBA")
    composed = Image.alpha_composite(base, overlay).convert("RGB")
    composed = desenhar_linha_central(composed, center_x, valid_rows)
    return desenhar_rois(composed, rois, total_esquerda_int, total_direita_int, orientacao)


def montar_painel(
    original: np.ndarray,
    carcaca: np.ndarray,
    gordura: np.ndarray,
    rois: list[ResultadoROI],
    center_x: np.ndarray,
    valid_rows: np.ndarray,
    total_esquerda_int: int,
    total_direita_int: int,
    orientacao: ResultadoOrientacao,
) -> Image.Image:
    overlay = montar_overlay(
        original,
        carcaca,
        gordura,
        rois,
        center_x,
        valid_rows,
        total_esquerda_int,
        total_direita_int,
        orientacao,
    )
    mask_carcaca = mask_to_image(carcaca).convert("RGB")
    mask_gordura = mask_to_image(gordura).convert("RGB")
    quadros = [
        add_label(
            Image.fromarray(original.astype(np.uint8), mode="RGB"),
            "Original",
        ),
        add_label(mask_carcaca, "Mascara da carcaca"),
        add_label(mask_gordura, "Mascara da gordura"),
        add_label(overlay, "Overlay"),
    ]
    largura = max(img.width for img in quadros)
    altura = max(img.height for img in quadros)
    painel = Image.new("RGB", (largura * 2, altura * 2), (24, 24, 24))
    posicoes = [(0, 0), (largura, 0), (0, altura), (largura, altura)]
    for img, (x, y) in zip(quadros, posicoes):
        painel.paste(img, (x, y))
    return painel


def salvar_resultados(
    path: Path,
    rgb: np.ndarray,
    carcaca: np.ndarray,
    gordura: np.ndarray,
    roi_resultados: list[ResultadoROI],
    center_x: np.ndarray,
    valid_rows: np.ndarray,
    esquerda_pct: float,
    esquerda_int: int,
    direita_pct: float,
    direita_int: int,
    orientacao: ResultadoOrientacao,
    output_dir: Path,
    only_panel: bool = False,
) -> ResultadoImagem:
    nome_base = path.stem
    prefixo = f"{nome_base}__"

    overlay = montar_overlay(
        rgb,
        carcaca,
        gordura,
        roi_resultados,
        center_x,
        valid_rows,
        esquerda_int,
        direita_int,
        orientacao,
    )
    painel = montar_painel(
        rgb,
        carcaca,
        gordura,
        roi_resultados,
        center_x,
        valid_rows,
        esquerda_int,
        direita_int,
        orientacao,
    )
    if not only_panel:
        Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(output_dir / f"{prefixo}original.jpg", quality=95)
        mask_to_image(carcaca).save(output_dir / f"{prefixo}mascara_carcaca.png")
        mask_to_image(gordura).save(output_dir / f"{prefixo}mascara_gordura.png")
        overlay.save(output_dir / f"{prefixo}overlay_gordura.png", quality=95)
    painel.save(output_dir / f"{prefixo}painel_resultados.png", quality=95)

    rows, cols = np.where(carcaca)
    bbox = (int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max()))
    carcaca_px = int(carcaca.sum())
    gordura_px = int(gordura.sum())
    gordura_pct = (gordura_px / carcaca_px) * 100.0 if carcaca_px else 0.0
    roi_pcts = {roi.name: roi.gordura_pct for roi in roi_resultados}
    roi_ints = {roi.name: roi.gordura_int for roi in roi_resultados}
    roi_esquerda_pcts = {roi.name: roi.gordura_esquerda_pct for roi in roi_resultados}
    roi_esquerda_ints = {roi.name: roi.gordura_esquerda_int for roi in roi_resultados}
    roi_direita_pcts = {roi.name: roi.gordura_direita_pct for roi in roi_resultados}
    roi_direita_ints = {roi.name: roi.gordura_direita_int for roi in roi_resultados}

    return ResultadoImagem(
        nome=path.name,
        carcaca_px=carcaca_px,
        gordura_px=gordura_px,
        gordura_pct=gordura_pct,
        bbox=bbox,
        peito_orientacao=orientacao.orientacao,
        peito_score=orientacao.score,
        peito_esquerda_ref_px=orientacao.esquerda_ref_px,
        peito_direita_ref_px=orientacao.direita_ref_px,
        peito_esquerda_inf_px=orientacao.esquerda_inf_px,
        peito_direita_inf_px=orientacao.direita_inf_px,
        esquerda_pct=esquerda_pct,
        esquerda_int=esquerda_int,
        direita_pct=direita_pct,
        direita_int=direita_int,
        roi_pcts=roi_pcts,
        roi_ints=roi_ints,
        roi_esquerda_pcts=roi_esquerda_pcts,
        roi_esquerda_ints=roi_esquerda_ints,
        roi_direita_pcts=roi_direita_pcts,
        roi_direita_ints=roi_direita_ints,
    )


def salvar_resumos(resultados: list[ResultadoImagem], output_dir: Path) -> None:
    csv_path = output_dir / "resumo.csv"
    roi_pct_headers = [f"{roi['name']}_pct" for roi in ROI_BANDS]
    roi_int_headers = [f"{roi['name']}_int" for roi in ROI_BANDS]
    roi_esq_pct_headers = [f"{roi['name']}_esquerda_pct" for roi in ROI_BANDS]
    roi_esq_int_headers = [f"{roi['name']}_esquerda_int" for roi in ROI_BANDS]
    roi_dir_pct_headers = [f"{roi['name']}_direita_pct" for roi in ROI_BANDS]
    roi_dir_int_headers = [f"{roi['name']}_direita_int" for roi in ROI_BANDS]
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "arquivo",
                "carcaca_px",
                "gordura_px",
                "gordura_pct",
                "bbox_xyxy",
                "peito_orientacao",
                "peito_score_px",
                "peito_esquerda_ref_px",
                "peito_direita_ref_px",
                "peito_esquerda_inf_px",
                "peito_direita_inf_px",
                "esquerda_pct",
                "esquerda_int",
                "direita_pct",
                "direita_int",
                *roi_pct_headers,
                *roi_int_headers,
                *roi_esq_pct_headers,
                *roi_esq_int_headers,
                *roi_dir_pct_headers,
                *roi_dir_int_headers,
            ]
        )
        for item in resultados:
            writer.writerow(
                [
                    item.nome,
                    item.carcaca_px,
                    item.gordura_px,
                    f"{item.gordura_pct:.2f}",
                    f"{item.bbox[0]},{item.bbox[1]},{item.bbox[2]},{item.bbox[3]}",
                    item.peito_orientacao,
                    f"{item.peito_score:.2f}",
                    f"{item.peito_esquerda_ref_px:.2f}",
                    f"{item.peito_direita_ref_px:.2f}",
                    f"{item.peito_esquerda_inf_px:.2f}",
                    f"{item.peito_direita_inf_px:.2f}",
                    f"{item.esquerda_pct:.2f}",
                    item.esquerda_int,
                    f"{item.direita_pct:.2f}",
                    item.direita_int,
                    *[f"{item.roi_pcts[roi['name']]:.2f}" for roi in ROI_BANDS],
                    *[item.roi_ints[roi['name']] for roi in ROI_BANDS],
                    *[f"{item.roi_esquerda_pcts[roi['name']]:.2f}" for roi in ROI_BANDS],
                    *[item.roi_esquerda_ints[roi['name']] for roi in ROI_BANDS],
                    *[f"{item.roi_direita_pcts[roi['name']]:.2f}" for roi in ROI_BANDS],
                    *[item.roi_direita_ints[roi['name']] for roi in ROI_BANDS],
                ]
            )

    linhas = [
        "# Teste exploratorio de percentual de gordura",
        "",
        "Metodo atual:",
        "- segmentacao da carcaca por nucleo de tecido + expansao controlada para cobrir a peca inteira",
        "- gordura aparente estimada por brilho local, baixa cromaticidade e componente amarela",
        "- linha central calculada pelo meio entre as bordas esquerda/direita suavizadas da mascara",
        "- orientacao lateral por heuristica anatomica: `CARCACA_VIRADA` por carcaca fina + costela marcada; `CE/CD` por assimetria inferior",
        "- resultado ainda e sensivel a iluminacao, reflexo e membrana superficial",
        "",
        "Resumo:",
    ]
    for item in resultados:
        roi_resumo = ", ".join(f"{roi['name']}={item.roi_ints[roi['name']]}" for roi in ROI_BANDS)
        linhas.append(
            f"- `{item.nome}` -> total={item.gordura_pct:.2f}% | orientacao_exp={item.peito_orientacao} ({item.peito_score:+.1f}px) | esquerda={item.esquerda_int} | direita={item.direita_int} | modbus_ints: {roi_resumo}"
        )
    linhas.append("")
    linhas.append("ROIs configuraveis no topo do script:")
    linhas.append("- `ROI_BANDS` define as faixas horizontais em fracao da altura")
    linhas.append("- `CENTERLINE_*` define como a linha central amarela segue o formato da peca")
    linhas.append("- `PEITO_*` define as faixas anatomicas usadas para extrair features de orientacao")
    linhas.append("- `<roi>_int` no CSV e o valor inteiro pronto para Modbus")
    linhas.append("- `<roi>_esquerda_int` e `<roi>_direita_int` sao os inteiros por lado em cada ROI")
    linhas.append("- `ORIENTACAO_*` controla os thresholds da heuristica de `CARCACA_VIRADA` e do score lateral `CE/CD`")
    linhas.append("")
    linhas.append("Arquivos gerados por imagem:")
    if resultados and (output_dir / f"{Path(resultados[0].nome).stem}__original.jpg").exists():
        linhas.append("- `<nome>__original.jpg`")
        linhas.append("- `<nome>__mascara_carcaca.png`")
        linhas.append("- `<nome>__mascara_gordura.png`")
        linhas.append("- `<nome>__overlay_gordura.png`")
    linhas.append("- `<nome>__painel_resultados.png`")

    (output_dir / "README.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    inputs = resolver_inputs(args)

    output_dir.mkdir(parents=True, exist_ok=True)
    resultados: list[ResultadoImagem] = []
    for path in inputs:
        rgb, ycbcr, _ = carregar_arrays(path)
        y, cb, cr = [ycbcr[..., idx] for idx in range(3)]
        carcaca = segmentar_carcaca(rgb, y, cb, cr)
        gordura = segmentar_gordura(rgb, y, cb, cr, carcaca)
        center_x, valid_rows = calcular_linha_central(carcaca)
        carcaca_esquerda, carcaca_direita = dividir_lados(carcaca, center_x)
        orientacao = calcular_orientacao_carcaca(carcaca, center_x, y, cb, cr)
        gordura_esquerda = gordura & carcaca_esquerda
        gordura_direita = gordura & carcaca_direita
        _, _, esquerda_pct, esquerda_int = calcular_percentual_regiao(carcaca_esquerda, gordura_esquerda)
        _, _, direita_pct, direita_int = calcular_percentual_regiao(carcaca_direita, gordura_direita)
        roi_resultados = calcular_resultados_rois(
            carcaca,
            gordura,
            carcaca_esquerda,
            carcaca_direita,
            gordura_esquerda,
            gordura_direita,
        )
        resultados.append(
            salvar_resultados(
                path,
                rgb,
                carcaca,
                gordura,
                roi_resultados,
                center_x,
                valid_rows,
                esquerda_pct,
                esquerda_int,
                direita_pct,
                direita_int,
                orientacao,
                output_dir,
                args.only_panel,
            )
        )
    salvar_resumos(resultados, output_dir)


if __name__ == "__main__":
    main()
