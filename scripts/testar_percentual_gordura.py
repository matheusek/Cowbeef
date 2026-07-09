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
ORIENTACAO_CV_WIDTH_MAX = 0.31
ORIENTACAO_CV_TEXTURE_MIN = 2.6
ORIENTACAO_CV_WHITE_BONE_MAX = 0.50
ORIENTACAO_SIDE_LOW_ASYM_WEIGHT = 1.6
ORIENTACAO_SIDE_TIP_SHIFT_WEIGHT = 0.7
ORIENTACAO_SIDE_MEAN_ASYM_WEIGHT = 0.35
ORIENTACAO_LABEL_TO_DISPLAY = {
    "CE": "CARCACA ESQUERDA",
    "CD": "CARCACA DIREITA",
    "CARCACA_VIRADA": "CARCACA VIRADA",
}
ORIENTACAO_DISPLAY_TO_SIGLA = {
    "CARCACA ESQUERDA": "CE",
    "CARCACA DIREITA": "CD",
    "CARCACA VIRADA": "CV",
}
ORIENTACAO_SIGLA_TO_INT = {
    "CE": 1,
    "CD": 2,
    "CV": 3,
}
ORIENTACAO_MODEL_PATH = Path("models/prima_orientacao_grabcut_crop_logreg_runtime.npz")
_ORIENTACAO_MODEL_BUNDLE = None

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
CARCACA_DOWNSAMPLE = 4
RIGHT_ARTIFACT_TISSUE_THRESHOLD = 12.0
RIGHT_ARTIFACT_DISTANCE = 22.0
ORIENTACAO_RIB_EROSION_ITERATIONS = 8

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
FAT_MIN_COMPONENT_AREA = 24
FAT_CLOSE_ITERATIONS = 1
FAT_SCORE_LAB_L_WEIGHT = 0.30
FAT_SCORE_Y_WEIGHT = 0.26
FAT_SCORE_HSV_V_WEIGHT = 0.18
FAT_SCORE_HLS_L_WEIGHT = 0.12
FAT_SCORE_CHROMA_WEIGHT = 0.08
FAT_SCORE_RED_WEIGHT = 0.04
FAT_SCORE_LOCAL_WEIGHT = 0.01
FAT_SCORE_SAT_WEIGHT = 0.01
FAT_SCORE_CHROMA_SCALE = 80.0
FAT_SCORE_REDELTA_SCALE = 24.0
FAT_SCORE_LOCAL_SHIFT = 18.0
FAT_SCORE_LOCAL_SCALE = 36.0
FAT_SCORE_SAT_SCALE = 0.55
FAT_SCORE_SEED_QUANTILE = 0.80
FAT_SCORE_SUPPORT_QUANTILE = 0.70
FAT_SCORE_MIN_SEED_QUANTILE = 0.74
FAT_RED_MEAT_REDELTA_MIN = 14.0
FAT_RED_MEAT_RG_MIN = 24.0
FAT_RED_MEAT_GB_MAX = 14.0
FAT_RED_MEAT_SAT_MIN = 0.22
FAT_RED_MEAT_Y_MAX = 150.0
FAT_BEIGE_RESCUE_Y_MIN = 114.0
FAT_BEIGE_RESCUE_CHROMA_MAX = 80.0
FAT_BEIGE_RESCUE_REDELTA_MAX = 14.0
FAT_BEIGE_RESCUE_SAT_MAX = 0.42
FAT_BEIGE_RESCUE_DILATION = 4
FAT_YELLOW_RESCUE_LAB_B_QUANTILE = 0.60
FAT_YELLOW_RESCUE_LAB_L_QUANTILE = 0.50
FAT_YELLOW_RESCUE_Y_QUANTILE = 0.50
FAT_YELLOW_RESCUE_HSV_V_QUANTILE = 0.50
FAT_YELLOW_RESCUE_HLS_L_QUANTILE = 0.50
FAT_YELLOW_RESCUE_SAT_MAX = 0.60
FAT_YELLOW_RESCUE_REDELTA_MAX = 20.0
FAT_YELLOW_RESCUE_LOCAL_MIN = -14.0
FAT_YELLOW_RESCUE_DILATION = 10
FAT_YELLOW_RESCUE_MIN_COMPONENT_AREA = 72
FAT_MULTI_RESCUE_Y_QUANTILE = 0.56
FAT_MULTI_RESCUE_HSV_V_QUANTILE = 0.56
FAT_MULTI_RESCUE_HLS_L_QUANTILE = 0.56
FAT_MULTI_RESCUE_LAB_L_QUANTILE = 0.54
FAT_MULTI_RESCUE_LAB_B_QUANTILE = 0.58
FAT_MULTI_RESCUE_CHROMA_QUANTILE = 0.62
FAT_MULTI_RESCUE_SAT_QUANTILE = 0.58
FAT_MULTI_RESCUE_REDELTA_QUANTILE = 0.82
FAT_MULTI_RESCUE_MIN_COMPONENT_AREA = 72
FAT_DIFFUSE_RESCUE_Y_QUANTILE = 0.30
FAT_DIFFUSE_RESCUE_HSV_V_QUANTILE = 0.30
FAT_DIFFUSE_RESCUE_HLS_L_QUANTILE = 0.30
FAT_DIFFUSE_RESCUE_LAB_L_QUANTILE = 0.28
FAT_DIFFUSE_RESCUE_LAB_B_QUANTILE = 0.35
FAT_DIFFUSE_RESCUE_CHROMA_QUANTILE = 0.88
FAT_DIFFUSE_RESCUE_SAT_QUANTILE = 0.82
FAT_DIFFUSE_RESCUE_REDELTA_QUANTILE = 0.93
FAT_DIFFUSE_RESCUE_LOCAL_MIN = -26.0
FAT_DIFFUSE_RESCUE_SEED_DILATION = 8
FAT_DIFFUSE_RESCUE_MIN_COMPONENT_AREA = 64
FAT_TONAL_SUPPORT_LAB_B_QUANTILE = 0.15
FAT_TONAL_SUPPORT_Y_QUANTILE = 0.08
FAT_TONAL_SUPPORT_LAB_L_QUANTILE = 0.08
FAT_TONAL_SUPPORT_HSV_V_QUANTILE = 0.08
FAT_TONAL_SUPPORT_HLS_L_QUANTILE = 0.08
FAT_TONAL_SUPPORT_CHROMA_QUANTILE = 0.98
FAT_TONAL_SUPPORT_SAT_QUANTILE = 0.95
FAT_TONAL_SUPPORT_REDELTA_QUANTILE = 0.97
FAT_TONAL_SUPPORT_MIN_COMPONENT_AREA = 32
FAT_BLOWN_WHITE_Y_QUANTILE = 0.94
FAT_BLOWN_WHITE_LAB_L_QUANTILE = 0.92
FAT_BLOWN_WHITE_CHROMA_QUANTILE = 0.90
FAT_WARM_TONAL_LAB_B_QUANTILE = 0.34
FAT_WARM_TONAL_GB_QUANTILE = 0.32
FAT_WARM_TONAL_MIN_COMPONENT_AREA = 40
FAT_AGGRESSIVE_SUPPORT_Y_QUANTILE = 0.08
FAT_AGGRESSIVE_WARM_LAB_B_QUANTILE = 0.14
FAT_AGGRESSIVE_WARM_GB_QUANTILE = 0.20
FAT_AGGRESSIVE_WHITE_Y_QUANTILE = 0.60
FAT_AGGRESSIVE_WHITE_CHROMA_QUANTILE = 0.90
FAT_AGGRESSIVE_SAT_QUANTILE = 0.94
FAT_AGGRESSIVE_REDELTA_QUANTILE = 0.92
FAT_AGGRESSIVE_MIN_COMPONENT_AREA = 32
FAT_SOFT_RESCUE_Y_MIN = 112.0
FAT_SOFT_RESCUE_CHROMA_MAX = 78.0
FAT_SOFT_RESCUE_REDELTA_MAX = 14.0
FAT_SOFT_RESCUE_SAT_MAX = 0.42
FAT_SOFT_RESCUE_LOCAL_MIN = -2.0
FAT_SOFT_RESCUE_DILATION = 4
FAT_RELATIVE_WARM_WEIGHT = 0.46
FAT_RELATIVE_BRIGHT_WEIGHT = 0.24
FAT_RELATIVE_RED_WEIGHT = 0.18
FAT_RELATIVE_SAT_WEIGHT = 0.06
FAT_RELATIVE_CHROMA_WEIGHT = 0.06
FAT_RELATIVE_SCORE_QUANTILE = 0.54
FAT_RELATIVE_WARM_LAB_B_QUANTILE = 0.42
FAT_RELATIVE_WARM_GB_QUANTILE = 0.34
FAT_RELATIVE_WHITE_Y_QUANTILE = 0.78
FAT_RELATIVE_WHITE_LAB_L_QUANTILE = 0.74
FAT_RELATIVE_WHITE_CHROMA_QUANTILE = 0.92
FAT_RELATIVE_RED_REDELTA_QUANTILE = 0.68
FAT_RELATIVE_RED_RG_QUANTILE = 0.68
FAT_RELATIVE_RED_SAT_QUANTILE = 0.50
FAT_RELATIVE_DARK_Y_QUANTILE = 0.05
FAT_RELATIVE_DARK_LAB_L_QUANTILE = 0.05
FAT_RELATIVE_MAX_REDELTA_QUANTILE = 0.90
FAT_RELATIVE_MAX_SAT_QUANTILE = 0.96
FAT_RELATIVE_MIN_COMPONENT_AREA = 18
FAT_RELATIVE_WARM_CORE_LAB_B_QUANTILE = 0.44
FAT_RELATIVE_WARM_CORE_GB_QUANTILE = 0.30
FAT_RELATIVE_WARM_SUPPORT_LAB_B_QUANTILE = 0.31
FAT_RELATIVE_WARM_SUPPORT_GB_QUANTILE = 0.19
FAT_RELATIVE_SUPPORT_SCORE_QUANTILE = 0.37
FAT_RELATIVE_SUPPORT_Y_QUANTILE = 0.21
FAT_RELATIVE_SUPPORT_LAB_L_QUANTILE = 0.19
FAT_RELATIVE_SUPPORT_REDELTA_QUANTILE = 0.89
FAT_RELATIVE_SUPPORT_SAT_QUANTILE = 0.89
FAT_RELATIVE_WARM_VETO_OVERRIDE_QUANTILE = 0.76
FAT_RELATIVE_GROW_STEPS = 3
FAT_RELATIVE_WARM_CORE_CHROMA_QUANTILE = 0.90
FAT_RELATIVE_WARM_SUPPORT_CHROMA_QUANTILE = 0.86
FAT_RELATIVE_RED_BLOCK_SCORE_QUANTILE = 0.75
FAT_RELATIVE_RED_BLOCK_WARM_MAX_QUANTILE = 0.60
FAT_RELATIVE_RED_BLOCK_LAB_B_MAX_QUANTILE = 0.58
FAT_RELATIVE_RED_BLOCK_BRIGHT_MAX = 0.92
FAT_RELATIVE_RED_BLOCK_DILATION = 1
FAT_RELATIVE_RED_DENSE_SCORE_QUANTILE = 0.68
FAT_RELATIVE_RED_DENSE_WARM_MAX_QUANTILE = 0.66
FAT_RELATIVE_RED_DENSE_BRIGHT_MAX_QUANTILE = 0.70
FAT_RELATIVE_RED_DENSE_CHROMA_MIN_QUANTILE = 0.52
FAT_RELATIVE_WARM_NEAR_WARM_QUANTILE = 0.42
FAT_RELATIVE_WARM_NEAR_BRIGHT_QUANTILE = 0.28
FAT_RELATIVE_WARM_NEAR_SAT_QUANTILE = 0.80
FAT_RELATIVE_WARM_NEAR_RED_QUANTILE = 0.78
FAT_RELATIVE_WARM_NEAR_DILATION = 4
FAT_RELATIVE_PALE_NEAR_Y_QUANTILE = 0.38
FAT_RELATIVE_PALE_NEAR_BRIGHT_QUANTILE = 0.30
FAT_RELATIVE_PALE_NEAR_CHROMA_QUANTILE = 0.84
FAT_RELATIVE_PALE_NEAR_RED_QUANTILE = 0.84
FAT_RELATIVE_PALE_NEAR_SAT_QUANTILE = 0.86
FAT_RELATIVE_PALE_NEAR_WARM_MIN_QUANTILE = 0.12
FAT_RELATIVE_PALE_NEAR_DILATION = 18
FAT_RELATIVE_PALE_NEAR_MIN_COMPONENT_AREA = 36
FAT_RELATIVE_TOP_SURFACE_MAX_DEPTH = 0.11
FAT_RELATIVE_TOP_SURFACE_INNER_DEPTH = 0.18
FAT_RELATIVE_TOP_SURFACE_TOP_FRAC = 0.28
FAT_RELATIVE_TOP_SURFACE_WARM_MAX_QUANTILE = 0.58
FAT_RELATIVE_TOP_SURFACE_SCORE_MAX_QUANTILE = 0.62
FAT_RELATIVE_TOP_SURFACE_REF_DILATION = 6
FAT_RELATIVE_MID_SURFACE_DEPTH_MAX = 0.16
FAT_RELATIVE_MID_SURFACE_TOP_FRAC = 0.22
FAT_RELATIVE_MID_SURFACE_BOTTOM_FRAC = 0.62
FAT_RELATIVE_MID_SURFACE_MIN_COMPONENT = 2000
FAT_RELATIVE_MID_SURFACE_RED_MIN = 0.88
FAT_RELATIVE_MID_SURFACE_BRIGHT_MIN = 0.74
FAT_RELATIVE_MID_SURFACE_YSTD_MAX = 13.2
FAT_RELATIVE_MID_SURFACE_YGRAD_MAX = 39.5
FAT_RELATIVE_MID_SURFACE_PALE_CHROMA_QUANTILE = 0.88
FAT_RELATIVE_MID_SURFACE_PALE_SAT_QUANTILE = 0.90
FAT_RELATIVE_MID_SURFACE_PALE_WARM_MIN_QUANTILE = 0.10
ENABLE_CARCACA_REFINO_LEVE = False
CARCACA_REFINO_LEVE_AREA_MAX = 0.58
CARCACA_REFINO_DORSO_TOP_FRAC = 0.08
CARCACA_REFINO_DORSO_BOTTOM_FRAC = 0.48
CARCACA_REFINO_LEFT_MARGIN_TOP = 10.0
CARCACA_REFINO_LEFT_MARGIN_MID = 18.0
CARCACA_REFINO_RIGHT_MARGIN_TOP = 14.0
CARCACA_REFINO_RIGHT_MARGIN_MID = 22.0
CARCACA_REFINO_ROI_PAD_Y = 16
CARCACA_REFINO_ROI_PAD_X = 10
CARCACA_REFINO_INNER_EROSION = 12
CARCACA_REFINO_AREA_GAIN_MAX = 1.10
GRABCUT_CROP_OVER_AREA_MAX = 0.58
GRABCUT_CROP_OVER_LEFT_TOUCH_MIN = 0.18
GRABCUT_CROP_OVER_WIDTH_MIN = 0.82
GRABCUT_CROP_OVER_SCORE_TOL = 0.55
GRABCUT_CROP_ALT_SEED = 4


def rgb_to_lab_l_b(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rgb_norm = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    rgb_linear = np.where(
        rgb_norm <= 0.04045,
        rgb_norm / 12.92,
        ((rgb_norm + 0.055) / 1.055) ** 2.4,
    )
    x = (
        (0.4124564 * rgb_linear[..., 0])
        + (0.3575761 * rgb_linear[..., 1])
        + (0.1804375 * rgb_linear[..., 2])
    ) / 0.95047
    y_xyz = (
        (0.2126729 * rgb_linear[..., 0])
        + (0.7151522 * rgb_linear[..., 1])
        + (0.0721750 * rgb_linear[..., 2])
    )
    z = (
        (0.0193339 * rgb_linear[..., 0])
        + (0.1191920 * rgb_linear[..., 1])
        + (0.9503041 * rgb_linear[..., 2])
    ) / 1.08883
    epsilon = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def f(channel: np.ndarray) -> np.ndarray:
        return np.where(channel > epsilon, np.cbrt(channel), ((kappa * channel) + 16.0) / 116.0)

    fy = f(y_xyz)
    fz = f(z)
    lab_l = ((116.0 * fy) - 16.0).astype(np.float32)
    lab_b = (200.0 * (fy - fz)).astype(np.float32)
    return lab_l, lab_b
CARCACA_RECALL_MIN_Y = 58.0
CARCACA_RECALL_WARM_MIN = -24.0
CARCACA_RECALL_PROPAGATE_MIN_Y = 54.0
CARCACA_RECALL_PROPAGATE_WARM_MIN = -32.0
CARCACA_RECALL_PROPAGATE_BRIGHT_Y_MIN = 92.0
CARCACA_RECALL_PROPAGATE_BRIGHT_DELTA_MIN = -3.0
CARCACA_RECALL_PROPAGATE_LOCAL_SIZE = 25
CARCACA_RECALL_PROPAGATE_ITERATIONS = 8
CARCACA_ROI_RECOVER_ITERATIONS = 10
CARCACA_ROI_RECOVER_MIN_ROW_PIXELS = 8
CARCACA_FAST_TISSUE_WARM_MIN = -6.0
CARCACA_FAST_TISSUE_Y_MIN = 55.0
CARCACA_FAST_BROAD_WARM_MIN = -18.0
CARCACA_FAST_BROAD_Y_MIN = 52.0
CARCACA_FAST_BROAD_BRIGHT_Y_MIN = 88.0
CARCACA_FAST_BROAD_BRIGHT_WARM_MIN = -28.0
CARCACA_FAST_FALLBACK_TISSUE_WARM_MIN = -10.0
CARCACA_FAST_FALLBACK_BROAD_WARM_MIN = -24.0
CARCACA_FAST_FALLBACK_BROAD_BRIGHT_WARM_MIN = -34.0
CARCACA_FAST_FALLBACK_RIGHT_MARGIN_TOP = 7.0
CARCACA_FAST_FALLBACK_RIGHT_MARGIN_BOTTOM = 11.0
CARCACA_FAST_FALLBACK_ROI_ITERS = 6
CARCACA_FAST_FALLBACK_CENTRAL_LEFT_FRAC = 0.05
CARCACA_FAST_FALLBACK_CENTRAL_RIGHT_FRAC = 0.95
CARCACA_FAST_MIN_WIDTH_NORM = 0.16
CARCACA_FAST_MIN_BBOX_WIDTH = 90
CARCACA_BG_EDGE_FRAC = 0.06
CARCACA_BG_MIN_Y = 40.0
CARCACA_BG_Y_DELTA_MIN = 10.0
CARCACA_BG_WARM_DELTA_MIN = 6.0
CARCACA_BG_CENTER_SIGMA = 1.2
CARCACA_BG_WINDOW_HALF_FRAC = 0.42
CARCACA_BG_WINDOW_HALF_MIN = 24.0
CARCACA_LATERAL_EDGE_FRAC = 0.08
CARCACA_LATERAL_CENTER_LEFT_FRAC = 0.12
CARCACA_LATERAL_CENTER_RIGHT_FRAC = 0.82
CARCACA_LATERAL_DETECT_LEFT_Y_MAX = 80.0
CARCACA_LATERAL_DETECT_CENTER_Y_MAX = 110.0
CARCACA_LATERAL_DETECT_RIGHT_Y_MAX = 140.0
CARCACA_LATERAL_DETECT_LEFT_TO_CENTER_Y_MIN = 8.0
CARCACA_LATERAL_DETECT_CENTER_TO_RIGHT_Y_MIN = 8.0
CARCACA_LATERAL_DETECT_LEFT_TO_RIGHT_Y_MIN = 25.0
CARCACA_LATERAL_SEED_Y_DELTA_MIN = 20.0
CARCACA_LATERAL_SEED_RIGHT_GAP_MIN = 10.0
CARCACA_LATERAL_CAND_Y_DELTA_MIN = 13.0
CARCACA_LATERAL_CAND_RIGHT_GAP_MIN = 5.0
CARCACA_LATERAL_RELAX_Y_DELTA_MIN = 10.0
CARCACA_LATERAL_RELAX_RIGHT_GAP_MIN = 3.0
CARCACA_LATERAL_SMOOTH_SIGMA = 3.0
CARCACA_LATERAL_RIGHT_STRIPE_SEED_FRAC = 0.94
CARCACA_LATERAL_RIGHT_STRIPE_DIST_MAX = 20.0
CARCACA_LATERAL_RIGHT_LIMIT_MARGIN = 3.0
CARCACA_LATERAL_SILHOUETTE_MEDIAN_SIZE = 31
CARCACA_LATERAL_SILHOUETTE_SIGMA = 5.0
CARCACA_LATERAL_MIN_AREA = 70000
CARCACA_LATERAL_DOWNSAMPLE = 2
CARCACA_LATERAL_MAIN_SEED_WARM_DELTA = 8.0
CARCACA_LATERAL_MAIN_SEED_Y_DELTA = 18.0
CARCACA_LATERAL_MAIN_SEED_Y_DELTA_BRIGHT = 28.0
CARCACA_LATERAL_BROAD_WARM_DELTA = 3.0
CARCACA_LATERAL_BROAD_Y_DELTA = 10.0
CARCACA_LATERAL_BROAD_Y_DELTA_BRIGHT = 18.0
CARCACA_LATERAL_LOWER_SEED_TOP_FRAC = 0.42
CARCACA_LATERAL_LOWER_SEED_MIN_AREA = 18
CARCACA_LATERAL_SCORE_WARM_WEIGHT = 0.35
CARCACA_LATERAL_REG_LEFT_PERCENTILE = 72.0
CARCACA_LATERAL_REG_RIGHT_PERCENTILE = 28.0
CARCACA_LATERAL_REG_WIDTH_PERCENTILE = 40.0
CARCACA_LATERAL_REG_WIDTH_MARGIN = 8.0
CARCACA_LATERAL_REG_MIN_WIDTH = 22.0
GRABCUT_CROP_DOWNSAMPLE = 8
GRABCUT_CROP_MARGIN_X = 24
GRABCUT_CROP_MARGIN_Y = 14
GRABCUT_CROP_RECT_X_FRAC = 0.02
GRABCUT_CROP_RECT_Y_FRAC = 0.01
GRABCUT_CROP_RECT_W_FRAC = 0.96
GRABCUT_CROP_RECT_H_FRAC = 0.98
GRABCUT_CROP_RETRY_AREA_MIN = 12000
GRABCUT_CROP_PAD_X = 12
GRABCUT_CROP_FAIL_EXPAND_LEFT_FRAC = 0.16
GRABCUT_CROP_FAIL_EXPAND_RIGHT_FRAC = 0.08
GRABCUT_CROP_FAIL_BRIGHT_COL_Q = 0.88
GRABCUT_CROP_FAIL_BRIGHT_COL_START_FRAC = 0.68
GRABCUT_CROP_TINY_AREA_MIN = 5000
GRABCUT_CROP_SEED_ITERATIONS = 1
GRABCUT_CROP_RETRY_ITERATIONS = 1
GRABCUT_CROP_AREA_GUARD_MIN_RATIO = 0.22
GRABCUT_CROP_AREA_GUARD_MIN_HEIGHT = 0.74
GRABCUT_CROP_AREA_GUARD_MIN_BOTTOM = 0.82
GRABCUT_CROP_AREA_GUARD_TO_HEURISTIC_MIN = 0.65
GRABCUT_CROP_BOTTOM_CLAMP_START_FRAC = 0.80
GRABCUT_CROP_BOTTOM_CLAMP_REF_FRAC = 0.18
GRABCUT_CROP_BOTTOM_CLAMP_ROW_GAIN_MAX = 1.16
GRABCUT_CROP_BOTTOM_CLAMP_LEFT_MARGIN = 8.0
GRABCUT_CROP_BOTTOM_CLAMP_RIGHT_MARGIN = 10.0
GRABCUT_CROP_BOTTOM_CLAMP_MIN_KEEP = 0.92
GRABCUT_CROP_MID_CLAMP_TOP_FRAC = 0.32
GRABCUT_CROP_MID_CLAMP_BOTTOM_FRAC = 0.74
GRABCUT_CROP_MID_CLAMP_MEDIAN_SIZE = 17
GRABCUT_CROP_MID_CLAMP_SIGMA = 2.0
GRABCUT_CROP_MID_CLAMP_LEFT_MARGIN = 3.0
GRABCUT_CROP_MID_CLAMP_RIGHT_MARGIN = 3.0
GRABCUT_CROP_MID_CLAMP_MIN_KEEP = 0.95
GRABCUT_CROP_STRIP_EDGE_ZONE_FRAC = 0.22
GRABCUT_CROP_STRIP_MIN_WIDTH_FRAC = 0.015
GRABCUT_CROP_STRIP_MAX_WIDTH_FRAC = 0.08
GRABCUT_CROP_STRIP_Y_MIN = 96.0
GRABCUT_CROP_STRIP_STD_MAX = 42.0
GRABCUT_CROP_STRIP_GRAD_MAX = 28.0
GRABCUT_CROP_STRIP_CORNER_HEIGHT_FRAC = 0.12
GRABCUT_CROP_STRIP_SCAN_WIDTH_FRAC = 0.15
GRABCUT_CROP_STRIP_OFFSET_FRAC = 0.01
GRABCUT_CROP_STRIP_OFFSET_MIN_PX = 4
GRABCUT_CROP_ROI_JOIN_PAD_ROWS = 24
GRABCUT_CROP_DUALPASS_TRIGGER_AREA = 0.32
GRABCUT_CROP_DUALPASS_TRIGGER_HEIGHT = 0.80
GRABCUT_CROP_DUALPASS_PAD_X_FRAC = 0.06
GRABCUT_CROP_DUALPASS_PAD_Y_FRAC = 0.03
GRABCUT_CROP_BGMODEL_EDGE_FRAC = 0.07
GRABCUT_CROP_BGMODEL_CENTRAL_X0_FRAC = 0.10
GRABCUT_CROP_BGMODEL_CENTRAL_X1_FRAC = 0.88
GRABCUT_CROP_BGMODEL_Y_DELTA = 9.0
GRABCUT_CROP_BGMODEL_WARM_DELTA = 2.0
GRABCUT_CROP_BGMODEL_STD_MIN = 2.0
GRABCUT_CROP_BGMODEL_MIN_Y = 52.0
GRABCUT_CROP_BGMODEL_LEFT_RIGHT_EXTRA_Y = 5.0
GRABCUT_CROP_BGMODEL_LEFT_RIGHT_EXTRA_WARM = 5.0
GRABCUT_CROP_BGMODEL_SIL_MEDIAN = 15
GRABCUT_CROP_BGMODEL_SIL_SIGMA = 2.5
GRABCUT_CROP_BGMODEL_TOP_KEEP_FRAC = 0.06
GRABCUT_CROP_BGMODEL_ENVELOPE_ITER = 18
GRABCUT_CROP_BGMODEL_MIN_AREA_KEEP_RATIO = 0.72
GRABCUT_CROP_BGMODEL_MAX_AREA_KEEP_RATIO = 1.02
GRABCUT_CROP_BGMODEL_FULLRES_ITER = 3
GRABCUT_CROP_BGMODEL_PRECUT_LEFT_FRAC = 0.08
GRABCUT_CROP_BGMODEL_PRECUT_RIGHT_FRAC = 0.08
GRABCUT_CROP_BGMODEL_BELLY_TOP_FRAC = 0.52
GRABCUT_CROP_BGMODEL_BELLY_BOTTOM_FRAC = 0.98
GRABCUT_CROP_BGMODEL_BELLY_PROPAGATE_ITER = 10
CARCACA_CONTOUR_MEDIAN_SIZE = 9
CARCACA_CONTOUR_SIGMA = 2.0
CARCACA_CONTOUR_SHRINK_PX = 4.0
CARCACA_CONTOUR_EXPAND_PX = 7.0
FAT_CORE_Y_MIN = 122.0
FAT_CORE_MAX_CHROMA_L1 = 17.0
FAT_CORE_DELTA_MIN = 5.0
FAT_WHITE_CORE_Y_MIN = 134.0
FAT_WHITE_CORE_MAX_CHROMA_L1 = 13.0
FAT_RELAXED_Y_MIN = 122.0
FAT_RELAXED_MAX_CHROMA_L1 = 16.0
FAT_RELAXED_DELTA_MIN = 4.0
FAT_RELAXED_YELLOW_MIN = -3.0
FAT_DARK_BLOCK_Y_MAX = 100.0
FAT_RED_MEAT_CBCR_DELTA_MIN = 8.0
FAT_RED_MEAT_Y_MAX = 150.0
FAT_LOCAL_MEAN_SIZE = 31
FAT_GROW_ITERATIONS = 1
FAT_MIN_COMPONENT_AREA_FAST = 40
FAT_INNER_SEED_FRAC = 0.15
FAT_OPACO_INNER_DEPTH_FRAC = 0.14
FAT_OPACO_CORE_Y_MIN = 98.0
FAT_OPACO_CORE_MAX_CHROMA_L1 = 36.0
FAT_OPACO_CORE_RED_MAX = 20.0
FAT_OPACO_COVER_Y_MIN = 94.0
FAT_OPACO_COVER_MAX_CHROMA_L1 = 40.0
FAT_OPACO_COVER_RED_MAX = 30.0
FAT_OPACO_BORDER_Y_MIN = 112.0
FAT_OPACO_BORDER_MAX_CHROMA_L1 = 28.0
FAT_OPACO_BORDER_RED_MAX = 18.0
FAT_OPACO_GROW_ITERATIONS = 1


# Resultados por imagem e por ROI.
@dataclass
class ResultadoImagem:
    nome: str
    carcaca_px: int
    gordura_px: int
    gordura_pct: float
    classe_num: int
    classe_texto: str
    score_gordura: float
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
class ResultadoClassificacao:
    classe_num: int = 0
    classe_texto: str = ""
    score_gordura: float = 0.0
    score_final: float = 0.0
    dados_inconsistentes: bool = False
    desvio_roi: float = 0.0
    assimetria_lateral: float = 0.0
    roi_1_norm: float = 0.0
    roi_2_norm: float = 0.0
    roi_3_norm: float = 0.0
    roi_4_norm: float = 0.0


@dataclass
class ParametrosClassificacao:
    peso_r1: float = 0.35
    peso_r2: float = 0.25
    peso_r3: float = 0.25
    peso_r4: float = 0.15
    peso_lado_prioritario: float = 0.70
    peso_lado_secundario: float = 0.30
    fator_penal_desvio: float = 0.35
    fator_penal_assim: float = 0.20
    limiar_incons_total_roi: float = 20.0
    limiar_incons_lados: float = 20.0
    limiar_assim_extrema: float = 70.0
    lim_ausente_total: float = 2.0
    lim_ausente_roi: float = 3.0
    lim_escassa: float = 6.0
    lim_escassa_mais: float = 10.0
    lim_mediana: float = 18.0
    lim_uniforme: float = 26.0
    lim_desvio_baixo: float = 4.0
    lim_desvio_alto: float = 10.0
    lim_assim_uniforme: float = 15.0
    lim_excessiva_roi: float = 35.0
    lim_excessiva_tot: float = 26.0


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


def load_orientacao_model():
    global _ORIENTACAO_MODEL_BUNDLE
    if _ORIENTACAO_MODEL_BUNDLE is not None:
        return _ORIENTACAO_MODEL_BUNDLE
    if not ORIENTACAO_MODEL_PATH.exists():
        _ORIENTACAO_MODEL_BUNDLE = False
        return None
    try:
        data = np.load(ORIENTACAO_MODEL_PATH, allow_pickle=False)
        _ORIENTACAO_MODEL_BUNDLE = {
            "classes": data["classes"].astype(str),
            "mean": data["mean"].astype(np.float32),
            "scale": np.where(data["scale"].astype(np.float32) == 0.0, 1.0, data["scale"].astype(np.float32)),
            "coef": data["coef"].astype(np.float32),
            "intercept": data["intercept"].astype(np.float32),
        }
    except Exception:
        _ORIENTACAO_MODEL_BUNDLE = False
        return None
    return _ORIENTACAO_MODEL_BUNDLE


def vectorizar_features_orientacao(features: FeaturesOrientacao) -> np.ndarray:
    row = [
        features.score,
        features.tip_shift,
        features.chest_shift,
        features.low_asym,
        features.mean_asym,
        features.median_width_norm,
        features.white_bone_ratio,
        features.horiz_texture,
    ]
    row.extend(features.profile)
    return np.asarray(row, dtype=np.float32)


def predict_orientacao_model(model_bundle, features: FeaturesOrientacao) -> str:
    x = vectorizar_features_orientacao(features)
    x_norm = (x - model_bundle["mean"]) / model_bundle["scale"]
    scores = (model_bundle["coef"] @ x_norm) + model_bundle["intercept"]
    return str(model_bundle["classes"][int(np.argmax(scores))]).upper()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="*", help="Lista de imagens para processar")
    parser.add_argument("--input-list", dest="input_list", help="Arquivo texto com uma imagem por linha")
    parser.add_argument("--output-dir", dest="output_dir", default=str(OUTPUT_DIR), help="Pasta de saida")
    parser.add_argument("--only-overlay", dest="only_overlay", action="store_true", help="Salva apenas a imagem overlay_gordura por entrada")
    parser.add_argument("--sample-random", dest="sample_random", type=int, default=DEFAULT_RANDOM_SAMPLE_SIZE, help="Quantidade de imagens aleatorias para usar quando nenhuma entrada explicita for passada")
    parser.add_argument("--sample-seed", dest="sample_seed", type=int, default=DEFAULT_RANDOM_SAMPLE_SEED, help="Seed da amostragem aleatoria padrao")
    parser.add_argument(
        "--carcaca-metodo",
        dest="carcaca_metodo",
        choices=(
            "heuristica",
            "grabcut",
            "grabcut_crop",
            "grabcut_crop_refino_leve",
            "grabcut_crop_area_min",
            "grabcut_crop_bottom_clamp",
            "grabcut_crop_mid_lateral_clamp",
            "grabcut_crop_strip_cut",
            "grabcut_crop_bgmodel_silhueta",
            "grabcut_crop_bgmodel_grabcut_fullres",
            "grabcut_crop_roi_join",
            "grabcut_crop_dualpass",
            "grabcut_crop_top_bottom_refino",
            "ambos",
        ),
        default="grabcut_crop",
        help="Metodo de segmentacao da carcaca para comparar offline",
    )
    parser.add_argument(
        "--gordura-metodo",
        dest="gordura_metodo",
        choices=("runtime", "relative_warm"),
        default="runtime",
        help="Metodo experimental de segmentacao da gordura usado apenas no script offline",
    )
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
    indices = np.arange(1, total + 1)
    centros = np.asarray(ndi.center_of_mass(mask, labels, indices), dtype=np.float32)
    areas = np.asarray(ndi.sum(mask, labels, indices), dtype=np.float32)
    if centros.ndim != 2 or centros.shape[0] == 0:
        return mask
    h, w = mask.shape
    cx = w / 2.0
    cy = h / 2.0
    scores = (np.abs(centros[:, 1] - cx) * 1.5) + (np.abs(centros[:, 0] - cy) * 0.05) - (areas * 0.001)
    best_label = int(indices[int(np.argmin(scores))])
    return labels == best_label


def componente_banda(mask: np.ndarray, top: int, bottom: int) -> np.ndarray:
    if top >= bottom:
        return np.zeros_like(mask, dtype=bool)
    submask = np.zeros_like(mask, dtype=bool)
    submask[top:bottom, :] = mask[top:bottom, :]
    return componente_central(submask)


def filtrar_componentes(mask: np.ndarray, min_area: int) -> np.ndarray:
    labels, total = ndi.label(mask)
    if total == 0:
        return mask
    tamanhos = ndi.sum(mask, labels, range(1, total + 1))
    keep = np.zeros(total + 1, dtype=bool)
    keep[1:] = np.asarray(tamanhos) >= float(min_area)
    return keep[labels]


def quantile_clip(channel: np.ndarray, mask: np.ndarray, q: float) -> float:
    valores = channel[mask]
    if valores.size == 0:
        return 0.0
    return float(np.quantile(valores, q))


def robust_norm_in_mask(channel: np.ndarray, mask: np.ndarray, low_q: float = 0.05, high_q: float = 0.95) -> np.ndarray:
    valores = channel[mask]
    if valores.size == 0:
        return np.zeros_like(channel, dtype=np.float32)
    low = float(np.quantile(valores, low_q))
    high = float(np.quantile(valores, high_q))
    if high <= low:
        high = low + 1.0
    return np.clip((channel - low) / (high - low), 0.0, 1.0).astype(np.float32)


def componentes_que_tocam_referencia(mask: np.ndarray, referencia: np.ndarray, dilation: int) -> np.ndarray:
    labels, total = ndi.label(mask)
    if total == 0:
        return np.zeros_like(mask, dtype=bool)
    ref = ndi.binary_dilation(referencia, iterations=max(1, dilation))
    touched = np.unique(labels[ref & (labels > 0)])
    if touched.size == 0:
        return np.zeros_like(mask, dtype=bool)
    keep = np.zeros(total + 1, dtype=bool)
    keep[touched] = True
    return keep[labels]


def calcular_profundidade_borda_carcaca(carcaca: np.ndarray) -> np.ndarray:
    h, w = carcaca.shape
    left = np.argmax(carcaca, axis=1).astype(np.int32)
    right = (w - 1 - np.argmax(carcaca[:, ::-1], axis=1)).astype(np.int32)
    width = right - left + 1
    x_coords = np.arange(w, dtype=np.int32)[None, :]
    dist_left = x_coords - left[:, None]
    dist_right = right[:, None] - x_coords
    depth = np.minimum(dist_left, dist_right).astype(np.float32)
    depth[~carcaca] = -1.0
    denom = np.maximum(width[:, None] - 1, 1)
    return depth / denom


def suavizar_contorno_carcaca(carcaca: np.ndarray) -> np.ndarray:
    if not carcaca.any():
        return carcaca

    h, w = carcaca.shape
    row_has = carcaca.any(axis=1)
    if not row_has.any():
        return carcaca

    left = np.argmax(carcaca, axis=1).astype(np.float32)
    right = (w - 1 - np.argmax(carcaca[:, ::-1], axis=1)).astype(np.float32)
    left[~row_has] = np.nan
    right[~row_has] = np.nan
    y_coords = np.arange(h, dtype=np.float32)
    left = np.interp(y_coords, y_coords[row_has], left[row_has]).astype(np.float32)
    right = np.interp(y_coords, y_coords[row_has], right[row_has]).astype(np.float32)

    left_smooth = ndi.median_filter(left, size=CARCACA_CONTOUR_MEDIAN_SIZE, mode="nearest")
    right_smooth = ndi.median_filter(right, size=CARCACA_CONTOUR_MEDIAN_SIZE, mode="nearest")
    left_smooth = ndi.gaussian_filter1d(left_smooth, sigma=CARCACA_CONTOUR_SIGMA, mode="nearest")
    right_smooth = ndi.gaussian_filter1d(right_smooth, sigma=CARCACA_CONTOUR_SIGMA, mode="nearest")

    left_final = np.clip(
        left_smooth,
        left - CARCACA_CONTOUR_EXPAND_PX,
        left + CARCACA_CONTOUR_SHRINK_PX,
    )
    right_final = np.clip(
        right_smooth,
        right - CARCACA_CONTOUR_SHRINK_PX,
        right + CARCACA_CONTOUR_EXPAND_PX,
    )

    x_coords = np.arange(w, dtype=np.float32)[None, :]
    suavizada = (x_coords >= left_final[:, None]) & (x_coords <= right_final[:, None])
    suavizada &= row_has[:, None]
    return suavizada


def propagar_gordura_conectada_ao_miolo(gordura: np.ndarray, carcaca: np.ndarray) -> np.ndarray:
    if not gordura.any():
        return gordura
    left = np.argmax(carcaca, axis=1).astype(np.int32)
    right = (carcaca.shape[1] - 1 - np.argmax(carcaca[:, ::-1], axis=1)).astype(np.int32)
    width = right - left + 1
    margin = np.maximum(12, np.round(width * FAT_INNER_SEED_FRAC).astype(np.int32))
    x_coords = np.arange(carcaca.shape[1], dtype=np.int32)[None, :]
    inner_zone = carcaca & (x_coords >= (left + margin)[:, None]) & (x_coords <= (right - margin)[:, None])
    seeds = gordura & inner_zone
    if not seeds.any():
        return gordura
    return ndi.binary_propagation(seeds, mask=gordura)


def clamp_modbus_int(value: float) -> int:
    return max(ROI_INT_MIN, min(ROI_INT_MAX, int(round(value))))


def classe_texto_por_numero(classe_num: int) -> str:
    mapa = {
        1: "01-Ausente",
        2: "02-Escassa",
        3: "03-Escassa Mais",
        4: "04-Mediana",
        5: "05-Uniforme",
        6: "06-Excessiva",
        7: "07-Nao Identificada",
        8: "08-Sem Classificacao",
    }
    return mapa.get(classe_num, "")


def classificar_carcaca_por_percentuais(
    orientacao_int: int,
    gordura_total_int: int,
    gordura_esquerda_int: int,
    gordura_direita_int: int,
    roi_1_int: int,
    roi_2_int: int,
    roi_3_int: int,
    roi_4_int: int,
    roi_1_esquerda_int: int,
    roi_2_esquerda_int: int,
    roi_3_esquerda_int: int,
    roi_4_esquerda_int: int,
    roi_1_direita_int: int,
    roi_2_direita_int: int,
    roi_3_direita_int: int,
    roi_4_direita_int: int,
    params: ParametrosClassificacao | None = None,
) -> ResultadoClassificacao:
    params = params or ParametrosClassificacao()
    r = ResultadoClassificacao()

    roi_1_esq = float(roi_1_esquerda_int)
    roi_2_esq = float(roi_2_esquerda_int)
    roi_3_esq = float(roi_3_esquerda_int)
    roi_4_esq = float(roi_4_esquerda_int)
    roi_1_dir = float(roi_1_direita_int)
    roi_2_dir = float(roi_2_direita_int)
    roi_3_dir = float(roi_3_direita_int)
    roi_4_dir = float(roi_4_direita_int)
    gordura_total = float(gordura_total_int)
    gordura_esquerda = float(gordura_esquerda_int)
    gordura_direita = float(gordura_direita_int)

    dados_zerados = (
        gordura_total_int == 0
        and gordura_esquerda_int == 0
        and gordura_direita_int == 0
        and roi_1_int == 0
        and roi_2_int == 0
        and roi_3_int == 0
        and roi_4_int == 0
        and roi_1_esquerda_int == 0
        and roi_2_esquerda_int == 0
        and roi_3_esquerda_int == 0
        and roi_4_esquerda_int == 0
        and roi_1_direita_int == 0
        and roi_2_direita_int == 0
        and roi_3_direita_int == 0
        and roi_4_direita_int == 0
    )

    if orientacao_int == 1:
        r.roi_1_norm = (roi_1_esq * params.peso_lado_prioritario) + (roi_1_dir * params.peso_lado_secundario)
        r.roi_2_norm = (roi_2_esq * params.peso_lado_prioritario) + (roi_2_dir * params.peso_lado_secundario)
        r.roi_3_norm = (roi_3_esq * params.peso_lado_prioritario) + (roi_3_dir * params.peso_lado_secundario)
        r.roi_4_norm = (roi_4_esq * params.peso_lado_prioritario) + (roi_4_dir * params.peso_lado_secundario)
    elif orientacao_int == 2:
        r.roi_1_norm = (roi_1_dir * params.peso_lado_prioritario) + (roi_1_esq * params.peso_lado_secundario)
        r.roi_2_norm = (roi_2_dir * params.peso_lado_prioritario) + (roi_2_esq * params.peso_lado_secundario)
        r.roi_3_norm = (roi_3_dir * params.peso_lado_prioritario) + (roi_3_esq * params.peso_lado_secundario)
        r.roi_4_norm = (roi_4_dir * params.peso_lado_prioritario) + (roi_4_esq * params.peso_lado_secundario)
    else:
        r.roi_1_norm = (roi_1_esq + roi_1_dir) / 2.0
        r.roi_2_norm = (roi_2_esq + roi_2_dir) / 2.0
        r.roi_3_norm = (roi_3_esq + roi_3_dir) / 2.0
        r.roi_4_norm = (roi_4_esq + roi_4_dir) / 2.0

    media_roi = (r.roi_1_norm + r.roi_2_norm + r.roi_3_norm + r.roi_4_norm) / 4.0
    media_lados = (gordura_esquerda + gordura_direita) / 2.0
    max_roi = max(r.roi_1_norm, r.roi_2_norm, r.roi_3_norm, r.roi_4_norm)
    min_roi = min(r.roi_1_norm, r.roi_2_norm, r.roi_3_norm, r.roi_4_norm)
    r.desvio_roi = max_roi - min_roi
    r.assimetria_lateral = abs(gordura_esquerda - gordura_direita)
    inconsist_total_roi = abs(gordura_total - media_roi)
    inconsist_lados = abs(gordura_total - media_lados)

    r.dados_inconsistentes = False
    if inconsist_total_roi > params.limiar_incons_total_roi:
        r.dados_inconsistentes = True
    if inconsist_lados > params.limiar_incons_lados:
        r.dados_inconsistentes = True
    if r.assimetria_lateral > params.limiar_assim_extrema:
        r.dados_inconsistentes = True

    r.score_gordura = (
        (r.roi_1_norm * params.peso_r1)
        + (r.roi_2_norm * params.peso_r2)
        + (r.roi_3_norm * params.peso_r3)
        + (r.roi_4_norm * params.peso_r4)
    )
    r.score_final = (
        r.score_gordura
        - (r.desvio_roi * params.fator_penal_desvio)
        - (r.assimetria_lateral * params.fator_penal_assim)
    )

    if r.dados_inconsistentes:
        r.classe_num = 7
    elif (
        gordura_total <= params.lim_ausente_total
        and r.roi_1_norm <= params.lim_ausente_roi
        and r.roi_2_norm <= params.lim_ausente_roi
        and r.roi_3_norm <= params.lim_ausente_roi
        and r.roi_4_norm <= params.lim_ausente_roi
    ):
        r.classe_num = 1
    elif dados_zerados:
        r.classe_num = 1
    elif (
        gordura_total >= params.lim_excessiva_tot
        or r.score_gordura >= params.lim_excessiva_tot
        or max_roi >= params.lim_excessiva_roi
    ):
        r.classe_num = 6
    elif (
        r.score_gordura >= params.lim_mediana
        and r.score_gordura < params.lim_uniforme
        and r.desvio_roi <= params.lim_desvio_baixo
        and r.assimetria_lateral <= params.lim_assim_uniforme
    ):
        r.classe_num = 5
    elif (
        r.score_gordura >= params.lim_escassa_mais
        and r.score_gordura < params.lim_mediana
    ):
        r.classe_num = 4
    elif (
        (r.score_gordura >= params.lim_escassa and r.score_gordura < params.lim_escassa_mais)
        or (r.score_gordura >= params.lim_escassa_mais and r.desvio_roi > params.lim_desvio_alto)
    ):
        r.classe_num = 3
    elif r.score_gordura < params.lim_escassa:
        r.classe_num = 2
    else:
        r.classe_num = 8

    r.classe_texto = classe_texto_por_numero(r.classe_num)
    return r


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
    h, w = carcaca.shape
    center_x = np.full(h, np.nan, dtype=np.float32)
    row_has_mask = carcaca.any(axis=1)
    left_edge = np.argmax(carcaca, axis=1).astype(np.float32)
    right_edge = (w - 1 - np.argmax(carcaca[:, ::-1], axis=1)).astype(np.float32)
    row_width = right_edge - left_edge + 1.0
    valid_rows = row_has_mask & (row_width >= float(CENTERLINE_MIN_ROW_PIXELS))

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
    inner_rib = rib_mask & ndi.binary_erosion(carcaca, iterations=ORIENTACAO_RIB_EROSION_ITERATIONS)
    if np.any(inner_rib):
        chroma = np.sqrt((cb - 128.0) ** 2 + (cr - 128.0) ** 2)
        white_bone = inner_rib & (y > 118.0) & (chroma < 18.0)
        gx = np.abs(np.gradient(y, axis=1))
        white_bone_ratio = float(white_bone.sum() / max(1, int(inner_rib.sum())))
        horiz_texture = float(gx[inner_rib].mean())
    else:
        white_bone_ratio = 0.0
        horiz_texture = 0.0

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
    rotulo = None
    model_bundle = load_orientacao_model()
    if model_bundle:
        try:
            rotulo = predict_orientacao_model(model_bundle, features)
        except Exception:
            rotulo = None
    if rotulo is None:
        rotulo = classificar_orientacao_heuristica(features)
    if rotulo == "CV":
        rotulo = "CARCACA_VIRADA"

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
        carcaca_roi = carcaca[top:bottom, :]
        gordura_roi = gordura[top:bottom, :]
        ys_roi, xs_roi = np.where(carcaca_roi)
        if xs_roi.size:
            centroid_x = float(xs_roi.mean())
            centroid_y = float(ys_roi.mean() + top)
        else:
            centroid_x = float(w / 2.0)
            centroid_y = float((top + bottom) / 2.0)
        carcaca_px, gordura_px, gordura_pct, gordura_int = calcular_percentual_regiao(carcaca_roi, gordura_roi)
        carcaca_esquerda_roi, gordura_esquerda_roi, gordura_esquerda_pct, gordura_esquerda_int = calcular_percentual_regiao(
            carcaca_esquerda[top:bottom, :],
            gordura_esquerda[top:bottom, :],
        )
        carcaca_direita_roi, gordura_direita_roi, gordura_direita_pct, gordura_direita_int = calcular_percentual_regiao(
            carcaca_direita[top:bottom, :],
            gordura_direita[top:bottom, :],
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


def resize_mask_nearest(mask: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    target_h, target_w = target_shape
    scale_y = max(1, int(np.ceil(target_h / mask.shape[0])))
    scale_x = max(1, int(np.ceil(target_w / mask.shape[1])))
    resized = np.repeat(np.repeat(mask, scale_y, axis=0), scale_x, axis=1)
    return resized[:target_h, :target_w]


def calcular_bbox_grabcut_crop(rgb: np.ndarray, y: np.ndarray) -> tuple[int, int, int, int]:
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
    ys, xs = np.where(candidate)
    if xs.size == 0:
        return 0, 0, w, h
    x0 = max(0, int(xs.min()) - int(GRABCUT_CROP_MARGIN_X))
    x1 = min(w, int(xs.max()) + int(GRABCUT_CROP_MARGIN_X) + 1)
    y0 = max(0, int(ys.min()) - int(GRABCUT_CROP_MARGIN_Y))
    y1 = min(h, int(ys.max()) + int(GRABCUT_CROP_MARGIN_Y) + 1)

    bbox_w = x1 - x0
    if bbox_w < int(round(w * 0.72)):
        if x1 >= int(round(w * 0.82)):
            x0 = min(x0, int(round(w * 0.03)))
        if x0 <= int(round(w * 0.18)):
            x1 = max(x1, int(round(w * 0.95)))
    if bbox_w < int(round(w * 0.58)):
        x0 = min(x0, int(round(w * 0.03)))
        x1 = max(x1, int(round(w * 0.95)))

    return x0, y0, x1, y1


def calcular_medianas_laterais_por_linha(rgb: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = y.shape
    edge = max(8, int(round(w * CARCACA_LATERAL_EDGE_FRAC)))
    left_y = np.median(y[:, :edge], axis=1).astype(np.float32)
    right_y = np.median(y[:, w - edge:], axis=1).astype(np.float32)
    warm = (rgb[..., 0] - rgb[..., 2]) + (0.45 * (rgb[..., 1] - rgb[..., 2]))
    left_warm = np.median(warm[:, :edge], axis=1).astype(np.float32)
    left_y = ndi.gaussian_filter1d(left_y, sigma=CARCACA_LATERAL_SMOOTH_SIGMA, mode="nearest")
    right_y = ndi.gaussian_filter1d(right_y, sigma=CARCACA_LATERAL_SMOOTH_SIGMA, mode="nearest")
    left_warm = ndi.gaussian_filter1d(left_warm, sigma=CARCACA_LATERAL_SMOOTH_SIGMA, mode="nearest")
    return left_y, right_y, left_warm


def suavizar_curva_lateral(values: np.ndarray, median_size: int, sigma: float) -> np.ndarray:
    values = ndi.median_filter(values.astype(np.float32), size=median_size, mode="nearest")
    return ndi.gaussian_filter1d(values, sigma=sigma, mode="nearest")


def regularizar_mascara_lateral_reduzida(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    h, w = mask.shape
    row_has = mask.any(axis=1)
    if not row_has.any():
        return mask
    top = int(np.argmax(row_has))
    bottom = int(h - 1 - np.argmax(row_has[::-1]))
    left = np.argmax(mask, axis=1).astype(np.float32)
    right = (w - 1 - np.argmax(mask[:, ::-1], axis=1)).astype(np.float32)
    left[~row_has] = np.nan
    right[~row_has] = np.nan
    y_coords = np.arange(h, dtype=np.float32)
    left = np.interp(y_coords, y_coords[row_has], left[row_has]).astype(np.float32)
    right = np.interp(y_coords, y_coords[row_has], right[row_has]).astype(np.float32)
    width = right - left
    sl = slice(top, bottom + 1)
    left_base = ndi.percentile_filter(
        left[sl],
        percentile=CARCACA_LATERAL_REG_LEFT_PERCENTILE,
        size=CARCACA_LATERAL_SILHOUETTE_MEDIAN_SIZE,
        mode="nearest",
    )
    right_base = ndi.percentile_filter(
        right[sl],
        percentile=CARCACA_LATERAL_REG_RIGHT_PERCENTILE,
        size=CARCACA_LATERAL_SILHOUETTE_MEDIAN_SIZE,
        mode="nearest",
    )
    width_base = ndi.percentile_filter(
        width[sl],
        percentile=CARCACA_LATERAL_REG_WIDTH_PERCENTILE,
        size=CARCACA_LATERAL_SILHOUETTE_MEDIAN_SIZE,
        mode="nearest",
    )
    left[sl] = np.maximum(left[sl], left_base - 2.5)
    right[sl] = np.minimum(right[sl], right_base + 2.5)
    right[sl] = np.minimum(
        right[sl],
        left[sl] + np.maximum(width_base + CARCACA_LATERAL_REG_WIDTH_MARGIN, CARCACA_LATERAL_REG_MIN_WIDTH),
    )
    left[sl] = suavizar_curva_lateral(left[sl], median_size=19, sigma=2.4)
    right[sl] = suavizar_curva_lateral(right[sl], median_size=19, sigma=2.4)
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    out = (x_coords >= left[:, None]) & (x_coords <= right[:, None])
    active = np.zeros(h, dtype=bool)
    active[sl] = True
    out &= active[:, None]
    out = ndi.binary_closing(out, iterations=1)
    out = ndi.binary_fill_holes(out)
    return componente_central(out)


def detectar_visualizacao_lateral(rgb: np.ndarray, y: np.ndarray) -> bool:
    h, w = y.shape
    edge = max(8, int(round(w * CARCACA_LATERAL_EDGE_FRAC)))
    center_x0 = int(round(w * 0.30))
    center_x1 = int(round(w * 0.70))
    left_y = float(np.median(y[:, :edge]))
    center_y = float(np.median(y[:, center_x0:center_x1]))
    right_y = float(np.median(y[:, w - edge:]))
    return (
        left_y <= CARCACA_LATERAL_DETECT_LEFT_Y_MAX
        and center_y <= CARCACA_LATERAL_DETECT_CENTER_Y_MAX
        and right_y <= CARCACA_LATERAL_DETECT_RIGHT_Y_MAX
        and center_y > left_y
        and right_y > center_y
        and
        (center_y - left_y) >= CARCACA_LATERAL_DETECT_LEFT_TO_CENTER_Y_MIN
        and (right_y - center_y) >= CARCACA_LATERAL_DETECT_CENTER_TO_RIGHT_Y_MIN
        and (right_y - left_y) >= CARCACA_LATERAL_DETECT_LEFT_TO_RIGHT_Y_MIN
    )


def remover_faixa_clara_direita(carcaca: np.ndarray, y: np.ndarray, right_y: np.ndarray) -> np.ndarray:
    if not carcaca.any():
        return carcaca
    h, w = carcaca.shape
    dist = ndi.distance_transform_edt(carcaca)
    right_seed = np.zeros_like(carcaca, dtype=bool)
    seed_col = max(int(round(w * CARCACA_LATERAL_RIGHT_STRIPE_SEED_FRAC)), 0)
    right_seed[:, seed_col:] = carcaca[:, seed_col:]
    bright_right = y >= (right_y[:, None] - 2.0)
    removable = carcaca & (dist < CARCACA_LATERAL_RIGHT_STRIPE_DIST_MAX) & bright_right
    artifact = ndi.binary_propagation(right_seed, mask=removable)
    cleaned = carcaca & ~artifact
    cleaned = ndi.binary_closing(cleaned, iterations=1)
    cleaned = ndi.binary_fill_holes(cleaned)
    return componente_central(cleaned)


def calcular_limite_faixa_clara_direita(y: np.ndarray, right_y: np.ndarray) -> np.ndarray:
    h, w = y.shape
    half_x = int(round(w * 0.52))
    limit = np.full(h, w - 1, dtype=np.float32)
    for row_idx in range(h):
        xs = np.flatnonzero(y[row_idx, half_x:] >= (right_y[row_idx] - 2.0))
        if xs.size:
            limit[row_idx] = float(half_x + xs[0])
    limit = ndi.median_filter(limit, size=CARCACA_LATERAL_SILHOUETTE_MEDIAN_SIZE, mode="nearest")
    limit = ndi.gaussian_filter1d(limit, sigma=CARCACA_LATERAL_SILHOUETTE_SIGMA, mode="nearest")
    return limit


def suavizar_silhueta_lateral(carcaca: np.ndarray) -> np.ndarray:
    if not carcaca.any():
        return carcaca
    h, w = carcaca.shape
    row_has = carcaca.any(axis=1)
    if not row_has.any():
        return carcaca
    left = np.argmax(carcaca, axis=1).astype(np.float32)
    right = (w - 1 - np.argmax(carcaca[:, ::-1], axis=1)).astype(np.float32)
    left[~row_has] = np.nan
    right[~row_has] = np.nan
    y_coords = np.arange(h, dtype=np.float32)
    left = np.interp(y_coords, y_coords[row_has], left[row_has]).astype(np.float32)
    right = np.interp(y_coords, y_coords[row_has], right[row_has]).astype(np.float32)
    left = ndi.median_filter(left, size=CARCACA_LATERAL_SILHOUETTE_MEDIAN_SIZE, mode="nearest")
    right = ndi.median_filter(right, size=CARCACA_LATERAL_SILHOUETTE_MEDIAN_SIZE, mode="nearest")
    left = ndi.gaussian_filter1d(left, sigma=CARCACA_LATERAL_SILHOUETTE_SIGMA, mode="nearest")
    right = ndi.gaussian_filter1d(right, sigma=CARCACA_LATERAL_SILHOUETTE_SIGMA, mode="nearest")
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    smooth = (x_coords >= left[:, None]) & (x_coords <= right[:, None])
    smooth &= row_has[:, None]
    smooth = ndi.binary_closing(smooth, iterations=1)
    smooth = ndi.binary_fill_holes(smooth)
    return componente_central(smooth)


def segmentar_carcaca_visualizacao_lateral(rgb: np.ndarray, y: np.ndarray) -> np.ndarray:
    downsample = max(1, int(CARCACA_LATERAL_DOWNSAMPLE))
    rgb_small = rgb[::downsample, ::downsample]
    y_small = y[::downsample, ::downsample]
    h, w = y_small.shape
    left_y, right_y, left_warm = calcular_medianas_laterais_por_linha(rgb_small, y_small)
    right_limit = calcular_limite_faixa_clara_direita(y_small, right_y)
    warm = (rgb_small[..., 0] - rgb_small[..., 2]) + (0.45 * (rgb_small[..., 1] - rgb_small[..., 2]))
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    central = np.zeros_like(y_small, dtype=bool)
    central[:, int(round(w * 0.18)):int(round(w * 0.76))] = True
    left_of_bright = x_coords <= (right_limit[:, None] - 2.0)
    seed_main = (
        central
        & left_of_bright
        & (y_small > (left_y[:, None] + CARCACA_LATERAL_MAIN_SEED_Y_DELTA))
        & (
            (warm > (left_warm[:, None] + CARCACA_LATERAL_MAIN_SEED_WARM_DELTA))
            | (y_small > (left_y[:, None] + CARCACA_LATERAL_MAIN_SEED_Y_DELTA_BRIGHT))
        )
    )
    seed_main = componente_central(ndi.binary_opening(seed_main, iterations=1))
    broad = (
        left_of_bright
        & (y_small > (left_y[:, None] + CARCACA_LATERAL_BROAD_Y_DELTA))
        & (
            (warm > (left_warm[:, None] + CARCACA_LATERAL_BROAD_WARM_DELTA))
            | (y_small > (left_y[:, None] + CARCACA_LATERAL_BROAD_Y_DELTA_BRIGHT))
        )
    )
    lower_top = int(round(h * CARCACA_LATERAL_LOWER_SEED_TOP_FRAC))
    seed_lower = componente_banda(ndi.binary_opening(broad & central, iterations=1), lower_top, h)
    if int(seed_lower.sum()) < CARCACA_LATERAL_LOWER_SEED_MIN_AREA:
        seed_lower = np.zeros_like(seed_lower, dtype=bool)
    seed = seed_main | seed_lower
    if not seed.any():
        return np.zeros_like(y, dtype=bool)

    markers = np.zeros((h, w), dtype=np.int16)
    border = max(6, int(round(w * CARCACA_LATERAL_EDGE_FRAC)))
    markers[:, :border] = 1
    markers[:, w - border:] = 1
    bright_bg = (y_small >= (right_y[:, None] - 3.0)) & (x_coords >= (right_limit[:, None] - 3.0))
    markers[bright_bg] = 1
    markers[seed] = 2

    score = y_small + (CARCACA_LATERAL_SCORE_WARM_WEIGHT * np.maximum(warm - left_warm[:, None], 0.0))
    score = ndi.gaussian_filter(score, sigma=(1.0, 1.2), mode="nearest")
    grad = np.hypot(ndi.sobel(score, axis=1), ndi.sobel(score, axis=0))
    grad = (grad / max(1e-6, float(grad.max())) * 255.0).astype(np.uint8)
    labels = ndi.watershed_ift(grad, markers)
    carcaca_small = componente_central(ndi.binary_fill_holes(labels == 2))
    carcaca_small = regularizar_mascara_lateral_reduzida(carcaca_small)
    return resize_mask_nearest(carcaca_small, y.shape) if downsample > 1 else carcaca_small


def crescer_mascara_conectada(seed: np.ndarray, candidates: np.ndarray, dilation_iterations: int = 2) -> np.ndarray:
    if not seed.any():
        return np.zeros_like(candidates, dtype=bool)
    dilated_seed = ndi.binary_dilation(seed, iterations=max(0, int(dilation_iterations)))
    grown = ndi.binary_propagation(dilated_seed, mask=(candidates | dilated_seed))
    grown = ndi.binary_closing(grown, iterations=1)
    grown = ndi.binary_fill_holes(grown)
    return componente_central(grown)


def expandir_carcaca_recall(rgb: np.ndarray, y: np.ndarray, carcaca: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    broad_tissue = (y > CARCACA_RECALL_MIN_Y) & (((r - b) + (0.45 * (g - b))) > CARCACA_RECALL_WARM_MIN)
    expandida = carcaca | (ndi.binary_dilation(carcaca, iterations=2) & broad_tissue)
    expandida = ndi.binary_closing(expandida, iterations=1)
    expandida = ndi.binary_fill_holes(expandida)
    bright_delta = y - ndi.uniform_filter(y, size=CARCACA_RECALL_PROPAGATE_LOCAL_SIZE)
    broad_connected = (
        (y > CARCACA_RECALL_PROPAGATE_MIN_Y)
        & (
            (((r - b) + (0.45 * (g - b))) > CARCACA_RECALL_PROPAGATE_WARM_MIN)
            | (
                (y > CARCACA_RECALL_PROPAGATE_BRIGHT_Y_MIN)
                & (bright_delta > CARCACA_RECALL_PROPAGATE_BRIGHT_DELTA_MIN)
            )
        )
    )
    envelope = ndi.binary_dilation(expandida, iterations=CARCACA_RECALL_PROPAGATE_ITERATIONS)
    expandida = ndi.binary_propagation(expandida, mask=(broad_connected & envelope) | expandida)
    expandida = ndi.binary_closing(expandida, iterations=1)
    expandida = ndi.binary_fill_holes(expandida)
    return componente_central(expandida)


def refinar_carcaca_por_roi(rgb: np.ndarray, y: np.ndarray, carcaca: np.ndarray) -> np.ndarray:
    h, _ = carcaca.shape
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    bright_delta = y - ndi.uniform_filter(y, size=CARCACA_RECALL_PROPAGATE_LOCAL_SIZE)
    broad_connected = (
        (y > CARCACA_RECALL_PROPAGATE_MIN_Y)
        & (
            (((r - b) + (0.45 * (g - b))) > CARCACA_RECALL_PROPAGATE_WARM_MIN)
            | (
                (y > CARCACA_RECALL_PROPAGATE_BRIGHT_Y_MIN)
                & (bright_delta > CARCACA_RECALL_PROPAGATE_BRIGHT_DELTA_MIN)
            )
        )
    )
    refinada = carcaca.copy()
    for roi in ROI_BANDS:
        top = int(round(h * roi["top_frac"]))
        bottom = int(round(h * roi["bottom_frac"]))
        band = refinada[top:bottom, :].copy()
        if not band.any():
            continue
        envelope = ndi.binary_dilation(band, iterations=CARCACA_ROI_RECOVER_ITERATIONS)
        candidatas = broad_connected[top:bottom, :] & envelope
        recovered = crescer_mascara_conectada(band, candidatas, dilation_iterations=1)
        refinada[top:bottom, :] |= recovered
    return refinada


def segmentar_carcaca_fast_pass(
    rgb: np.ndarray,
    y: np.ndarray,
    downsample: int,
    tissue_warm_min: float,
    broad_warm_min: float,
    broad_bright_warm_min: float,
    right_margin_top: float,
    right_margin_bottom: float,
    roi_iters: int,
    central_left_frac: float,
    central_right_frac: float,
) -> np.ndarray:
    downsample = max(1, int(downsample))
    rgb_small = rgb[::downsample, ::downsample]
    y_small = y[::downsample, ::downsample]
    r, g, b = rgb_small[..., 0], rgb_small[..., 1], rgb_small[..., 2]
    warm = (r - b) + (0.45 * (g - b))
    tissue = (warm > tissue_warm_min) & (y_small > CARCACA_FAST_TISSUE_Y_MIN)
    h, w = tissue.shape
    central = np.zeros_like(tissue, dtype=bool)
    central[int(h * 0.03):int(h * 0.98), int(w * central_left_frac):int(w * central_right_frac)] = True
    tissue &= central
    tissue[:, int(w * 0.97):] = False
    seed = componente_central(ndi.binary_opening(tissue, iterations=1))
    row_has_mask = seed.any(axis=1)
    if not row_has_mask.any():
        return np.zeros_like(y, dtype=bool)
    left_edge = np.argmax(seed, axis=1).astype(np.float32)
    right_edge = (w - 1 - np.argmax(seed[:, ::-1], axis=1)).astype(np.float32)
    left_edge[~row_has_mask] = np.nan
    right_edge[~row_has_mask] = np.nan
    y_coords = np.arange(h, dtype=np.float32)
    left_edge = np.interp(y_coords, y_coords[row_has_mask], left_edge[row_has_mask]).astype(np.float32)
    right_edge = np.interp(y_coords, y_coords[row_has_mask], right_edge[row_has_mask]).astype(np.float32)
    left_edge = ndi.median_filter(left_edge, size=7, mode="nearest")
    right_edge = ndi.median_filter(right_edge, size=7, mode="nearest")
    left_edge = ndi.gaussian_filter1d(left_edge, sigma=1.3, mode="nearest")
    right_edge = ndi.gaussian_filter1d(right_edge, sigma=1.3, mode="nearest")
    margin_left = np.where(y_coords < (h * 0.55), 2.5, 4.0).astype(np.float32)
    margin_right = np.where(y_coords < (h * 0.45), right_margin_top, right_margin_bottom).astype(np.float32)
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    envelope = (x_coords >= (left_edge - margin_left)[:, None]) & (x_coords <= (right_edge + margin_right)[:, None])
    broad_tissue = ((warm > broad_warm_min) & (y_small > CARCACA_FAST_BROAD_Y_MIN)) | (
        (y_small > CARCACA_FAST_BROAD_BRIGHT_Y_MIN) & (warm > broad_bright_warm_min)
    )
    carcaca = crescer_mascara_conectada(seed, (broad_tissue & envelope) | tissue, dilation_iterations=2)
    carcaca = resize_mask_nearest(carcaca, y.shape) if downsample > 1 else carcaca
    h_full, _ = carcaca.shape
    broad_full = (((rgb[..., 0] - rgb[..., 2]) + (0.40 * (rgb[..., 1] - rgb[..., 2]))) > -28.0) & (y > 54.0)
    for roi in ROI_BANDS:
        top = int(round(h_full * roi["top_frac"]))
        bottom = int(round(h_full * roi["bottom_frac"]))
        band = carcaca[top:bottom, :].copy()
        if not band.any():
            continue
        envelope = ndi.binary_dilation(band, iterations=roi_iters)
        candidatas = broad_full[top:bottom, :] & envelope
        carcaca[top:bottom, :] = crescer_mascara_conectada(band, candidatas, dilation_iterations=1)
    return carcaca


def mascara_carcaca_ruim(carcaca: np.ndarray) -> bool:
    ys, xs = np.where(carcaca)
    if xs.size == 0:
        return True
    bbox_w = int(xs.max() - xs.min() + 1)
    bbox_h = int(ys.max() - ys.min() + 1)
    width_norm = bbox_w / max(1, bbox_h)
    return width_norm < CARCACA_FAST_MIN_WIDTH_NORM or bbox_w < CARCACA_FAST_MIN_BBOX_WIDTH


def mask_touch_ratio(mask: np.ndarray) -> tuple[float, float]:
    row_has = mask.any(axis=1)
    if not row_has.any():
        return 1.0, 1.0
    left_touch = float(np.mean(np.argmax(mask, axis=1)[row_has] <= 1))
    right_touch = float(
        np.mean((mask.shape[1] - 1 - np.argmax(mask[:, ::-1], axis=1))[row_has] >= (mask.shape[1] - 2))
    )
    return left_touch, right_touch


def candidate_extent_metrics_global(mask: np.ndarray) -> tuple[float, float, float, float]:
    if not mask.any():
        return 1.0, 0.0, 0.0, 0.0
    ys, xs = np.where(mask)
    h, w = mask.shape
    top = float(ys.min()) / max(1.0, float(h))
    bottom = float(ys.max() + 1) / max(1.0, float(h))
    height_cov = float(ys.max() - ys.min() + 1) / max(1.0, float(h))
    width_cov = float(xs.max() - xs.min() + 1) / max(1.0, float(w))
    return top, bottom, height_cov, width_cov


def area_ratio_mask(mask: np.ndarray) -> float:
    h, w = mask.shape
    return float(mask.sum()) / max(1.0, float(h * w))


def score_plausibilidade_carcaca(mask: np.ndarray) -> float:
    if not mask.any():
        return -1e9
    _, bottom_reach, height_cov, width_cov = candidate_extent_metrics_global(mask)
    area_ratio = area_ratio_mask(mask)
    left_touch, right_touch = mask_touch_ratio(mask)
    score = 0.0
    score += 2.6 * min(area_ratio / 0.35, 1.0)
    score += 2.2 * min(height_cov / 0.82, 1.0)
    score += 0.8 * min(width_cov / 0.70, 1.0)
    score += 0.9 * min(bottom_reach / 0.90, 1.0)
    if area_ratio < GRABCUT_CROP_AREA_GUARD_MIN_RATIO:
        score -= 3.5
    if height_cov < GRABCUT_CROP_AREA_GUARD_MIN_HEIGHT:
        score -= 2.2
    if bottom_reach < GRABCUT_CROP_AREA_GUARD_MIN_BOTTOM:
        score -= 2.0
    if area_ratio > GRABCUT_CROP_OVER_AREA_MAX:
        score -= 1.8 * max(0.0, left_touch - GRABCUT_CROP_OVER_LEFT_TOUCH_MIN)
        score -= 0.5 * max(0.0, right_touch - 0.12)
    return score


def escolher_mascara_mais_plausivel(candidatas: list[np.ndarray]) -> np.ndarray:
    melhor = np.zeros_like(candidatas[0], dtype=bool) if candidatas else np.zeros((1, 1), dtype=bool)
    melhor_score = -1e9
    for candidata in candidatas:
        if candidata is None or not candidata.any():
            continue
        candidata = componente_central(candidata)
        score = score_plausibilidade_carcaca(candidata)
        if score > melhor_score:
            melhor = candidata
            melhor_score = score
    return melhor


def clamp_fundo_inferior_carcaca(mask: np.ndarray) -> np.ndarray:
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
    if body_h < 140:
        return mask

    left = np.argmax(mask, axis=1).astype(np.float32)
    right = (w - 1 - np.argmax(mask[:, ::-1], axis=1)).astype(np.float32)
    widths = (right - left + 1.0).astype(np.float32)
    clamp_start = max(top, top + int(round(body_h * GRABCUT_CROP_BOTTOM_CLAMP_START_FRAC)))
    ref_h = max(8, int(round(body_h * GRABCUT_CROP_BOTTOM_CLAMP_REF_FRAC)))
    ref_start = max(top, clamp_start - ref_h)
    if ref_start >= clamp_start or clamp_start > bottom:
        return mask

    ref_slice = slice(ref_start, clamp_start)
    clamp_slice = slice(clamp_start, bottom + 1)
    ref_width = float(np.median(widths[ref_slice]))
    bottom_width = float(np.median(widths[clamp_slice]))
    _, _, _, width_cov = candidate_extent_metrics_global(mask)
    left_touch, right_touch = mask_touch_ratio(mask)
    should_clamp = (
        bottom_width > max(ref_width * GRABCUT_CROP_BOTTOM_CLAMP_ROW_GAIN_MAX, ref_width + 10.0)
        or (width_cov > GRABCUT_CROP_OVER_WIDTH_MIN and (left_touch > 0.08 or right_touch > 0.12))
    )
    if not should_clamp:
        return mask

    left_smooth = left.copy()
    right_smooth = right.copy()
    left_smooth[ref_start:bottom + 1] = ndi.median_filter(left_smooth[ref_start:bottom + 1], size=11, mode="nearest")
    right_smooth[ref_start:bottom + 1] = ndi.median_filter(right_smooth[ref_start:bottom + 1], size=11, mode="nearest")
    left_smooth[ref_start:bottom + 1] = ndi.gaussian_filter1d(left_smooth[ref_start:bottom + 1], sigma=1.6, mode="nearest")
    right_smooth[ref_start:bottom + 1] = ndi.gaussian_filter1d(right_smooth[ref_start:bottom + 1], sigma=1.6, mode="nearest")

    out = mask.copy()
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    row_coords = np.arange(h)[:, None]
    left_allowed = left.copy()
    right_allowed = right.copy()
    left_allowed[clamp_start:bottom + 1] = np.maximum(
        left[clamp_start:bottom + 1],
        left_smooth[clamp_start:bottom + 1] - GRABCUT_CROP_BOTTOM_CLAMP_LEFT_MARGIN,
    )
    right_allowed[clamp_start:bottom + 1] = np.minimum(
        right[clamp_start:bottom + 1],
        right_smooth[clamp_start:bottom + 1] + GRABCUT_CROP_BOTTOM_CLAMP_RIGHT_MARGIN,
    )
    clamp_mask = (
        (row_coords >= clamp_start)
        & (row_coords <= bottom)
        & (x_coords >= left_allowed[:, None])
        & (x_coords <= right_allowed[:, None])
    )
    out[clamp_start:bottom + 1, :] = clamp_mask[clamp_start:bottom + 1, :]
    out = ndi.binary_closing(out, iterations=1)
    out = ndi.binary_fill_holes(out)
    out = componente_central(out)
    if int(out.sum()) < int(mask.sum() * GRABCUT_CROP_BOTTOM_CLAMP_MIN_KEEP):
        return mask
    return out if out.any() else mask


def clamp_lateral_meio_carcaca(mask: np.ndarray) -> np.ndarray:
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
    if body_h < 140:
        return mask

    band_top = max(top, top + int(round(body_h * GRABCUT_CROP_MID_CLAMP_TOP_FRAC)))
    band_bottom = min(bottom, top + int(round(body_h * GRABCUT_CROP_MID_CLAMP_BOTTOM_FRAC)))
    if band_bottom <= band_top:
        return mask

    left = np.argmax(mask, axis=1).astype(np.float32)
    right = (w - 1 - np.argmax(mask[:, ::-1], axis=1)).astype(np.float32)
    widths = (right - left + 1.0).astype(np.float32)
    sl = slice(band_top, band_bottom + 1)
    left_band = left[sl].copy()
    right_band = right[sl].copy()
    width_band = widths[sl].copy()

    left_smooth = ndi.median_filter(left_band, size=GRABCUT_CROP_MID_CLAMP_MEDIAN_SIZE, mode="nearest")
    right_smooth = ndi.median_filter(right_band, size=GRABCUT_CROP_MID_CLAMP_MEDIAN_SIZE, mode="nearest")
    left_smooth = ndi.gaussian_filter1d(left_smooth, sigma=GRABCUT_CROP_MID_CLAMP_SIGMA, mode="nearest")
    right_smooth = ndi.gaussian_filter1d(right_smooth, sigma=GRABCUT_CROP_MID_CLAMP_SIGMA, mode="nearest")

    left_allowed = np.maximum(left_band, left_smooth - GRABCUT_CROP_MID_CLAMP_LEFT_MARGIN)
    right_allowed = np.minimum(right_band, right_smooth + GRABCUT_CROP_MID_CLAMP_RIGHT_MARGIN)
    width_smooth = ndi.median_filter(width_band, size=GRABCUT_CROP_MID_CLAMP_MEDIAN_SIZE, mode="nearest")
    width_smooth = ndi.gaussian_filter1d(width_smooth, sigma=GRABCUT_CROP_MID_CLAMP_SIGMA, mode="nearest")
    right_allowed = np.minimum(right_allowed, left_allowed + np.maximum(width_smooth + 4.0, 28.0))

    out = mask.copy()
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    mid_mask = (x_coords >= left_allowed[:, None]) & (x_coords <= right_allowed[:, None])
    out[band_top:band_bottom + 1, :] = mid_mask
    out = ndi.binary_closing(out, iterations=1)
    out = ndi.binary_fill_holes(out)
    out = componente_central(out)
    if int(out.sum()) < int(mask.sum() * GRABCUT_CROP_MID_CLAMP_MIN_KEEP):
        return mask
    return out if out.any() else mask


def detectar_corte_faixas_laterais_claras(y: np.ndarray) -> tuple[int, int]:
    h, w = y.shape
    edge_zone = max(8, int(round(w * GRABCUT_CROP_STRIP_EDGE_ZONE_FRAC)))
    min_w = max(2, int(round(w * GRABCUT_CROP_STRIP_MIN_WIDTH_FRAC)))
    max_w = max(min_w, int(round(w * GRABCUT_CROP_STRIP_MAX_WIDTH_FRAC)))
    scan_w = max(edge_zone, int(round(w * GRABCUT_CROP_STRIP_SCAN_WIDTH_FRAC)))
    corner_h = max(32, int(round(h * GRABCUT_CROP_STRIP_CORNER_HEIGHT_FRAC)))
    bot_y0 = max(0, h - corner_h)
    col_med = np.median(y, axis=0).astype(np.float32)
    col_std = np.std(y, axis=0).astype(np.float32)
    col_grad = np.zeros(w, dtype=np.float32)
    if w > 1:
        col_grad[1:] = np.median(np.abs(np.diff(y, axis=1)), axis=0).astype(np.float32)
        col_grad[0] = col_grad[1]

    left_band = np.concatenate([y[:corner_h, :scan_w].ravel(), y[bot_y0:, :scan_w].ravel()])
    right_band = np.concatenate([y[:corner_h, w - scan_w:].ravel(), y[bot_y0:, w - scan_w:].ravel()])
    left_med_ref = float(np.median(left_band))
    right_med_ref = float(np.median(right_band))
    left_std_ref = float(np.std(left_band))
    right_std_ref = float(np.std(right_band))
    inward_offset = max(int(GRABCUT_CROP_STRIP_OFFSET_MIN_PX), int(round(w * GRABCUT_CROP_STRIP_OFFSET_FRAC)))

    def estimate_raw_width(side: str) -> int:
        if side == "left":
            cols = range(scan_w)
            med_ref = left_med_ref
            std_ref = left_std_ref
        else:
            cols = range(w - 1, w - scan_w - 1, -1)
            med_ref = right_med_ref
            std_ref = right_std_ref

        thr_med = max(GRABCUT_CROP_STRIP_Y_MIN, med_ref - 10.0)
        thr_std = max(GRABCUT_CROP_STRIP_STD_MAX, std_ref + 10.0)
        consec_min = max(2, int(round(w * 0.01)))
        consec = 0
        last_col = None
        for c in cols:
            ok = (
                col_med[c] >= thr_med
                and col_std[c] <= thr_std
                and col_grad[c] <= GRABCUT_CROP_STRIP_GRAD_MAX
            )
            if ok:
                consec += 1
                last_col = c
            else:
                if consec >= consec_min:
                    break
                consec = 0
                last_col = None
        if consec < consec_min or last_col is None:
            return 0
        if side == "left":
            return int(last_col + 1)
        return int(w - last_col)

    left_raw = estimate_raw_width("left")
    right_raw = estimate_raw_width("right")
    left_cut = 0 if left_raw < min_w else min(max_w, left_raw + inward_offset)
    right_w = 0 if right_raw < min_w else min(max_w, right_raw + inward_offset)
    right_cut = w - right_w
    if left_cut >= right_cut:
        return 0, w
    return left_cut, right_cut


def segmentar_carcaca_grabcut_crop_strip_cut(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    h, w = y.shape
    left_cut, right_cut = detectar_corte_faixas_laterais_claras(y)
    if left_cut <= 0 and right_cut >= w:
        return segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)
    rgb_crop = rgb[:, left_cut:right_cut, :]
    y_crop = y[:, left_cut:right_cut]
    cb_crop = cb[:, left_cut:right_cut]
    cr_crop = cr[:, left_cut:right_cut]
    if rgb_crop.size == 0 or (right_cut - left_cut) < 40:
        return segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)
    mask_crop = segmentar_carcaca_grabcut_crop(rgb_crop, y_crop, cb_crop, cr_crop)
    out = np.zeros((h, w), dtype=bool)
    out[:, left_cut:right_cut] = mask_crop
    return componente_central(out)


def segmentar_carcaca_grabcut_crop_bgmodel_silhueta(
    rgb: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
) -> np.ndarray:
    base_mask = segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)
    if not base_mask.any():
        return base_mask

    h, w = y.shape
    warm = (rgb[..., 0] - rgb[..., 2]) + (0.45 * (rgb[..., 1] - rgb[..., 2]))
    edge = max(8, int(round(w * GRABCUT_CROP_BGMODEL_EDGE_FRAC)))
    left_y = ndi.gaussian_filter1d(np.median(y[:, :edge], axis=1).astype(np.float32), sigma=3.0, mode="nearest")
    right_y = ndi.gaussian_filter1d(np.median(y[:, w - edge:], axis=1).astype(np.float32), sigma=3.0, mode="nearest")
    left_warm = ndi.gaussian_filter1d(
        np.median(warm[:, :edge], axis=1).astype(np.float32), sigma=3.0, mode="nearest"
    )
    right_warm = ndi.gaussian_filter1d(
        np.median(warm[:, w - edge:], axis=1).astype(np.float32), sigma=3.0, mode="nearest"
    )

    local_y_mean = ndi.uniform_filter(y, size=9)
    local_y_mean2 = ndi.uniform_filter(y * y, size=9)
    local_y_std = np.sqrt(np.maximum(local_y_mean2 - (local_y_mean * local_y_mean), 0.0))

    x_coords = np.arange(w, dtype=np.float32)[None, :]
    central = (
        (x_coords >= (w * GRABCUT_CROP_BGMODEL_CENTRAL_X0_FRAC))
        & (x_coords <= (w * GRABCUT_CROP_BGMODEL_CENTRAL_X1_FRAC))
    )
    candidate = central & (
        ((y > (left_y[:, None] + GRABCUT_CROP_BGMODEL_Y_DELTA)) & (warm > (left_warm[:, None] + GRABCUT_CROP_BGMODEL_WARM_DELTA)))
        | ((y > (right_y[:, None] + GRABCUT_CROP_BGMODEL_Y_DELTA)) & (warm > (right_warm[:, None] + GRABCUT_CROP_BGMODEL_WARM_DELTA)))
        | (
            (y > (np.maximum(left_y[:, None], right_y[:, None]) + GRABCUT_CROP_BGMODEL_Y_DELTA + GRABCUT_CROP_BGMODEL_LEFT_RIGHT_EXTRA_Y))
            & (local_y_std > GRABCUT_CROP_BGMODEL_STD_MIN)
        )
        | (
            (warm > (np.maximum(left_warm[:, None], right_warm[:, None]) + GRABCUT_CROP_BGMODEL_WARM_DELTA + GRABCUT_CROP_BGMODEL_LEFT_RIGHT_EXTRA_WARM))
            & (y > GRABCUT_CROP_BGMODEL_MIN_Y)
        )
    )
    candidate = ndi.binary_opening(candidate, iterations=1)
    candidate = ndi.binary_closing(candidate, iterations=2)
    candidate = componente_central(candidate)
    if not candidate.any():
        return base_mask

    row_has = candidate.any(axis=1)
    if int(row_has.sum()) < 8:
        return base_mask

    y_coords = np.arange(h, dtype=np.float32)
    left = np.argmax(candidate, axis=1).astype(np.float32)
    right = (w - 1 - np.argmax(candidate[:, ::-1], axis=1)).astype(np.float32)
    left = np.interp(y_coords, y_coords[row_has], left[row_has]).astype(np.float32)
    right = np.interp(y_coords, y_coords[row_has], right[row_has]).astype(np.float32)
    left = ndi.median_filter(left, size=GRABCUT_CROP_BGMODEL_SIL_MEDIAN, mode="nearest")
    right = ndi.median_filter(right, size=GRABCUT_CROP_BGMODEL_SIL_MEDIAN, mode="nearest")
    left = ndi.gaussian_filter1d(left, sigma=GRABCUT_CROP_BGMODEL_SIL_SIGMA, mode="nearest")
    right = ndi.gaussian_filter1d(right, sigma=GRABCUT_CROP_BGMODEL_SIL_SIGMA, mode="nearest")

    silhueta = (x_coords >= left[:, None]) & (x_coords <= right[:, None]) & row_has[:, None]
    top_keep = int(round(h * GRABCUT_CROP_BGMODEL_TOP_KEEP_FRAC))
    if top_keep > 0:
        silhueta[:top_keep, :] |= base_mask[:top_keep, :]
    silhueta &= ndi.binary_dilation(base_mask, iterations=GRABCUT_CROP_BGMODEL_ENVELOPE_ITER)
    silhueta = ndi.binary_closing(silhueta, iterations=1)
    silhueta = ndi.binary_fill_holes(silhueta)
    silhueta = componente_central(silhueta)
    if not silhueta.any():
        return base_mask

    base_area = float(base_mask.sum())
    refined_area = float(silhueta.sum())
    if refined_area < (base_area * GRABCUT_CROP_BGMODEL_MIN_AREA_KEEP_RATIO):
        return base_mask
    if refined_area > (base_area * GRABCUT_CROP_BGMODEL_MAX_AREA_KEEP_RATIO):
        return base_mask
    return silhueta


def segmentar_carcaca_grabcut_crop_bgmodel_grabcut_fullres(
    rgb: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
) -> np.ndarray:
    if cv2 is None:
        return segmentar_carcaca_grabcut_crop_bgmodel_silhueta(rgb, y, cb, cr)
    h, w = y.shape
    left_precut = int(round(w * GRABCUT_CROP_BGMODEL_PRECUT_LEFT_FRAC))
    right_precut = int(round(w * GRABCUT_CROP_BGMODEL_PRECUT_RIGHT_FRAC))
    crop_x0 = min(max(left_precut, 0), max(w - 40, 0))
    crop_x1 = max(crop_x0 + 40, w - max(right_precut, 0))
    rgb_work = rgb[:, crop_x0:crop_x1, :]
    y_work = y[:, crop_x0:crop_x1]
    cb_work = cb[:, crop_x0:crop_x1]
    cr_work = cr[:, crop_x0:crop_x1]
    if rgb_work.size == 0:
        return segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)

    base_mask_work = segmentar_carcaca_grabcut_crop(rgb_work, y_work, cb_work, cr_work)
    if not base_mask_work.any():
        base_mask = np.zeros((h, w), dtype=bool)
        base_mask[:, crop_x0:crop_x1] = base_mask_work
        return base_mask

    x0, y0, x1, y1 = calcular_bbox_grabcut_crop(rgb_work, y_work)
    x0 = max(0, x0 - 16)
    x1 = min(y_work.shape[1], x1 + 16)
    y0 = 0
    y1 = h

    crop = rgb_work[y0:y1, x0:x1, :].astype(np.uint8)
    y_crop = y_work[y0:y1, x0:x1]
    if crop.size == 0:
        base_mask = np.zeros((h, w), dtype=bool)
        base_mask[:, crop_x0:crop_x1] = base_mask_work
        return base_mask

    ch, cw = y_crop.shape
    warm = (crop[..., 0].astype(np.float32) - crop[..., 2].astype(np.float32)) + (
        0.45 * (crop[..., 1].astype(np.float32) - crop[..., 2].astype(np.float32))
    )
    edge = max(8, int(round(cw * GRABCUT_CROP_BGMODEL_EDGE_FRAC)))
    left_y = ndi.gaussian_filter1d(np.median(y_crop[:, :edge], axis=1).astype(np.float32), sigma=3.0, mode="nearest")
    right_y = ndi.gaussian_filter1d(np.median(y_crop[:, cw - edge:], axis=1).astype(np.float32), sigma=3.0, mode="nearest")
    left_warm = ndi.gaussian_filter1d(np.median(warm[:, :edge], axis=1).astype(np.float32), sigma=3.0, mode="nearest")
    right_warm = ndi.gaussian_filter1d(
        np.median(warm[:, cw - edge:], axis=1).astype(np.float32), sigma=3.0, mode="nearest"
    )
    local_y_mean = ndi.uniform_filter(y_crop, size=9)
    local_y_mean2 = ndi.uniform_filter(y_crop * y_crop, size=9)
    local_y_std = np.sqrt(np.maximum(local_y_mean2 - (local_y_mean * local_y_mean), 0.0))

    x_coords = np.arange(cw, dtype=np.float32)[None, :]
    central = (
        (x_coords >= (cw * GRABCUT_CROP_BGMODEL_CENTRAL_X0_FRAC))
        & (x_coords <= (cw * GRABCUT_CROP_BGMODEL_CENTRAL_X1_FRAC))
    )
    candidate = central & (
        ((y_crop > (left_y[:, None] + GRABCUT_CROP_BGMODEL_Y_DELTA)) & (warm > (left_warm[:, None] + GRABCUT_CROP_BGMODEL_WARM_DELTA)))
        | ((y_crop > (right_y[:, None] + GRABCUT_CROP_BGMODEL_Y_DELTA)) & (warm > (right_warm[:, None] + GRABCUT_CROP_BGMODEL_WARM_DELTA)))
        | (
            (y_crop > (np.maximum(left_y[:, None], right_y[:, None]) + GRABCUT_CROP_BGMODEL_Y_DELTA + GRABCUT_CROP_BGMODEL_LEFT_RIGHT_EXTRA_Y))
            & (local_y_std > GRABCUT_CROP_BGMODEL_STD_MIN)
        )
        | (
            (warm > (np.maximum(left_warm[:, None], right_warm[:, None]) + GRABCUT_CROP_BGMODEL_WARM_DELTA + GRABCUT_CROP_BGMODEL_LEFT_RIGHT_EXTRA_WARM))
            & (y_crop > GRABCUT_CROP_BGMODEL_MIN_Y)
        )
    )
    candidate = ndi.binary_opening(candidate, iterations=1)
    candidate = ndi.binary_closing(candidate, iterations=2)
    candidate = componente_central(candidate)
    if not candidate.any():
        base_mask = np.zeros((h, w), dtype=bool)
        base_mask[:, crop_x0:crop_x1] = base_mask_work
        return base_mask

    gc_mask = np.full((ch, cw), cv2.GC_PR_BGD, dtype=np.uint8)
    border = max(3, int(round(cw * 0.02)))
    gc_mask[:, :border] = cv2.GC_BGD
    gc_mask[:, max(cw - border, 0):] = cv2.GC_BGD
    gc_mask[:2, :] = cv2.GC_BGD
    gc_mask[max(ch - 2, 0):, :] = cv2.GC_BGD
    gc_mask[candidate] = cv2.GC_PR_FGD
    core = ndi.binary_erosion(candidate, iterations=2)
    if core.any():
        gc_mask[core] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(
        crop,
        gc_mask,
        None,
        bgd_model,
        fgd_model,
        GRABCUT_CROP_BGMODEL_FULLRES_ITER,
        cv2.GC_INIT_WITH_MASK,
    )
    crop_mask = np.isin(gc_mask, [cv2.GC_FGD, cv2.GC_PR_FGD])
    crop_mask = ndi.binary_closing(crop_mask, iterations=1)
    crop_mask = ndi.binary_fill_holes(crop_mask)
    crop_mask = componente_central(crop_mask)
    if not crop_mask.any():
        base_mask = np.zeros((h, w), dtype=bool)
        base_mask[:, crop_x0:crop_x1] = base_mask_work
        return base_mask

    base_mask = np.zeros((h, w), dtype=bool)
    base_mask[:, crop_x0:crop_x1] = base_mask_work
    refined = np.zeros((h, w), dtype=bool)
    refined[y0:y1, (crop_x0 + x0):(crop_x0 + x1)] = crop_mask
    refined = componente_central(refined)
    if not refined.any():
        return base_mask

    belly_top = int(round(h * GRABCUT_CROP_BGMODEL_BELLY_TOP_FRAC))
    belly_bottom = int(round(h * GRABCUT_CROP_BGMODEL_BELLY_BOTTOM_FRAC))
    if belly_bottom > belly_top:
        belly_band = np.zeros_like(refined, dtype=bool)
        belly_band[belly_top:belly_bottom, :] = True
        rescue_mask = base_mask & belly_band
        rescue_seed = refined & belly_band
        if rescue_mask.any() and rescue_seed.any():
            belly_grown = ndi.binary_propagation(
                ndi.binary_dilation(rescue_seed, iterations=1),
                mask=ndi.binary_dilation(rescue_mask, iterations=GRABCUT_CROP_BGMODEL_BELLY_PROPAGATE_ITER) | rescue_seed,
            )
            refined |= (belly_grown & belly_band)
            refined = ndi.binary_closing(refined, iterations=1)
            refined = ndi.binary_fill_holes(refined)
            refined = componente_central(refined)

    base_area = float(base_mask.sum())
    refined_area = float(refined.sum())
    if refined_area < (base_area * GRABCUT_CROP_BGMODEL_MIN_AREA_KEEP_RATIO):
        return base_mask
    return refined


def segmentar_carcaca_grabcut_crop_roi_join(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    h, w = y.shape
    pad_rows = int(GRABCUT_CROP_ROI_JOIN_PAD_ROWS)
    mask_join = np.zeros((h, w), dtype=bool)
    for roi in ROI_BANDS:
        top = int(round(h * roi["top_frac"]))
        bottom = int(round(h * roi["bottom_frac"]))
        y0 = max(0, top - pad_rows)
        y1 = min(h, bottom + pad_rows)
        if y1 <= y0:
            continue
        rgb_roi = rgb[y0:y1, :, :]
        y_roi = y[y0:y1, :]
        cb_roi = cb[y0:y1, :]
        cr_roi = cr[y0:y1, :]
        mask_roi = segmentar_carcaca_grabcut_crop(rgb_roi, y_roi, cb_roi, cr_roi)
        if not mask_roi.any():
            continue
        use_top = top - y0
        use_bottom = use_top + (bottom - top)
        mask_join[top:bottom, :] |= mask_roi[use_top:use_bottom, :]

    if not mask_join.any():
        return segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)

    mask_join = ndi.binary_closing(mask_join, iterations=1)
    mask_join = ndi.binary_fill_holes(mask_join)
    mask_join = componente_central(mask_join)
    mask_join = regularizar_mascara_lateral_reduzida(mask_join)
    mask_join = suavizar_silhueta_lateral(mask_join)
    mask_join = componente_central(mask_join)
    if not mask_join.any():
        return segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)
    return mask_join


def precisa_guard_area_min(mask: np.ndarray, heuristic_mask: np.ndarray | None = None) -> bool:
    area_ratio = area_ratio_mask(mask)
    _, bottom_reach, height_cov, _ = candidate_extent_metrics_global(mask)
    if (
        area_ratio < GRABCUT_CROP_AREA_GUARD_MIN_RATIO
        or height_cov < GRABCUT_CROP_AREA_GUARD_MIN_HEIGHT
        or bottom_reach < GRABCUT_CROP_AREA_GUARD_MIN_BOTTOM
    ):
        return True
    if heuristic_mask is not None and heuristic_mask.any():
        if int(mask.sum()) < int(float(heuristic_mask.sum()) * GRABCUT_CROP_AREA_GUARD_TO_HEURISTIC_MIN):
            return True
    return False


def aplicar_dualpass_grabcut_crop(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray, base_mask: np.ndarray) -> np.ndarray:
    if not base_mask.any():
        return base_mask
    area_ratio = area_ratio_mask(base_mask)
    _, _, height_cov, _ = candidate_extent_metrics_global(base_mask)
    if area_ratio >= GRABCUT_CROP_DUALPASS_TRIGGER_AREA and height_cov >= GRABCUT_CROP_DUALPASS_TRIGGER_HEIGHT:
        return base_mask
    ys, xs = np.where(base_mask)
    h, w = base_mask.shape
    pad_x = max(12, int(round(w * GRABCUT_CROP_DUALPASS_PAD_X_FRAC)))
    pad_y = max(8, int(round(h * GRABCUT_CROP_DUALPASS_PAD_Y_FRAC)))
    x0 = max(0, int(xs.min()) - pad_x)
    x1 = min(w, int(xs.max()) + pad_x + 1)
    y0 = max(0, int(ys.min()) - pad_y)
    y1 = min(h, int(ys.max()) + pad_y + 1)
    if x1 - x0 < 40 or y1 - y0 < 80:
        return base_mask
    rgb_crop = rgb[y0:y1, x0:x1]
    y_crop = y[y0:y1, x0:x1]
    cb_crop = cb[y0:y1, x0:x1]
    cr_crop = cr[y0:y1, x0:x1]
    refined_crop = segmentar_carcaca_grabcut_crop(rgb_crop, y_crop, cb_crop, cr_crop)
    if not refined_crop.any():
        return base_mask
    refined = np.zeros_like(base_mask, dtype=bool)
    refined[y0:y1, x0:x1] = refined_crop
    refined = componente_central(refined)
    return escolher_mascara_mais_plausivel([base_mask, refined])


def segmentar_carcaca_por_fundo(rgb: np.ndarray, y: np.ndarray, seed_full: np.ndarray) -> np.ndarray:
    downsample = max(1, int(CARCACA_DOWNSAMPLE))
    rgb_small = rgb[::downsample, ::downsample]
    y_small = y[::downsample, ::downsample]
    seed = seed_full[::downsample, ::downsample] if downsample > 1 else seed_full
    row_has_seed = seed.any(axis=1)
    if not row_has_seed.any():
        return seed_full

    r, g, b = rgb_small[..., 0], rgb_small[..., 1], rgb_small[..., 2]
    warm = (r - b) + (0.45 * (g - b))
    left = np.argmax(seed, axis=1).astype(np.float32)
    right = (seed.shape[1] - 1 - np.argmax(seed[:, ::-1], axis=1)).astype(np.float32)
    left[~row_has_seed] = np.nan
    right[~row_has_seed] = np.nan
    y_coords = np.arange(seed.shape[0], dtype=np.float32)
    left = np.interp(y_coords, y_coords[row_has_seed], left[row_has_seed]).astype(np.float32)
    right = np.interp(y_coords, y_coords[row_has_seed], right[row_has_seed]).astype(np.float32)
    center = ndi.gaussian_filter1d((left + right) * 0.5, sigma=CARCACA_BG_CENTER_SIGMA, mode="nearest")

    edge = max(6, int(round(seed.shape[1] * CARCACA_BG_EDGE_FRAC)))
    bg_y = np.median(np.concatenate([y_small[:, :edge], y_small[:, -edge:]], axis=1), axis=1)
    bg_warm = np.median(np.concatenate([warm[:, :edge], warm[:, -edge:]], axis=1), axis=1)
    foreground = (
        ((y_small > (bg_y[:, None] + CARCACA_BG_Y_DELTA_MIN)) | (warm > (bg_warm[:, None] + CARCACA_BG_WARM_DELTA_MIN)))
        & (y_small > CARCACA_BG_MIN_Y)
    )
    border = max(1, int(seed.shape[1] * 0.02))
    foreground[:, :border] = False
    foreground[:, seed.shape[1] - border:] = False

    x_coords = np.arange(seed.shape[1], dtype=np.float32)
    half_width = max(CARCACA_BG_WINDOW_HALF_MIN, seed.shape[1] * CARCACA_BG_WINDOW_HALF_FRAC)
    window = np.abs(x_coords - center[:, None]) <= half_width
    carcaca = crescer_mascara_conectada(seed, foreground & window, dilation_iterations=1)
    if not carcaca.any():
        return seed_full
    return resize_mask_nearest(carcaca, y.shape) if downsample > 1 else carcaca


def segmentar_carcaca_heuristica(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    if detectar_visualizacao_lateral(rgb, y):
        carcaca = segmentar_carcaca_visualizacao_lateral(rgb, y)
        if carcaca.any():
            return carcaca

    carcaca = segmentar_carcaca_fast_pass(
        rgb,
        y,
        downsample=CARCACA_DOWNSAMPLE,
        tissue_warm_min=CARCACA_FAST_TISSUE_WARM_MIN,
        broad_warm_min=CARCACA_FAST_BROAD_WARM_MIN,
        broad_bright_warm_min=CARCACA_FAST_BROAD_BRIGHT_WARM_MIN,
        right_margin_top=4.5,
        right_margin_bottom=7.0,
        roi_iters=4,
        central_left_frac=0.08,
        central_right_frac=0.90,
    )
    if mascara_carcaca_ruim(carcaca):
        carcaca = segmentar_carcaca_fast_pass(
            rgb,
            y,
            downsample=CARCACA_DOWNSAMPLE,
            tissue_warm_min=CARCACA_FAST_FALLBACK_TISSUE_WARM_MIN,
            broad_warm_min=CARCACA_FAST_FALLBACK_BROAD_WARM_MIN,
            broad_bright_warm_min=CARCACA_FAST_FALLBACK_BROAD_BRIGHT_WARM_MIN,
            right_margin_top=CARCACA_FAST_FALLBACK_RIGHT_MARGIN_TOP,
            right_margin_bottom=CARCACA_FAST_FALLBACK_RIGHT_MARGIN_BOTTOM,
            roi_iters=CARCACA_FAST_FALLBACK_ROI_ITERS,
            central_left_frac=CARCACA_FAST_FALLBACK_CENTRAL_LEFT_FRAC,
            central_right_frac=CARCACA_FAST_FALLBACK_CENTRAL_RIGHT_FRAC,
    )
    if mascara_carcaca_ruim(carcaca):
        carcaca = segmentar_carcaca_por_fundo(rgb, y, carcaca)
    carcaca = expandir_carcaca_recall(rgb, y, carcaca)
    carcaca = refinar_carcaca_por_roi(rgb, y, carcaca)
    carcaca = componente_central(carcaca)
    carcaca = suavizar_contorno_carcaca(carcaca)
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
    return suavizar_contorno_carcaca(carcaca)


def segmentar_carcaca_grabcut_crop(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    if cv2 is None:
        return segmentar_carcaca_heuristica(rgb, y, cb, cr)

    h, w = y.shape
    x0, y0, x1, y1 = calcular_bbox_grabcut_crop(rgb, y)
    x0 = max(0, x0 - int(GRABCUT_CROP_PAD_X))
    x1 = min(w, x1 + int(GRABCUT_CROP_PAD_X))
    y0 = 0
    y1 = h
    crop = rgb[y0:y1, x0:x1].astype(np.uint8)
    if crop.size == 0:
        return np.zeros_like(y, dtype=bool)

    ch, cw = crop.shape[:2]
    downsample = max(1, int(GRABCUT_CROP_DOWNSAMPLE))
    small = cv2.resize(
        crop,
        (max(8, cw // downsample), max(8, ch // downsample)),
        interpolation=cv2.INTER_AREA,
    )
    hs, ws = small.shape[:2]
    small_rgb = small.astype(np.float32)
    small_ycbcr = np.asarray(Image.fromarray(small, mode="RGB").convert("YCbCr"), dtype=np.float32)
    small_y = small_ycbcr[..., 0]
    small_warm = (small_rgb[..., 0] - small_rgb[..., 2]) + (0.45 * (small_rgb[..., 1] - small_rgb[..., 2]))
    small_y_mean = ndi.uniform_filter(small_y, size=5)
    small_y_mean2 = ndi.uniform_filter(small_y * small_y, size=5)
    small_y_std = np.sqrt(np.maximum(small_y_mean2 - (small_y_mean * small_y_mean), 0.0))
    small_y_grad = np.hypot(ndi.sobel(small_y, axis=0), ndi.sobel(small_y, axis=1))

    def finalize_candidate(crop_mask: np.ndarray) -> np.ndarray:
        carcaca = np.zeros((h, w), dtype=bool)
        carcaca[y0:y1, x0:x1] = crop_mask
        return componente_maior(carcaca)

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
            "std_tol": std_tol,
            "grad_tol": grad_tol,
        }
        return plate_bg, plate_like_soft, stats

    plate_bg, plate_like_soft, plate_stats = estimate_plate_background()
    plate_like_soft_crop = cv2.resize(
        plate_like_soft.astype(np.uint8) * 255,
        (cw, ch),
        interpolation=cv2.INTER_NEAREST,
    ) > 0

    def build_foreground_seed() -> np.ndarray:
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
        core &= central & ~plate_bg
        core = ndi.binary_opening(core, iterations=1)
        core = componente_central(core)
        if not core.any():
            fallback = central & ~plate_bg & (small_y > max(34.0, plate_stats["y_med"] - 8.0))
            fallback = ndi.binary_opening(fallback, iterations=1)
            return componente_central(fallback)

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

        support = (central & ~plate_bg) & (small_y > np.maximum(34.0, y_thr))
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
        return componente_central(seed)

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
        left_touch, right_touch = mask_touch_ratio(mask)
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
        if area_ratio > GRABCUT_CROP_OVER_AREA_MAX:
            score -= 2.2 * max(0.0, left_touch - GRABCUT_CROP_OVER_LEFT_TOUCH_MIN)
            score -= 0.6 * max(0.0, right_touch - 0.12)
        if width_cov > GRABCUT_CROP_OVER_WIDTH_MIN and left_touch > GRABCUT_CROP_OVER_LEFT_TOUCH_MIN:
            score -= 0.9 * (width_cov - GRABCUT_CROP_OVER_WIDTH_MIN)
        return score

    def candidate_extent_metrics(mask: np.ndarray) -> tuple[float, float, float, float]:
        if not mask.any():
            return 1.0, 0.0, 0.0, 0.0
        ys, xs = np.where(mask)
        top = float(ys.min()) / max(1.0, float(h))
        bottom = float(ys.max() + 1) / max(1.0, float(h))
        height_cov = float(ys.max() - ys.min() + 1) / max(1.0, float(h))
        width_cov = float(xs.max() - xs.min() + 1) / max(1.0, float(w))
        return top, bottom, height_cov, width_cov

    def refinar_recall(mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            return mask
        refined = expandir_carcaca_recall(rgb, y, mask)
        refined = componente_central(refined)
        if not refined.any():
            return mask
        area_ratio = float(refined.sum()) / max(1.0, float(h * w))
        _, right_touch = mask_touch_ratio(refined)
        refined_score = score_candidate(refined)
        base_score = score_candidate(mask)
        if area_ratio > 0.70 or right_touch > 0.24 or refined_score < (base_score - 0.25):
            return mask
        return refined

    def remover_artefatos_placa(mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            return mask
        base_area = int(mask.sum())
        crop_mask = mask[y0:y1, x0:x1].copy()
        if crop_mask.size == 0:
            return mask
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
        cleaned = componente_central(cleaned)
        if int(cleaned.sum()) < int(base_area * 0.58):
            return mask
        return cleaned if cleaned.any() else mask

    def run_grabcut_mask_seed(seed_mask: np.ndarray) -> np.ndarray:
        if not seed_mask.any():
            return np.zeros((h, w), dtype=bool)
        gc_mask = np.full((hs, ws), cv2.GC_PR_BGD, dtype=np.uint8)
        border = 2
        gc_mask[:border, :] = cv2.GC_BGD
        gc_mask[-border:, :] = cv2.GC_BGD
        gc_mask[:, :border] = cv2.GC_BGD
        gc_mask[:, -border:] = cv2.GC_BGD
        gc_mask[:, int(ws * 0.94):] = cv2.GC_BGD
        gc_mask[plate_bg & ~seed_mask] = cv2.GC_BGD
        gc_mask[seed_mask] = cv2.GC_PR_FGD
        core = ndi.binary_erosion(seed_mask, iterations=2)
        if core.any():
            gc_mask[core] = cv2.GC_FGD
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(
            small,
            gc_mask,
            None,
            bgd_model,
            fgd_model,
            GRABCUT_CROP_SEED_ITERATIONS,
            cv2.GC_INIT_WITH_MASK,
        )
        crop_mask = np.isin(gc_mask, [cv2.GC_FGD, cv2.GC_PR_FGD])
        crop_mask = componente_maior(crop_mask)
        crop_mask = cv2.resize(
            crop_mask.astype(np.uint8) * 255,
            (cw, ch),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
        return finalize_candidate(crop_mask)

    best_mask = run_grabcut_mask_seed(build_foreground_seed())
    best_score = score_candidate(best_mask)

    cleaned_mask = remover_artefatos_placa(best_mask)
    cleaned_score = score_candidate(cleaned_mask)
    if cleaned_score >= (best_score - 0.18):
        best_mask = cleaned_mask
        best_score = cleaned_score

    _, bottom_reach, height_cov, _ = candidate_extent_metrics(best_mask)
    area_ratio = float(best_mask.sum()) / max(1.0, float(h * w))
    if bottom_reach < 0.82 or height_cov < 0.70 or area_ratio < 0.30:
        refined_mask = refinar_recall(best_mask)
        refined_score = score_candidate(refined_mask)
        _, refined_bottom, refined_height_cov, _ = candidate_extent_metrics(refined_mask)
        improved_extent = (refined_bottom >= (bottom_reach + 0.08)) or (refined_height_cov >= (height_cov + 0.08))
        if improved_extent and refined_score >= (best_score - 0.22):
            best_mask = refined_mask
            best_score = refined_score

    collapsed_area_ratio = float(best_mask.sum()) / max(1.0, float(h * w))
    needs_plausibility_check = collapsed_area_ratio < 0.18 or best_score < 6.7
    if needs_plausibility_check:
        heuristic_mask = segmentar_carcaca_heuristica(rgb, y, cb, cr)
        heuristic_area = float(heuristic_mask.sum())
        crop_to_heuristic_ratio = float(best_mask.sum()) / max(heuristic_area, 1.0)
        if heuristic_area > 0.0 and crop_to_heuristic_ratio < 0.58:
            fallback_mask = segmentar_carcaca_grabcut(rgb, y, cb, cr)
            fallback_score = score_candidate(fallback_mask)
            if fallback_score >= (best_score - 0.05):
                best_mask = fallback_mask
                best_score = fallback_score

    _, _, _, width_cov = candidate_extent_metrics(best_mask)
    left_touch, _ = mask_touch_ratio(best_mask)
    area_ratio = float(best_mask.sum()) / max(1.0, float(h * w))
    if (
        area_ratio > GRABCUT_CROP_OVER_AREA_MAX
        and left_touch > GRABCUT_CROP_OVER_LEFT_TOUCH_MIN
        and width_cov > GRABCUT_CROP_OVER_WIDTH_MIN
    ):
        seed4_mask = np.zeros_like(best_mask, dtype=bool)
        if cv2 is not None:
            cv2.setRNGSeed(GRABCUT_CROP_ALT_SEED)
            seed4_mask = run_grabcut_mask_seed(build_foreground_seed())
        if seed4_mask.any():
            seed4_score = score_candidate(seed4_mask)
            seed4_area_ratio = float(seed4_mask.sum()) / max(1.0, float(h * w))
            seed4_left_touch, _ = mask_touch_ratio(seed4_mask)
            _, seed4_bottom, seed4_height_cov, seed4_width_cov = candidate_extent_metrics(seed4_mask)
            seed4_more_plausible = (
                seed4_area_ratio <= (area_ratio - 0.03)
                and seed4_left_touch < left_touch
                and seed4_width_cov <= width_cov
                and seed4_area_ratio >= 0.28
                and seed4_height_cov >= 0.74
                and seed4_bottom >= 0.82
            )
            if seed4_more_plausible:
                best_mask = seed4_mask
                best_score = seed4_score
                area_ratio = seed4_area_ratio
                left_touch = seed4_left_touch
                width_cov = seed4_width_cov

        heuristic_mask = segmentar_carcaca_heuristica(rgb, y, cb, cr)
        if heuristic_mask.any():
            heuristic_score = score_candidate(heuristic_mask)
            heuristic_area_ratio = float(heuristic_mask.sum()) / max(1.0, float(h * w))
            heuristic_left_touch, _ = mask_touch_ratio(heuristic_mask)
            heuristic_width_cov = candidate_extent_metrics(heuristic_mask)[3]
            heuristic_more_plausible = (
                heuristic_area_ratio <= (area_ratio - 0.03)
                and heuristic_left_touch <= left_touch
                and heuristic_width_cov <= width_cov
            )
            if heuristic_more_plausible and heuristic_score >= (best_score - GRABCUT_CROP_OVER_SCORE_TOL):
                best_mask = heuristic_mask
                best_score = heuristic_score

    return suavizar_contorno_carcaca(best_mask)


def segmentar_carcaca(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    return segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)


def mascara_apta_refino_leve(mask: np.ndarray) -> bool:
    ys, xs = np.where(mask)
    if xs.size == 0:
        return False
    h, w = mask.shape
    bbox_h = int(ys.max() - ys.min() + 1)
    bbox_w = int(xs.max() - xs.min() + 1)
    area_ratio = float(mask.sum()) / float(h * w)
    return (
        area_ratio >= 0.38
        and area_ratio <= CARCACA_REFINO_LEVE_AREA_MAX
        and (bbox_h / max(1, h)) >= 0.88
        and (bbox_w / max(1, w)) <= 0.90
    )


def calcular_roi_refino_leve(mask: np.ndarray) -> dict[str, np.ndarray | int] | None:
    if not mask.any():
        return None
    h, w = mask.shape
    row_has = mask.any(axis=1)
    ys = np.flatnonzero(row_has)
    if ys.size == 0:
        return None

    left = np.argmax(mask, axis=1).astype(np.float32)
    right = (w - 1 - np.argmax(mask[:, ::-1], axis=1)).astype(np.float32)
    left[~row_has] = np.nan
    right[~row_has] = np.nan
    y_coords = np.arange(h, dtype=np.float32)
    left = np.interp(y_coords, y_coords[row_has], left[row_has]).astype(np.float32)
    right = np.interp(y_coords, y_coords[row_has], right[row_has]).astype(np.float32)
    left = ndi.median_filter(left, size=19, mode="nearest")
    right = ndi.median_filter(right, size=19, mode="nearest")
    body_h = ys[-1] - ys[0] + 1
    dorsal_top = ys[0] + int(round(body_h * CARCACA_REFINO_DORSO_TOP_FRAC))
    dorsal_bottom = ys[0] + int(round(body_h * CARCACA_REFINO_DORSO_BOTTOM_FRAC))
    if dorsal_bottom <= dorsal_top:
        return None

    dorsal_slice = slice(max(ys[0], dorsal_top), min(ys[-1] + 1, dorsal_bottom + 1))
    left_band = left[dorsal_slice]
    right_band = right[dorsal_slice]
    if left_band.size == 0 or right_band.size == 0:
        return None

    x0 = max(0, int(np.floor(np.nanmin(left_band) - CARCACA_REFINO_LEFT_MARGIN_MID - CARCACA_REFINO_ROI_PAD_X)))
    x1 = min(w, int(np.ceil(np.nanmax(right_band) + CARCACA_REFINO_RIGHT_MARGIN_MID + CARCACA_REFINO_ROI_PAD_X + 1.0)))
    y0 = max(0, dorsal_top - CARCACA_REFINO_ROI_PAD_Y)
    y1 = min(h, dorsal_bottom + CARCACA_REFINO_ROI_PAD_Y + 1)
    if x1 <= x0 or y1 <= y0:
        return None

    return {
        "y0": y0,
        "y1": y1,
        "x0": x0,
        "x1": x1,
        "top": int(ys[0]),
        "body_h": body_h,
        "left": left,
        "right": right,
    }


def expandir_tecido_conectado_refino_leve(
    rgb: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    left_warm: np.ndarray,
    right_limit: np.ndarray,
    roi: dict[str, np.ndarray | int],
) -> np.ndarray:
    if not mask.any():
        return mask

    y0 = int(roi["y0"])
    y1 = int(roi["y1"])
    x0 = int(roi["x0"])
    x1 = int(roi["x1"])
    top = int(roi["top"])
    body_h = int(roi["body_h"])
    left = roi["left"]
    right = roi["right"]

    mask_roi = mask[y0:y1, x0:x1]
    if not mask_roi.any():
        return mask

    rgb_roi = rgb[y0:y1, x0:x1]
    y_roi = y[y0:y1, x0:x1]
    warm = (rgb_roi[..., 0] - rgb_roi[..., 2]) + (0.45 * (rgb_roi[..., 1] - rgb_roi[..., 2]))
    y_mean = ndi.uniform_filter(y_roi, size=9)
    y_mean2 = ndi.uniform_filter(y_roi * y_roi, size=9)
    y_std = np.sqrt(np.maximum(y_mean2 - (y_mean * y_mean), 0.0))
    y_grad = np.hypot(ndi.sobel(y_roi, axis=0), ndi.sobel(y_roi, axis=1))

    inner_ring = mask_roi & ~ndi.binary_erosion(mask_roi, iterations=CARCACA_REFINO_INNER_EROSION)
    if not inner_ring.any():
        return mask
    warm_min = float(np.percentile(warm[inner_ring], 20))
    std_min = float(np.percentile(y_std[inner_ring], 20))
    grad_min = float(np.percentile(y_grad[inner_ring], 20))
    y_min = float(np.percentile(y_roi[inner_ring], 10))

    roi_h, roi_w = mask_roi.shape
    x_coords = np.arange(roi_w, dtype=np.float32)[None, :]
    y_coords = np.arange(y0, y1, dtype=np.float32)
    upper = top + int(round(body_h * 0.24))
    margin_left = np.where(y_coords < upper, CARCACA_REFINO_LEFT_MARGIN_TOP, CARCACA_REFINO_LEFT_MARGIN_MID)
    margin_right = np.where(y_coords < upper, CARCACA_REFINO_RIGHT_MARGIN_TOP, CARCACA_REFINO_RIGHT_MARGIN_MID)
    left_roi = left[y0:y1] - float(x0)
    right_roi = right[y0:y1] - float(x0)
    right_limit_roi = np.clip(right_limit[y0:y1] - float(x0), 0.0, float(roi_w - 1))
    envelope = (x_coords >= (left_roi - margin_left)[:, None]) & (x_coords <= (right_roi + margin_right)[:, None])
    envelope &= x_coords <= (right_limit_roi[:, None] - 3.0)

    warm_thr = np.maximum(warm_min, left_warm[y0:y1, None] - 4.0)
    std_thr = max(3.8, std_min * 0.90)
    grad_thr = max(10.0, grad_min * 0.92)
    candidates = envelope & (y_roi > max(40.0, y_min - 18.0))
    candidates &= (
        ((warm >= warm_thr) & (y_std >= std_thr))
        | (y_grad >= grad_thr)
        | ((warm >= (warm_min + 3.0)) & (y_roi >= (y_min - 8.0)))
    )
    candidates[:, : max(4, int(round(roi_w * 0.015)))] = False
    candidates[:, max(roi_w - 4, 0):] = False

    grown = ndi.binary_dilation(mask_roi, iterations=2)
    grown = ndi.binary_propagation(grown, mask=(candidates | grown))
    grown = ndi.binary_closing(grown, iterations=1)
    grown = ndi.binary_fill_holes(grown)

    refinada = mask.copy()
    refinada[y0:y1, x0:x1] = grown
    return refinada


def regularizar_topo_lateral_refino_leve(mask: np.ndarray) -> np.ndarray:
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
    return componente_central(out)


def segmentar_carcaca_grabcut_crop_refino_leve(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    carcaca = segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)
    if not ENABLE_CARCACA_REFINO_LEVE:
        return carcaca
    if not carcaca.any():
        return carcaca
    if not mascara_apta_refino_leve(carcaca):
        return carcaca
    roi = calcular_roi_refino_leve(carcaca)
    if roi is None:
        return carcaca

    base_area = int(carcaca.sum())
    _, right_y, left_warm = calcular_medianas_laterais_por_linha(rgb, y)
    right_limit = calcular_limite_faixa_clara_direita(y, right_y)
    refinada = expandir_tecido_conectado_refino_leve(rgb, y, carcaca, left_warm, right_limit, roi)
    if not refinada.any():
        return carcaca
    if np.array_equal(refinada, carcaca):
        return carcaca
    if refinada[:, max(int(round(refinada.shape[1] * CARCACA_LATERAL_RIGHT_STRIPE_SEED_FRAC)), 0):].any():
        refinada = remover_faixa_clara_direita(refinada, y, right_y)
    refinada = regularizar_topo_lateral_refino_leve(refinada)
    refinada = regularizar_mascara_lateral_reduzida(refinada)
    refinada = suavizar_silhueta_lateral(refinada)
    refinada = componente_central(refinada)
    if not refinada.any():
        return carcaca

    refined_area = int(refinada.sum())
    area_gain = refined_area / max(1.0, float(base_area))
    if area_gain < 0.98 or area_gain > CARCACA_REFINO_AREA_GAIN_MAX:
        return carcaca
    return refinada


def segmentar_carcaca_grabcut_crop_area_min(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    base_mask = segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)
    heuristic_mask = segmentar_carcaca_heuristica(rgb, y, cb, cr)
    if not precisa_guard_area_min(base_mask, heuristic_mask):
        return base_mask
    fallback_grabcut = segmentar_carcaca_grabcut(rgb, y, cb, cr)
    return escolher_mascara_mais_plausivel([base_mask, heuristic_mask, fallback_grabcut])


def segmentar_carcaca_grabcut_crop_bottom_clamp(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    base_mask = segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)
    clamped = clamp_fundo_inferior_carcaca(base_mask)
    return escolher_mascara_mais_plausivel([base_mask, clamped])


def segmentar_carcaca_grabcut_crop_mid_lateral_clamp(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    base_mask = segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)
    clamped = clamp_lateral_meio_carcaca(base_mask)
    return escolher_mascara_mais_plausivel([base_mask, clamped])


def segmentar_carcaca_grabcut_crop_strip_cut_wrapper(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    return segmentar_carcaca_grabcut_crop_strip_cut(rgb, y, cb, cr)


def segmentar_carcaca_grabcut_crop_bgmodel_silhueta_wrapper(
    rgb: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
) -> np.ndarray:
    return segmentar_carcaca_grabcut_crop_bgmodel_silhueta(rgb, y, cb, cr)


def segmentar_carcaca_grabcut_crop_bgmodel_grabcut_fullres_wrapper(
    rgb: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
) -> np.ndarray:
    return segmentar_carcaca_grabcut_crop_bgmodel_grabcut_fullres(rgb, y, cb, cr)


def segmentar_carcaca_grabcut_crop_roi_join_wrapper(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    return segmentar_carcaca_grabcut_crop_roi_join(rgb, y, cb, cr)


def segmentar_carcaca_grabcut_crop_dualpass(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    base_mask = segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)
    dualpass_mask = aplicar_dualpass_grabcut_crop(rgb, y, cb, cr, base_mask)
    return escolher_mascara_mais_plausivel([base_mask, dualpass_mask])


def segmentar_carcaca_grabcut_crop_top_bottom_refino(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    base_mask = segmentar_carcaca_grabcut_crop_dualpass(rgb, y, cb, cr)
    refined = refinar_carcaca_por_roi(rgb, y, base_mask)
    refined = regularizar_topo_lateral_refino_leve(refined)
    refined = clamp_fundo_inferior_carcaca(refined)
    refined = regularizar_mascara_lateral_reduzida(refined)
    refined = suavizar_silhueta_lateral(refined)
    refined = componente_central(refined)
    if not refined.any():
        return base_mask
    return escolher_mascara_mais_plausivel([base_mask, refined])


def segmentar_carcaca_por_metodo(
    metodo: str,
    rgb: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
) -> np.ndarray:
    if metodo == "heuristica":
        return segmentar_carcaca_heuristica(rgb, y, cb, cr)
    if metodo == "grabcut":
        return segmentar_carcaca_grabcut(rgb, y, cb, cr)
    if metodo == "grabcut_crop":
        return segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)
    if metodo == "grabcut_crop_refino_leve":
        return segmentar_carcaca_grabcut_crop_refino_leve(rgb, y, cb, cr)
    if metodo == "grabcut_crop_area_min":
        return segmentar_carcaca_grabcut_crop_area_min(rgb, y, cb, cr)
    if metodo == "grabcut_crop_bottom_clamp":
        return segmentar_carcaca_grabcut_crop_bottom_clamp(rgb, y, cb, cr)
    if metodo == "grabcut_crop_mid_lateral_clamp":
        return segmentar_carcaca_grabcut_crop_mid_lateral_clamp(rgb, y, cb, cr)
    if metodo == "grabcut_crop_strip_cut":
        return segmentar_carcaca_grabcut_crop_strip_cut_wrapper(rgb, y, cb, cr)
    if metodo == "grabcut_crop_bgmodel_silhueta":
        return segmentar_carcaca_grabcut_crop_bgmodel_silhueta_wrapper(rgb, y, cb, cr)
    if metodo == "grabcut_crop_bgmodel_grabcut_fullres":
        return segmentar_carcaca_grabcut_crop_bgmodel_grabcut_fullres_wrapper(rgb, y, cb, cr)
    if metodo == "grabcut_crop_roi_join":
        return segmentar_carcaca_grabcut_crop_roi_join_wrapper(rgb, y, cb, cr)
    if metodo == "grabcut_crop_dualpass":
        return segmentar_carcaca_grabcut_crop_dualpass(rgb, y, cb, cr)
    if metodo == "grabcut_crop_top_bottom_refino":
        return segmentar_carcaca_grabcut_crop_top_bottom_refino(rgb, y, cb, cr)
    raise ValueError(f"Metodo de carcaca invalido: {metodo}")


def segmentar_gordura(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray, carcaca: np.ndarray) -> np.ndarray:
    if not carcaca.any():
        return np.zeros_like(carcaca, dtype=bool)

    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    chroma_l1 = np.abs(cb - 128.0) + np.abs(cr - 128.0)
    red_delta = cr - cb
    rg = r - g
    gb = g - b
    max_channel = np.maximum(np.maximum(r, g), b)
    min_channel = np.minimum(np.minimum(r, g), b)
    channel_range = max_channel - min_channel
    sat_norm = channel_range / np.maximum(max_channel, 1.0)
    hsv_v = max_channel / 255.0
    hls_l = ((max_channel + min_channel) * 0.5) / 255.0
    lab_l, lab_b = rgb_to_lab_l_b(rgb)
    local_mean_y = ndi.uniform_filter(y, size=FAT_LOCAL_MEAN_SIZE)
    local_bright = y - local_mean_y

    def robust_norm(channel: np.ndarray) -> np.ndarray:
        valores = channel[carcaca]
        low = float(np.quantile(valores, 0.02))
        high = float(np.quantile(valores, 0.98))
        if high <= low:
            high = low + 1.0
        return np.clip((channel - low) / (high - low), 0.0, 1.0)

    y_norm = robust_norm(y)
    lab_l_norm = robust_norm(lab_l)
    hsv_v_norm = robust_norm(hsv_v)
    hls_l_norm = robust_norm(hls_l)
    chroma_score = 1.0 - np.clip(chroma_l1 / FAT_SCORE_CHROMA_SCALE, 0.0, 1.0)
    red_score = 1.0 - np.clip(np.maximum(red_delta, 0.0) / FAT_SCORE_REDELTA_SCALE, 0.0, 1.0)
    local_score = np.clip((local_bright + FAT_SCORE_LOCAL_SHIFT) / FAT_SCORE_LOCAL_SCALE, 0.0, 1.0)
    sat_score = 1.0 - np.clip(sat_norm / FAT_SCORE_SAT_SCALE, 0.0, 1.0)

    score = (
        (FAT_SCORE_LAB_L_WEIGHT * lab_l_norm)
        + (FAT_SCORE_Y_WEIGHT * y_norm)
        + (FAT_SCORE_HSV_V_WEIGHT * hsv_v_norm)
        + (FAT_SCORE_HLS_L_WEIGHT * hls_l_norm)
        + (FAT_SCORE_CHROMA_WEIGHT * chroma_score)
        + (FAT_SCORE_RED_WEIGHT * red_score)
        + (FAT_SCORE_LOCAL_WEIGHT * local_score)
        + (FAT_SCORE_SAT_WEIGHT * sat_score)
    )
    score[~carcaca] = 0.0
    score = ndi.gaussian_filter(score, sigma=1.0)
    score[~carcaca] = 0.0

    red_meat = carcaca & (
        (
            (red_delta > FAT_RED_MEAT_REDELTA_MIN)
            | ((rg > FAT_RED_MEAT_RG_MIN) & (gb < FAT_RED_MEAT_GB_MAX))
        )
        & (sat_norm > FAT_RED_MEAT_SAT_MIN)
        & (y < FAT_RED_MEAT_Y_MAX)
    )
    candidatos = carcaca & ~red_meat
    if not candidatos.any():
        candidatos = carcaca.copy()

    support_quantile = np.quantile(score[candidatos], FAT_SCORE_SUPPORT_QUANTILE)
    seed_quantile = np.quantile(score[candidatos], FAT_SCORE_SEED_QUANTILE)
    seed = candidatos & (score >= seed_quantile)
    if not seed.any():
        seed_quantile = np.quantile(score[candidatos], max(FAT_SCORE_MIN_SEED_QUANTILE, FAT_SCORE_SEED_QUANTILE - 0.06))
        seed = candidatos & (score >= seed_quantile)
    support = candidatos & (score >= support_quantile)
    beige_rescue = candidatos & (y >= FAT_BEIGE_RESCUE_Y_MIN)
    beige_rescue &= chroma_l1 <= FAT_BEIGE_RESCUE_CHROMA_MAX
    beige_rescue &= red_delta <= FAT_BEIGE_RESCUE_REDELTA_MAX
    beige_rescue &= sat_norm <= FAT_BEIGE_RESCUE_SAT_MAX
    beige_rescue = ndi.binary_opening(beige_rescue, iterations=1)
    if beige_rescue.any() and seed.any():
        near_seed = ndi.binary_dilation(seed, iterations=FAT_BEIGE_RESCUE_DILATION)
        support |= beige_rescue & near_seed
    if not support.any():
        support = candidatos.copy()
    seed = ndi.binary_closing(seed, iterations=1)
    support = ndi.binary_closing(support | seed, iterations=1)
    gordura = ndi.binary_propagation(seed, mask=support)
    gordura = ndi.binary_closing(gordura, iterations=FAT_CLOSE_ITERATIONS)
    gordura = ndi.binary_fill_holes(gordura)
    yellow_rescue = candidatos.copy()
    yellow_rescue &= lab_b >= np.quantile(lab_b[candidatos], FAT_YELLOW_RESCUE_LAB_B_QUANTILE)
    yellow_rescue &= lab_l >= np.quantile(lab_l[candidatos], FAT_YELLOW_RESCUE_LAB_L_QUANTILE)
    yellow_rescue &= y >= np.quantile(y[candidatos], FAT_YELLOW_RESCUE_Y_QUANTILE)
    yellow_rescue &= (
        (hsv_v >= np.quantile(hsv_v[candidatos], FAT_YELLOW_RESCUE_HSV_V_QUANTILE))
        | (hls_l >= np.quantile(hls_l[candidatos], FAT_YELLOW_RESCUE_HLS_L_QUANTILE))
    )
    yellow_rescue &= sat_norm <= FAT_YELLOW_RESCUE_SAT_MAX
    yellow_rescue &= red_delta <= FAT_YELLOW_RESCUE_REDELTA_MAX
    yellow_rescue &= local_bright >= FAT_YELLOW_RESCUE_LOCAL_MIN
    yellow_rescue = filtrar_componentes(ndi.binary_opening(yellow_rescue, iterations=1), min_area=FAT_YELLOW_RESCUE_MIN_COMPONENT_AREA)
    if yellow_rescue.any() and gordura.any():
        yellow_connected = componentes_que_tocam_referencia(
            yellow_rescue,
            gordura,
            dilation=FAT_YELLOW_RESCUE_DILATION,
        )
        if yellow_connected.any():
            gordura |= yellow_connected
            gordura = ndi.binary_closing(gordura, iterations=FAT_CLOSE_ITERATIONS)
            gordura = ndi.binary_fill_holes(gordura)
    if yellow_rescue.any():
        gordura |= yellow_rescue
        gordura = ndi.binary_closing(gordura, iterations=FAT_CLOSE_ITERATIONS)
        gordura = ndi.binary_fill_holes(gordura)
    multi_ycbcr = candidatos.copy()
    multi_ycbcr &= y >= np.quantile(y[candidatos], FAT_MULTI_RESCUE_Y_QUANTILE)
    multi_ycbcr &= chroma_l1 <= np.quantile(chroma_l1[candidatos], FAT_MULTI_RESCUE_CHROMA_QUANTILE)
    multi_ycbcr &= red_delta <= np.quantile(red_delta[candidatos], FAT_MULTI_RESCUE_REDELTA_QUANTILE)
    multi_hsv = candidatos.copy()
    multi_hsv &= hsv_v >= np.quantile(hsv_v[candidatos], FAT_MULTI_RESCUE_HSV_V_QUANTILE)
    multi_hsv &= sat_norm <= np.quantile(sat_norm[candidatos], FAT_MULTI_RESCUE_SAT_QUANTILE)
    multi_hls = candidatos.copy()
    multi_hls &= hls_l >= np.quantile(hls_l[candidatos], FAT_MULTI_RESCUE_HLS_L_QUANTILE)
    multi_hls &= sat_norm <= np.quantile(sat_norm[candidatos], FAT_MULTI_RESCUE_SAT_QUANTILE)
    multi_lab = candidatos.copy()
    multi_lab &= lab_l >= np.quantile(lab_l[candidatos], FAT_MULTI_RESCUE_LAB_L_QUANTILE)
    multi_lab &= lab_b >= np.quantile(lab_b[candidatos], FAT_MULTI_RESCUE_LAB_B_QUANTILE)
    multi_space_rescue = filtrar_componentes(
        ndi.binary_opening(multi_ycbcr | multi_hsv | multi_hls | multi_lab, iterations=1),
        min_area=FAT_MULTI_RESCUE_MIN_COMPONENT_AREA,
    )
    if multi_space_rescue.any():
        gordura |= multi_space_rescue
        gordura = ndi.binary_closing(gordura, iterations=FAT_CLOSE_ITERATIONS)
        gordura = ndi.binary_fill_holes(gordura)
    diffuse_support = candidatos.copy()
    diffuse_support &= y >= np.quantile(y[candidatos], FAT_DIFFUSE_RESCUE_Y_QUANTILE)
    diffuse_support &= (
        (hsv_v >= np.quantile(hsv_v[candidatos], FAT_DIFFUSE_RESCUE_HSV_V_QUANTILE))
        | (hls_l >= np.quantile(hls_l[candidatos], FAT_DIFFUSE_RESCUE_HLS_L_QUANTILE))
        | (lab_l >= np.quantile(lab_l[candidatos], FAT_DIFFUSE_RESCUE_LAB_L_QUANTILE))
    )
    diffuse_support &= lab_b >= np.quantile(lab_b[candidatos], FAT_DIFFUSE_RESCUE_LAB_B_QUANTILE)
    diffuse_support &= chroma_l1 <= np.quantile(chroma_l1[candidatos], FAT_DIFFUSE_RESCUE_CHROMA_QUANTILE)
    diffuse_support &= sat_norm <= np.quantile(sat_norm[candidatos], FAT_DIFFUSE_RESCUE_SAT_QUANTILE)
    diffuse_support &= red_delta <= np.quantile(red_delta[candidatos], FAT_DIFFUSE_RESCUE_REDELTA_QUANTILE)
    diffuse_support &= local_bright >= FAT_DIFFUSE_RESCUE_LOCAL_MIN
    diffuse_support = filtrar_componentes(
        ndi.binary_opening(diffuse_support, iterations=1),
        min_area=FAT_DIFFUSE_RESCUE_MIN_COMPONENT_AREA,
    )
    if diffuse_support.any() and gordura.any():
        diffuse_seed = ndi.binary_dilation(gordura, iterations=FAT_DIFFUSE_RESCUE_SEED_DILATION) & diffuse_support
        if diffuse_seed.any():
            diffuse_growth = ndi.binary_propagation(diffuse_seed, mask=diffuse_support)
            gordura |= diffuse_growth
            gordura = ndi.binary_closing(gordura, iterations=FAT_CLOSE_ITERATIONS)
            gordura = ndi.binary_fill_holes(gordura)
    tonal_support = candidatos.copy()
    tonal_support &= lab_b >= np.quantile(lab_b[candidatos], FAT_TONAL_SUPPORT_LAB_B_QUANTILE)
    tonal_support &= (
        (y >= np.quantile(y[candidatos], FAT_TONAL_SUPPORT_Y_QUANTILE))
        | (lab_l >= np.quantile(lab_l[candidatos], FAT_TONAL_SUPPORT_LAB_L_QUANTILE))
        | (hsv_v >= np.quantile(hsv_v[candidatos], FAT_TONAL_SUPPORT_HSV_V_QUANTILE))
        | (hls_l >= np.quantile(hls_l[candidatos], FAT_TONAL_SUPPORT_HLS_L_QUANTILE))
    )
    tonal_support &= chroma_l1 <= np.quantile(chroma_l1[candidatos], FAT_TONAL_SUPPORT_CHROMA_QUANTILE)
    tonal_support &= sat_norm <= np.quantile(sat_norm[candidatos], FAT_TONAL_SUPPORT_SAT_QUANTILE)
    tonal_support &= red_delta <= np.quantile(red_delta[candidatos], FAT_TONAL_SUPPORT_REDELTA_QUANTILE)
    tonal_support = filtrar_componentes(
        ndi.binary_opening(tonal_support, iterations=1),
        min_area=FAT_TONAL_SUPPORT_MIN_COMPONENT_AREA,
    )
    if tonal_support.any() and gordura.any():
        tonal_seed = ndi.binary_dilation(gordura, iterations=10) & tonal_support
        if tonal_seed.any():
            tonal_growth = ndi.binary_propagation(tonal_seed, mask=tonal_support)
            gordura |= tonal_growth
            gordura = ndi.binary_closing(gordura, iterations=FAT_CLOSE_ITERATIONS)
            gordura = ndi.binary_fill_holes(gordura)
    warm_tonal_support = tonal_support.copy()
    if tonal_support.any():
        warm_tonal_support &= lab_b >= np.quantile(lab_b[candidatos], FAT_WARM_TONAL_LAB_B_QUANTILE)
        warm_tonal_support &= gb >= np.quantile(gb[candidatos], FAT_WARM_TONAL_GB_QUANTILE)
        warm_tonal_support = filtrar_componentes(warm_tonal_support, min_area=FAT_WARM_TONAL_MIN_COMPONENT_AREA)
    if warm_tonal_support.any():
        gordura |= warm_tonal_support
        gordura = ndi.binary_closing(gordura, iterations=FAT_CLOSE_ITERATIONS)
        gordura = ndi.binary_fill_holes(gordura)
    aggressive_support = candidatos.copy()
    aggressive_support &= y >= np.quantile(y[candidatos], FAT_AGGRESSIVE_SUPPORT_Y_QUANTILE)
    aggressive_warm = (
        (lab_b >= np.quantile(lab_b[candidatos], FAT_AGGRESSIVE_WARM_LAB_B_QUANTILE))
        & (gb >= np.quantile(gb[candidatos], FAT_AGGRESSIVE_WARM_GB_QUANTILE))
    )
    aggressive_white = (
        (y >= np.quantile(y[candidatos], FAT_AGGRESSIVE_WHITE_Y_QUANTILE))
        & (chroma_l1 <= np.quantile(chroma_l1[candidatos], FAT_AGGRESSIVE_WHITE_CHROMA_QUANTILE))
    )
    aggressive_support &= (aggressive_warm | aggressive_white)
    aggressive_support &= sat_norm <= np.quantile(sat_norm[candidatos], FAT_AGGRESSIVE_SAT_QUANTILE)
    aggressive_support &= red_delta <= np.quantile(red_delta[candidatos], FAT_AGGRESSIVE_REDELTA_QUANTILE)
    aggressive_support = filtrar_componentes(
        ndi.binary_opening(aggressive_support, iterations=1),
        min_area=FAT_AGGRESSIVE_MIN_COMPONENT_AREA,
    )
    if aggressive_support.any():
        gordura |= aggressive_support
        gordura = ndi.binary_closing(gordura, iterations=FAT_CLOSE_ITERATIONS + 1)
        gordura = ndi.binary_fill_holes(gordura)
    blown_white = candidatos.copy()
    blown_white &= y >= np.quantile(y[candidatos], FAT_BLOWN_WHITE_Y_QUANTILE)
    blown_white &= lab_l >= np.quantile(lab_l[candidatos], FAT_BLOWN_WHITE_LAB_L_QUANTILE)
    blown_white &= chroma_l1 <= np.quantile(chroma_l1[candidatos], FAT_BLOWN_WHITE_CHROMA_QUANTILE)
    if blown_white.any():
        gordura |= blown_white
        gordura = ndi.binary_closing(gordura, iterations=FAT_CLOSE_ITERATIONS)
        gordura = ndi.binary_fill_holes(gordura)
    soft_rescue = candidatos & (y >= FAT_SOFT_RESCUE_Y_MIN)
    soft_rescue &= chroma_l1 <= FAT_SOFT_RESCUE_CHROMA_MAX
    soft_rescue &= red_delta <= FAT_SOFT_RESCUE_REDELTA_MAX
    soft_rescue &= sat_norm <= FAT_SOFT_RESCUE_SAT_MAX
    soft_rescue &= local_bright >= FAT_SOFT_RESCUE_LOCAL_MIN
    if soft_rescue.any() and gordura.any():
        near_gordura = ndi.binary_dilation(gordura, iterations=FAT_SOFT_RESCUE_DILATION)
        gordura |= soft_rescue & near_gordura
        gordura = ndi.binary_closing(gordura, iterations=FAT_CLOSE_ITERATIONS)
        gordura = ndi.binary_fill_holes(gordura)
    gordura = filtrar_componentes(gordura, min_area=FAT_MIN_COMPONENT_AREA)
    return gordura


def segmentar_gordura_relative_warm(
    rgb: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
    carcaca: np.ndarray,
) -> np.ndarray:
    if not carcaca.any():
        return np.zeros_like(carcaca, dtype=bool)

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
    lab_l, lab_b = rgb_to_lab_l_b(rgb)

    y_norm = robust_norm_in_mask(y, carcaca)
    lab_l_norm = robust_norm_in_mask(lab_l, carcaca)
    lab_b_norm = robust_norm_in_mask(lab_b, carcaca)
    gb_norm = robust_norm_in_mask(gb, carcaca)
    hsv_v_norm = robust_norm_in_mask(hsv_v, carcaca)
    hls_l_norm = robust_norm_in_mask(hls_l, carcaca)
    red_penalty = robust_norm_in_mask(np.maximum(red_delta, rg), carcaca)
    sat_penalty = robust_norm_in_mask(sat_norm, carcaca)
    chroma_penalty = robust_norm_in_mask(chroma_l1, carcaca)

    warm_score = (0.64 * lab_b_norm) + (0.36 * gb_norm)
    bright_score = (0.34 * y_norm) + (0.28 * lab_l_norm) + (0.22 * hsv_v_norm) + (0.16 * hls_l_norm)
    fat_score = (
        (FAT_RELATIVE_WARM_WEIGHT * warm_score)
        + (FAT_RELATIVE_BRIGHT_WEIGHT * bright_score)
        + (FAT_RELATIVE_RED_WEIGHT * (1.0 - red_penalty))
        + (FAT_RELATIVE_SAT_WEIGHT * (1.0 - sat_penalty))
        + (FAT_RELATIVE_CHROMA_WEIGHT * (1.0 - chroma_penalty))
    )
    fat_score = ndi.gaussian_filter(fat_score, sigma=1.0)
    fat_score[~carcaca] = 0.0

    warm_override = carcaca & (
        warm_score >= quantile_clip(warm_score, carcaca, FAT_RELATIVE_WARM_VETO_OVERRIDE_QUANTILE)
    )

    red_meat = carcaca & (
        (
            (red_delta >= quantile_clip(red_delta, carcaca, FAT_RELATIVE_RED_REDELTA_QUANTILE))
            | (rg >= quantile_clip(rg, carcaca, FAT_RELATIVE_RED_RG_QUANTILE))
        )
        & (sat_norm >= quantile_clip(sat_norm, carcaca, FAT_RELATIVE_RED_SAT_QUANTILE))
        & (bright_score <= 0.82)
    )
    red_meat_strict = carcaca & (
        (red_penalty >= quantile_clip(red_penalty, carcaca, FAT_RELATIVE_RED_BLOCK_SCORE_QUANTILE))
        & (warm_score <= quantile_clip(warm_score, carcaca, FAT_RELATIVE_RED_BLOCK_WARM_MAX_QUANTILE))
        & (lab_b <= quantile_clip(lab_b, carcaca, FAT_RELATIVE_RED_BLOCK_LAB_B_MAX_QUANTILE))
        & (bright_score <= FAT_RELATIVE_RED_BLOCK_BRIGHT_MAX)
    )
    red_meat_dense = carcaca & (
        (red_penalty >= quantile_clip(red_penalty, carcaca, FAT_RELATIVE_RED_DENSE_SCORE_QUANTILE))
        & (warm_score <= quantile_clip(warm_score, carcaca, FAT_RELATIVE_RED_DENSE_WARM_MAX_QUANTILE))
        & (bright_score <= quantile_clip(bright_score, carcaca, FAT_RELATIVE_RED_DENSE_BRIGHT_MAX_QUANTILE))
        & (chroma_penalty >= quantile_clip(chroma_penalty, carcaca, FAT_RELATIVE_RED_DENSE_CHROMA_MIN_QUANTILE))
    )
    red_meat = (red_meat | red_meat_strict | red_meat_dense) & ~warm_override
    if red_meat.any():
        red_meat = ndi.binary_dilation(red_meat, iterations=FAT_RELATIVE_RED_BLOCK_DILATION)
        red_meat &= carcaca
    almost_black = carcaca & (
        (y <= quantile_clip(y, carcaca, FAT_RELATIVE_DARK_Y_QUANTILE))
        & (lab_l <= quantile_clip(lab_l, carcaca, FAT_RELATIVE_DARK_LAB_L_QUANTILE))
    )

    warm_direct = carcaca & (
        (lab_b >= quantile_clip(lab_b, carcaca, FAT_RELATIVE_WARM_CORE_LAB_B_QUANTILE))
        & (gb >= quantile_clip(gb, carcaca, FAT_RELATIVE_WARM_CORE_GB_QUANTILE))
        & (chroma_l1 <= quantile_clip(chroma_l1, carcaca, FAT_RELATIVE_WARM_CORE_CHROMA_QUANTILE))
        & (red_delta <= quantile_clip(red_delta, carcaca, FAT_RELATIVE_MAX_REDELTA_QUANTILE))
        & (sat_norm <= quantile_clip(sat_norm, carcaca, FAT_RELATIVE_MAX_SAT_QUANTILE))
    )
    warm_support = carcaca & (
        (lab_b >= quantile_clip(lab_b, carcaca, FAT_RELATIVE_WARM_SUPPORT_LAB_B_QUANTILE))
        & (gb >= quantile_clip(gb, carcaca, FAT_RELATIVE_WARM_SUPPORT_GB_QUANTILE))
        & (y >= quantile_clip(y, carcaca, FAT_RELATIVE_SUPPORT_Y_QUANTILE))
        & (lab_l >= quantile_clip(lab_l, carcaca, FAT_RELATIVE_SUPPORT_LAB_L_QUANTILE))
        & (chroma_l1 <= quantile_clip(chroma_l1, carcaca, FAT_RELATIVE_WARM_SUPPORT_CHROMA_QUANTILE))
        & (red_delta <= quantile_clip(red_delta, carcaca, FAT_RELATIVE_SUPPORT_REDELTA_QUANTILE))
        & (sat_norm <= quantile_clip(sat_norm, carcaca, FAT_RELATIVE_SUPPORT_SAT_QUANTILE))
    )
    bright_white = carcaca & (
        (y >= quantile_clip(y, carcaca, FAT_RELATIVE_WHITE_Y_QUANTILE))
        & (lab_l >= quantile_clip(lab_l, carcaca, FAT_RELATIVE_WHITE_LAB_L_QUANTILE))
        & (chroma_l1 <= quantile_clip(chroma_l1, carcaca, FAT_RELATIVE_WHITE_CHROMA_QUANTILE))
    )
    score_mask = carcaca & (
        fat_score >= quantile_clip(fat_score, carcaca, FAT_RELATIVE_SCORE_QUANTILE)
    )
    support_mask = carcaca & (
        (fat_score >= quantile_clip(fat_score, carcaca, FAT_RELATIVE_SUPPORT_SCORE_QUANTILE))
        | warm_support
        | bright_white
    )

    seed = (score_mask | warm_direct | bright_white) & ~red_meat & ~almost_black
    support_mask &= ~almost_black
    support_mask &= ~(red_meat & ~warm_support)

    gordura = seed.copy()
    for _ in range(FAT_RELATIVE_GROW_STEPS):
        growth = ndi.binary_dilation(gordura, iterations=1) & support_mask
        growth &= ~red_meat
        growth &= ~almost_black
        updated = gordura | growth
        if np.array_equal(updated, gordura):
            break
        gordura = updated

    warm_near = carcaca & (
        (warm_score >= quantile_clip(warm_score, carcaca, FAT_RELATIVE_WARM_NEAR_WARM_QUANTILE))
        & (bright_score >= quantile_clip(bright_score, carcaca, FAT_RELATIVE_WARM_NEAR_BRIGHT_QUANTILE))
        & (sat_norm <= quantile_clip(sat_norm, carcaca, FAT_RELATIVE_WARM_NEAR_SAT_QUANTILE))
        & (red_penalty <= quantile_clip(red_penalty, carcaca, FAT_RELATIVE_WARM_NEAR_RED_QUANTILE))
    )
    warm_near &= ~almost_black
    warm_near &= ~(red_meat & ~warm_support)
    if warm_near.any() and gordura.any():
        near_seed = ndi.binary_dilation(gordura, iterations=FAT_RELATIVE_WARM_NEAR_DILATION)
        gordura |= warm_near & near_seed

    row_has = carcaca.any(axis=1)
    ys = np.flatnonzero(row_has)
    if ys.size and gordura.any():
        body_h = ys[-1] - ys[0] + 1
        top_limit = ys[0] + int(round(body_h * FAT_RELATIVE_TOP_SURFACE_TOP_FRAC))
        y_coords = np.arange(carcaca.shape[0], dtype=np.int32)[:, None]
        depth = calcular_profundidade_borda_carcaca(carcaca)
        top_surface = gordura & (y_coords <= top_limit)
        top_surface &= depth >= 0.0
        top_surface &= depth <= FAT_RELATIVE_TOP_SURFACE_MAX_DEPTH
        if top_surface.any():
            inner_fat = gordura & (depth >= FAT_RELATIVE_TOP_SURFACE_INNER_DEPTH)
            top_surface_soft = top_surface & (
                (warm_score <= quantile_clip(warm_score, carcaca, FAT_RELATIVE_TOP_SURFACE_WARM_MAX_QUANTILE))
                | (fat_score <= quantile_clip(fat_score, carcaca, FAT_RELATIVE_TOP_SURFACE_SCORE_MAX_QUANTILE))
            )
            if top_surface_soft.any():
                protected = componentes_que_tocam_referencia(
                    top_surface_soft,
                    inner_fat,
                    dilation=FAT_RELATIVE_TOP_SURFACE_REF_DILATION,
                )
                gordura &= ~(top_surface_soft & ~protected)

        mid_top = ys[0] + int(round(body_h * FAT_RELATIVE_MID_SURFACE_TOP_FRAC))
        mid_bottom = ys[0] + int(round(body_h * FAT_RELATIVE_MID_SURFACE_BOTTOM_FRAC))
        mid_surface = gordura & (y_coords >= mid_top) & (y_coords <= mid_bottom)
        mid_surface &= depth >= 0.0
        mid_surface &= depth <= FAT_RELATIVE_MID_SURFACE_DEPTH_MAX
        if mid_surface.any():
            mid_labels, mid_total = ndi.label(mid_surface)
            candidate_components: list[np.ndarray] = []
            candidate_boxes: list[tuple[int, int, int, int]] = []
            mid_objects = ndi.find_objects(mid_labels)
            for label_idx, component_slice in enumerate(mid_objects, start=1):
                if component_slice is None:
                    continue
                component = mid_labels == label_idx
                area = int(component.sum())
                if area < FAT_RELATIVE_MID_SURFACE_MIN_COMPONENT:
                    continue
                red_med = float(np.median(red_penalty[component]))
                bright_med = float(np.median(bright_score[component]))
                if (
                    red_med >= FAT_RELATIVE_MID_SURFACE_RED_MIN
                    and bright_med >= FAT_RELATIVE_MID_SURFACE_BRIGHT_MIN
                ):
                    y_slice, x_slice = component_slice
                    candidate_components.append(component)
                    candidate_boxes.append((y_slice.start, y_slice.stop, x_slice.start, x_slice.stop))

            if candidate_components:
                pad = 6
                roi_y0 = max(0, min(box[0] for box in candidate_boxes) - pad)
                roi_y1 = min(carcaca.shape[0], max(box[1] for box in candidate_boxes) + pad)
                roi_x0 = max(0, min(box[2] for box in candidate_boxes) - pad)
                roi_x1 = min(carcaca.shape[1], max(box[3] for box in candidate_boxes) + pad)
                y_roi = y[roi_y0:roi_y1, roi_x0:roi_x1]
                y_local_mean = ndi.uniform_filter(y_roi, size=9)
                y_local_mean2 = ndi.uniform_filter(y_roi * y_roi, size=9)
                y_local_std = np.sqrt(np.maximum(y_local_mean2 - (y_local_mean * y_local_mean), 0.0))
                y_local_grad = np.hypot(ndi.sobel(y_roi, axis=0), ndi.sobel(y_roi, axis=1))
                for component in candidate_components:
                    component_roi = component[roi_y0:roi_y1, roi_x0:roi_x1]
                    ystd_med = float(np.median(y_local_std[component_roi]))
                    ygrad_med = float(np.median(y_local_grad[component_roi]))
                    chroma_med = float(np.median(chroma_l1[component]))
                    sat_med = float(np.median(sat_norm[component]))
                    warm_med = float(np.median(warm_score[component]))
                    pale_like_component = (
                        chroma_med <= quantile_clip(chroma_l1, carcaca, FAT_RELATIVE_MID_SURFACE_PALE_CHROMA_QUANTILE)
                        and sat_med <= quantile_clip(sat_norm, carcaca, FAT_RELATIVE_MID_SURFACE_PALE_SAT_QUANTILE)
                        and warm_med >= quantile_clip(warm_score, carcaca, FAT_RELATIVE_MID_SURFACE_PALE_WARM_MIN_QUANTILE)
                    )
                    suspicious_mid_surface = (
                        ystd_med <= FAT_RELATIVE_MID_SURFACE_YSTD_MAX
                        and ygrad_med <= FAT_RELATIVE_MID_SURFACE_YGRAD_MAX
                    )
                    if suspicious_mid_surface and not pale_like_component:
                        gordura &= ~component

    pale_near = carcaca & (
        (y >= quantile_clip(y, carcaca, FAT_RELATIVE_PALE_NEAR_Y_QUANTILE))
        & (bright_score >= quantile_clip(bright_score, carcaca, FAT_RELATIVE_PALE_NEAR_BRIGHT_QUANTILE))
        & (chroma_l1 <= quantile_clip(chroma_l1, carcaca, FAT_RELATIVE_PALE_NEAR_CHROMA_QUANTILE))
        & (red_delta <= quantile_clip(red_delta, carcaca, FAT_RELATIVE_PALE_NEAR_RED_QUANTILE))
        & (sat_norm <= quantile_clip(sat_norm, carcaca, FAT_RELATIVE_PALE_NEAR_SAT_QUANTILE))
        & (warm_score >= quantile_clip(warm_score, carcaca, FAT_RELATIVE_PALE_NEAR_WARM_MIN_QUANTILE))
    )
    pale_near &= ~almost_black
    pale_near &= ~(red_meat & ~warm_support)
    pale_near = filtrar_componentes(pale_near, min_area=FAT_RELATIVE_PALE_NEAR_MIN_COMPONENT_AREA)
    if pale_near.any() and gordura.any():
        pale_reference = gordura | bright_white | warm_direct
        pale_connected = componentes_que_tocam_referencia(
            pale_near,
            pale_reference,
            dilation=FAT_RELATIVE_PALE_NEAR_DILATION,
        )
        if pale_connected.any():
            gordura |= pale_connected

    gordura = ndi.binary_fill_holes(gordura)
    gordura = ndi.binary_closing(gordura, iterations=2)
    gordura = filtrar_componentes(gordura, min_area=FAT_RELATIVE_MIN_COMPONENT_AREA)
    return gordura & carcaca


def segmentar_gordura_por_metodo(
    metodo: str,
    rgb: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
    carcaca: np.ndarray,
) -> np.ndarray:
    if metodo == "runtime":
        return segmentar_gordura(rgb, y, cb, cr, carcaca)
    if metodo == "relative_warm":
        return segmentar_gordura_relative_warm(rgb, y, cb, cr, carcaca)
    raise ValueError(f"Metodo de gordura invalido: {metodo}")


def mask_to_image(mask: np.ndarray) -> Image.Image:
    return Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), mode="L")


def pil_rgb_to_bgr_array(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return rgb[..., ::-1].copy()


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
    classificacao: ResultadoClassificacao | None = None,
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
        if classificacao and classificacao.classe_texto:
            desenhar_texto_com_box(
                draw,
                center=(panel_cx, height - 84),
                text=classificacao.classe_texto,
                font_size=18,
                text_fill=(245, 245, 245),
                box_fill=(36, 36, 36),
                box_outline=CENTERLINE_COLOR,
                padding=(12, 6),
                radius=12,
            )
            desenhar_texto_com_box(
                draw,
                center=(panel_cx, height - 56),
                text=f"score {classificacao.score_gordura:.1f}",
                font_size=14,
                text_fill=CENTERLINE_COLOR,
                box_fill=(32, 32, 32),
                box_outline=CENTERLINE_COLOR,
                padding=(10, 5),
                radius=10,
            )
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
    classificacao: ResultadoClassificacao | None = None,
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
    return desenhar_rois(composed, rois, total_esquerda_int, total_direita_int, orientacao, classificacao)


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
    classificacao: ResultadoClassificacao,
    output_dir: Path,
    only_overlay: bool = False,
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
        classificacao,
    )
    if only_overlay:
        overlay.save(output_dir / f"{prefixo}overlay_gordura.png", quality=95)
    else:
        Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(output_dir / f"{prefixo}original.jpg", quality=95)
        mask_to_image(carcaca).save(output_dir / f"{prefixo}mascara_carcaca.png")
        mask_to_image(gordura).save(output_dir / f"{prefixo}mascara_gordura.png")
        overlay.save(output_dir / f"{prefixo}overlay_gordura.png", quality=95)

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
        classe_num=classificacao.classe_num,
        classe_texto=classificacao.classe_texto,
        score_gordura=classificacao.score_gordura,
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


def analisar_rgb_numpy(nome: str, rgb_uint8: np.ndarray) -> dict:
    rgb = rgb_uint8.astype(np.float32)
    ycbcr = np.asarray(Image.fromarray(rgb_uint8, mode="RGB").convert("YCbCr"), dtype=np.float32)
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
    gordura_total_int = clamp_modbus_int((float(gordura.sum()) / float(max(int(carcaca.sum()), 1))) * 100.0)
    orientacao_sigla = ORIENTACAO_DISPLAY_TO_SIGLA.get(orientacao.orientacao, "CV")
    orientacao_int = ORIENTACAO_SIGLA_TO_INT.get(orientacao_sigla, 3)
    classificacao = classificar_carcaca_por_percentuais(
        orientacao_int=orientacao_int,
        gordura_total_int=gordura_total_int,
        gordura_esquerda_int=esquerda_int,
        gordura_direita_int=direita_int,
        roi_1_int=roi_resultados[0].gordura_int,
        roi_2_int=roi_resultados[1].gordura_int,
        roi_3_int=roi_resultados[2].gordura_int,
        roi_4_int=roi_resultados[3].gordura_int,
        roi_1_esquerda_int=roi_resultados[0].gordura_esquerda_int,
        roi_2_esquerda_int=roi_resultados[1].gordura_esquerda_int,
        roi_3_esquerda_int=roi_resultados[2].gordura_esquerda_int,
        roi_4_esquerda_int=roi_resultados[3].gordura_esquerda_int,
        roi_1_direita_int=roi_resultados[0].gordura_direita_int,
        roi_2_direita_int=roi_resultados[1].gordura_direita_int,
        roi_3_direita_int=roi_resultados[2].gordura_direita_int,
        roi_4_direita_int=roi_resultados[3].gordura_direita_int,
    )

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
        classificacao,
    )

    carcaca_px = int(carcaca.sum())
    gordura_px = int(gordura.sum())
    gordura_pct = (gordura_px / carcaca_px) * 100.0 if carcaca_px else 0.0
    resultado = {
        "nome": nome,
        "orientacao": orientacao,
        "orientacao_sigla": orientacao_sigla,
        "orientacao_int": orientacao_int,
        "gordura_total_int": gordura_total_int,
        "gordura_esquerda_int": esquerda_int,
        "gordura_direita_int": direita_int,
        "classe_num": classificacao.classe_num,
        "classe_texto": classificacao.classe_texto,
        "score_gordura": classificacao.score_gordura,
        "frame_stream": pil_rgb_to_bgr_array(overlay),
        "frame_original": pil_rgb_to_bgr_array(overlay),
        "frame_audit": pil_rgb_to_bgr_array(overlay),
    }

    for roi in roi_resultados:
        resultado[f"{roi.name}_int"] = roi.gordura_int
        resultado[f"{roi.name}_esquerda_int"] = roi.gordura_esquerda_int
        resultado[f"{roi.name}_direita_int"] = roi.gordura_direita_int

    return resultado


def analisar_bgr_para_runtime(nome: str, frame_bgr: np.ndarray) -> dict:
    rgb_uint8 = frame_bgr[..., ::-1].copy()
    return analisar_rgb_numpy(nome, rgb_uint8)


def salvar_resumos(resultados: list[ResultadoImagem], output_dir: Path, carcaca_metodo: str, gordura_metodo: str) -> None:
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
                "classe_num",
                "classe_texto",
                "score_gordura",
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
                    item.classe_num,
                    item.classe_texto,
                    f"{item.score_gordura:.2f}",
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
        f"- carcaca: `{carcaca_metodo}`",
        f"- gordura: `{gordura_metodo}`",
        "- segmentacao da carcaca por nucleo de tecido + expansao controlada para cobrir a peca inteira",
        "- gordura aparente estimada por score de brilho, balanço vermelho e contraste local",
        "- linha central calculada pelo meio entre as bordas esquerda/direita suavizadas da mascara",
        "- orientacao lateral por heuristica anatomica: `CARCACA_VIRADA` por carcaca fina + costela marcada; `CE/CD` por assimetria inferior",
        "- resultado ainda e sensivel a iluminacao, reflexo e membrana superficial",
        "",
        "Resumo:",
    ]
    for item in resultados:
        roi_resumo = ", ".join(f"{roi['name']}={item.roi_ints[roi['name']]}" for roi in ROI_BANDS)
        linhas.append(
            f"- `{item.nome}` -> total={item.gordura_pct:.2f}% | classe={item.classe_texto} | score={item.score_gordura:.2f} | orientacao_exp={item.peito_orientacao} ({item.peito_score:+.1f}px) | esquerda={item.esquerda_int} | direita={item.direita_int} | modbus_ints: {roi_resumo}"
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
    (output_dir / "README.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    inputs = resolver_inputs(args)
    metodos = ["heuristica", "grabcut", "grabcut_crop"] if args.carcaca_metodo == "ambos" else [args.carcaca_metodo]

    for metodo in metodos:
        metodo_output_dir = output_dir / metodo
        metodo_output_dir.mkdir(parents=True, exist_ok=True)
        resultados: list[ResultadoImagem] = []
        for path in inputs:
            rgb, ycbcr, _ = carregar_arrays(path)
            y, cb, cr = [ycbcr[..., idx] for idx in range(3)]
            carcaca = segmentar_carcaca_por_metodo(metodo, rgb, y, cb, cr)
            gordura = segmentar_gordura_por_metodo(args.gordura_metodo, rgb, y, cb, cr, carcaca)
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
            gordura_total_int = clamp_modbus_int((float(gordura.sum()) / float(max(int(carcaca.sum()), 1))) * 100.0)
            orientacao_sigla = ORIENTACAO_DISPLAY_TO_SIGLA.get(orientacao.orientacao, "CV")
            orientacao_int = ORIENTACAO_SIGLA_TO_INT.get(orientacao_sigla, 3)
            classificacao = classificar_carcaca_por_percentuais(
                orientacao_int=orientacao_int,
                gordura_total_int=gordura_total_int,
                gordura_esquerda_int=esquerda_int,
                gordura_direita_int=direita_int,
                roi_1_int=roi_resultados[0].gordura_int,
                roi_2_int=roi_resultados[1].gordura_int,
                roi_3_int=roi_resultados[2].gordura_int,
                roi_4_int=roi_resultados[3].gordura_int,
                roi_1_esquerda_int=roi_resultados[0].gordura_esquerda_int,
                roi_2_esquerda_int=roi_resultados[1].gordura_esquerda_int,
                roi_3_esquerda_int=roi_resultados[2].gordura_esquerda_int,
                roi_4_esquerda_int=roi_resultados[3].gordura_esquerda_int,
                roi_1_direita_int=roi_resultados[0].gordura_direita_int,
                roi_2_direita_int=roi_resultados[1].gordura_direita_int,
                roi_3_direita_int=roi_resultados[2].gordura_direita_int,
                roi_4_direita_int=roi_resultados[3].gordura_direita_int,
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
                    classificacao,
                    metodo_output_dir,
                    args.only_overlay,
                )
            )
        if not args.only_overlay:
            salvar_resumos(resultados, metodo_output_dir, metodo, args.gordura_metodo)


if __name__ == "__main__":
    main()
