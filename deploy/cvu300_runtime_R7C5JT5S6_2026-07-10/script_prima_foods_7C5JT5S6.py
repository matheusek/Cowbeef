"""
Runtime operacional da CVU300 para a Prima Foods.

Autor:
- Matheus Ehrenfredo Knop | matheusek@gmail.com | 47 99691-0901 (WhatsApp)

Fluxo por frame:
- adquire a imagem da camera dentro do loop
- roda a triagem inicial SC / CV / CE / CD
- se SC: encerra com classe 08 sem segmentar carcaca/gordura
- se CV: encerra com classe 07 sem segmentar gordura
- se CE/CD: processa carcaca, gordura, percentuais e classe final
- monta a imagem desenhada para stream
- salva original e audit quando habilitado
- registra uma linha no CSV diario
- envia os arquivos gerados por FTP quando habilitado

Atualizacoes deste fluxo:
- a triagem inicial passou a decidir SC / CV / CE / CD antes da estimativa de gordura
- SC encerra com classe 08 sem segmentar carcaca/gordura
- CV encerra com classe 07 sem segmentar gordura
- CE/CD executam a segmentacao da carcaca, a estimativa de gordura e a classe final dentro da runtime
- a imagem de stream, os salvamentos e o CSV passam a refletir a classificacao final calculada no proprio frame
- R7C5JT5S6 usa a triagem 4 classes retreinada no dataset balanceado 350/classe
- R7C5JT5S6 aplica guardas de software anti-falso-SC e anti-falso-CV antes dos retornos precoces

Versao:
- R7C5JT5S6

Observacoes:
- o loop e orientado a frame/trigger
- os percentuais esquerda/direita sao sempre relativos ao stream
- a classificacao final agora fica dentro da runtime
"""

import csv
import ftplib
import logging
import shutil
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import time

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from edge import ImageInputStream, ImageOutputStream, VarHandler
from edge.utils import get_path
from system.system_vars import SysHandler

ORIENTACOES = {
    0: {"sigla": "SC", "label": "SEM CARCACA"},
    1: {"sigla": "CE", "label": "CARCACA ESQUERDA"},
    2: {"sigla": "CD", "label": "CARCACA DIREITA"},
    3: {"sigla": "CV", "label": "CARCACA VIRADA"},
}

ROI_NAMES = ("roi_1", "roi_2", "roi_3", "roi_4")
SIDE_NAMES = ("esquerda", "direita")
DEFAULT_FTP_HOST = "10.20.1.14"
DEFAULT_FTP_USER = "user"
DEFAULT_FTP_PASS = "12345"
DEFAULT_FTP_REMOTE_DIR = "Server/"
DEFAULT_FTP_PORT = 2021
DEFAULT_FTP_TIMEOUT_SECONDS = 3
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
INPUT_FRAME_ROTATION = cv.ROTATE_180
STREAM_IMAGE_SELECT_VAR = "seleciona_img_stream_int"
STREAM_IMAGE_SELECT_INPUT = 0
STREAM_IMAGE_SELECT_PROCESSED = 1

ENTRADAS_MODBUS_DEFAULTS = {
    "habilita_save_img_orig_int": 0,
    "habilita_save_img_audit_int": 0,
    "habilita_save_log_csv_int": 0,
    "habilita_send_ftp_int": 0,
}

FTP_ENABLED = True
FTP_HOST = DEFAULT_FTP_HOST
FTP_USER = DEFAULT_FTP_USER
FTP_PASS = DEFAULT_FTP_PASS
FTP_REMOTE_DIR = DEFAULT_FTP_REMOTE_DIR
FTP_PORT = DEFAULT_FTP_PORT
FTP_TIMEOUT_SECONDS = DEFAULT_FTP_TIMEOUT_SECONDS

SAIDAS_MODBUS_DEFAULTS = {
    "tempo_analise_ms": 0,
    "triagem_int": 0,
    "orientacao_int": 3,
    "classe_num": 0,
    "gordura_total_int": 0,
    "gordura_esquerda_int": 0,
    "gordura_direita_int": 0,
}
for roi_idx in range(1, 5):
    SAIDAS_MODBUS_DEFAULTS[f"roi_{roi_idx}_int"] = 0
    SAIDAS_MODBUS_DEFAULTS[f"roi_{roi_idx}_esquerda_int"] = 0
    SAIDAS_MODBUS_DEFAULTS[f"roi_{roi_idx}_direita_int"] = 0
for zona_idx in range(1, 8):
    SAIDAS_MODBUS_DEFAULTS[f"z{zona_idx}_int"] = 0

CSV_HEADERS = [
    "timestamp",
    "timestamp_nome",
    "arquivo_original",
    "caminho_original",
    "arquivo_audit",
    "caminho_audit",
    "tempo_analise_ms",
    "tempo_triagem_ms",
    "tempo_segmentar_carcaca_ms",
    "tempo_segmentar_gordura_ms",
    "tempo_metricas_ms",
    "tempo_painel_ms",
    "triagem_int",
    "triagem_sigla",
    "orientacao_int",
    "orientacao_str",
    "classe_num",
    "classe_texto",
    "score_gordura",
    "motivo_fluxo",
    "gordura_total_int",
    "gordura_esquerda_int",
    "gordura_direita_int",
    "roi_1_int",
    "roi_2_int",
    "roi_3_int",
    "roi_4_int",
    "roi_1_esquerda_int",
    "roi_2_esquerda_int",
    "roi_3_esquerda_int",
    "roi_4_esquerda_int",
    "roi_1_direita_int",
    "roi_2_direita_int",
    "roi_3_direita_int",
    "roi_4_direita_int",
    "z1_int",
    "z2_int",
    "z3_int",
    "z4_int",
    "z5_int",
    "z6_int",
    "z7_int",
]

ROI_BANDS = [
    {"name": "roi_1", "label": "1", "top_frac": 0.00, "bottom_frac": 0.25, "color": (235, 55, 55)},
    {"name": "roi_2", "label": "2", "top_frac": 0.25, "bottom_frac": 0.41, "color": (55, 90, 235)},
    {"name": "roi_3", "label": "3", "top_frac": 0.41, "bottom_frac": 0.66, "color": (55, 200, 90)},
    {"name": "roi_4", "label": "4", "top_frac": 0.66, "bottom_frac": 1.00, "color": (235, 190, 40)},
]

ANATOMICAL7_ZONE_SPECS = [
    ("z1", "Z1 paleta", "z1_paleta_acem_pescoco", 0.66, 1.00, "coluna", (86, 135, 230)),
    ("z2", "Z2 peito", "z2_peito", 0.66, 1.00, "barriga", (245, 177, 72)),
    ("z3", "Z3 contra", "z3_contrafile", 0.43, 0.66, "coluna", (214, 64, 82)),
    ("z4", "Z4 picanha", "z4_picanha", 0.22, 0.43, "coluna", (145, 76, 210)),
    ("z5", "Z5 coxao", "z5_coxao", 0.00, 0.22, "full", (238, 214, 70)),
    ("z6", "Z6 costelas", "z6_costelas_vazio", 0.43, 0.66, "barriga", (79, 184, 168)),
    ("z7", "Z7 maminha", "z7_maminha_virilha", 0.22, 0.43, "barriga", (229, 83, 183)),
]

CE_COLUNA_SIDE = "direita"
CD_COLUNA_SIDE = "esquerda"

ROI_INT_MIN = 0
ROI_INT_MAX = 100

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

ORIENTACAO_PROFILE_SAMPLES = 24
ORIENTACAO_MODEL_REL_PATH = "models/prima_orientacao_grabcut_crop_logreg_runtime.npz"
TRIAGEM_MODEL_REL_PATH = "models/prima_triagem_carcaca_4classes_sgd_runtime.npz"
CLASSIFIER_BASE_SVC_REL_PATH = "models/prima_multidia_base_svc_runtime_current.npz"
CLASSIFIER_ORDINAL_REL_PATH = "models/prima_multidia_ordinal_runtime_current.npz"
CLASSIFIER_SPECIALIST_45_REL_PATH = "models/prima_multidia_specialist_45_runtime_current.npz"
CLASSIFIER_SPECIALIST_234_REL_PATH = "models/prima_multidia_specialist_234_runtime_current.npz"
SPECIALIST_234_MARGIN_MAX = 0.25
TRIAGEM_FEATURE_RESIZE_DEFAULT = (28, 64)
TRIAGEM_FEATURE_HIST_BINS_DEFAULT = 12
TRIAGEM_GUARDS_ENABLED = True
TRIAGEM_GUARD_ANTI_CV_ENABLED = False  # desativado em 2026-07-10: calibrado pro vies de falso-CV do SGD antigo; com o candidato logreg (feature baseline) converteria CV real em CD.
TRIAGEM_GUARD_AREA_RESIZE = (80, 160)
TRIAGEM_GUARD_ANTI_SC_AREA_MIN = 0.32
TRIAGEM_GUARD_ANTI_CV_AREA_MIN = 0.40
TRIAGEM_GUARD_CV_CD_MARGIN_MAX = 120.0
TRIAGEM_GUARD_CE_CD_MARGIN_MAX = 35.0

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

ORIENTACAO_RIB_EROSION_ITERATIONS = 8
GRABCUT_CROP_DOWNSAMPLE = 6
GRABCUT_CROP_MARGIN_X = 24
GRABCUT_CROP_MARGIN_Y = 14
GRABCUT_CROP_RECT_X_FRAC = 0.02
GRABCUT_CROP_RECT_Y_FRAC = 0.01
GRABCUT_CROP_RECT_W_FRAC = 0.96
GRABCUT_CROP_RECT_H_FRAC = 0.98
GRABCUT_CROP_RETRY_RECT_X_FRAC = 0.10
GRABCUT_CROP_RETRY_RECT_Y_FRAC = 0.04
GRABCUT_CROP_RETRY_RECT_W_FRAC = 0.80
GRABCUT_CROP_RETRY_RECT_H_FRAC = 0.92
GRABCUT_CROP_PAD_X = 12
GRABCUT_CROP_BGMODEL_EDGE_FRAC = 0.07
GRABCUT_CROP_BGMODEL_CENTRAL_X0_FRAC = 0.10
GRABCUT_CROP_BGMODEL_CENTRAL_X1_FRAC = 0.88
GRABCUT_CROP_BGMODEL_Y_DELTA = 9.0
GRABCUT_CROP_BGMODEL_WARM_DELTA = 2.0
GRABCUT_CROP_BGMODEL_STD_MIN = 2.0
GRABCUT_CROP_BGMODEL_MIN_Y = 52.0
GRABCUT_CROP_BGMODEL_LEFT_RIGHT_EXTRA_Y = 5.0
GRABCUT_CROP_BGMODEL_LEFT_RIGHT_EXTRA_WARM = 5.0
GRABCUT_CROP_BGMODEL_MIN_AREA_KEEP_RATIO = 0.72
GRABCUT_CROP_BGMODEL_FULLRES_ITER = 3
GRABCUT_CROP_BGMODEL_PRECUT_LEFT_FRAC = 0.08
GRABCUT_CROP_BGMODEL_PRECUT_RIGHT_FRAC = 0.08
GRABCUT_CROP_BGMODEL_BELLY_TOP_FRAC = 0.52
GRABCUT_CROP_BGMODEL_BELLY_BOTTOM_FRAC = 0.98
GRABCUT_CROP_BGMODEL_BELLY_PROPAGATE_ITER = 10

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
FAT_AGGRESSIVE_SUPPORT_Y_QUANTILE = 0.05
FAT_AGGRESSIVE_WARM_LAB_B_QUANTILE = 0.10
FAT_AGGRESSIVE_WARM_GB_QUANTILE = 0.18
FAT_AGGRESSIVE_WHITE_Y_QUANTILE = 0.55
FAT_AGGRESSIVE_WHITE_CHROMA_QUANTILE = 0.93
FAT_AGGRESSIVE_SAT_QUANTILE = 0.98
FAT_AGGRESSIVE_REDELTA_QUANTILE = 0.96
FAT_AGGRESSIVE_MIN_COMPONENT_AREA = 24
FAT_SOFT_RESCUE_Y_MIN = 108.0
FAT_SOFT_RESCUE_CHROMA_MAX = 86.0
FAT_SOFT_RESCUE_REDELTA_MAX = 16.0
FAT_SOFT_RESCUE_SAT_MAX = 0.46
FAT_SOFT_RESCUE_LOCAL_MIN = -6.0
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

SPECIALIST_45_PROMOTION_THRESHOLD = 0.90
RULE6_MIN_ROI1_NORM = 90.6
RULE6_MIN_ROI4_NORM = 50.5
RULE6_MAX_ROI4_NORM = 53.5
FAT_METHOD_VERSION = "relative_warm_v4_surface_guard_v1"
FAT_METHOD_REFERENCE_DIR = "resultados/gordura_estudo_2026-04-03_relative_warm_v4/grabcut_crop"
FAT_METHOD_VALIDATION_DIR = "resultados/gordura_teste_2026-04-06_mid_surface_component_v3_fastgate/grabcut_crop"


def rgb_to_lab_l_b(rgb):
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
    fx = np.where(x > epsilon, np.cbrt(x), ((kappa * x) + 16.0) / 116.0)
    fy = np.where(y_xyz > epsilon, np.cbrt(y_xyz), ((kappa * y_xyz) + 16.0) / 116.0)
    fz = np.where(z > epsilon, np.cbrt(z), ((kappa * z) + 16.0) / 116.0)
    lab_l = ((116.0 * fy) - 16.0).astype(np.float32)
    lab_b = (200.0 * (fy - fz)).astype(np.float32)
    return lab_l, lab_b
ULTIMA_DATA_LIMPEZA_IMAGENS = None
_ORIENTACAO_MODEL_BUNDLE = None
_TRIAGEM_MODEL_BUNDLE = None
_CLASSIFIER_BASE_SVC_BUNDLE = None
_CLASSIFIER_ORDINAL_BUNDLE = None
_CLASSIFIER_SPECIALIST_45_BUNDLE = None
_CLASSIFIER_SPECIALIST_234_BUNDLE = None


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
class ResultadoZonaAnatomica:
    name: str
    output_name: str
    label: str
    top: int
    bottom: int
    side: str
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
    lim_excessiva_tot: float = 26.0
    lim_excessiva_roi: float = 35.0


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
    model_path = Path(get_path(ORIENTACAO_MODEL_REL_PATH)).resolve()
    if not model_path.exists():
        logging.warning("[ORIENTACAO] Modelo nao encontrado em %s", model_path)
        _ORIENTACAO_MODEL_BUNDLE = False
        return None
    try:
        data = np.load(model_path, allow_pickle=False)
        _ORIENTACAO_MODEL_BUNDLE = {
            "classes": data["classes"].astype(str),
            "mean": data["mean"].astype(np.float32),
            "scale": np.where(data["scale"].astype(np.float32) == 0.0, 1.0, data["scale"].astype(np.float32)),
            "coef": data["coef"].astype(np.float32),
            "intercept": data["intercept"].astype(np.float32),
        }
        logging.info("[ORIENTACAO] Modelo carregado de %s", model_path)
    except Exception as exc:
        logging.exception("[ORIENTACAO] Falha ao carregar modelo %s: %s", model_path, exc)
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


def load_triagem_model():
    global _TRIAGEM_MODEL_BUNDLE
    if _TRIAGEM_MODEL_BUNDLE is not None:
        return _TRIAGEM_MODEL_BUNDLE
    model_path = Path(get_path(TRIAGEM_MODEL_REL_PATH)).resolve()
    if not model_path.exists():
        logging.warning("[TRIAGEM] Modelo nao encontrado em %s", model_path)
        _TRIAGEM_MODEL_BUNDLE = False
        return None
    try:
        data = np.load(model_path, allow_pickle=False)
        resize_arr = data["resize_wh"] if "resize_wh" in data.files else np.asarray(TRIAGEM_FEATURE_RESIZE_DEFAULT, dtype=np.int32)
        hist_arr = data["hist_bins"] if "hist_bins" in data.files else np.asarray([TRIAGEM_FEATURE_HIST_BINS_DEFAULT], dtype=np.int32)
        resize_wh = tuple(int(v) for v in np.asarray(resize_arr).tolist())
        hist_bins = int(np.asarray(hist_arr).ravel()[0])
        _TRIAGEM_MODEL_BUNDLE = {
            "classes": data["classes"].astype(str),
            "mean": data["mean"].astype(np.float32),
            "scale": np.where(data["scale"].astype(np.float32) == 0.0, 1.0, data["scale"].astype(np.float32)),
            "coef": data["coef"].astype(np.float32),
            "intercept": data["intercept"].astype(np.float32),
            "resize_wh": resize_wh,
            "hist_bins": hist_bins,
        }
        logging.info("[TRIAGEM] Modelo carregado de %s", model_path)
    except Exception as exc:
        logging.exception("[TRIAGEM] Falha ao carregar modelo %s: %s", model_path, exc)
        _TRIAGEM_MODEL_BUNDLE = False
        return None
    return _TRIAGEM_MODEL_BUNDLE


def extract_triagem_feature(rgb_uint8: np.ndarray, model_bundle) -> np.ndarray:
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
    feature = np.concatenate(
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
    return feature


def predict_triagem_model(model_bundle, rgb_uint8: np.ndarray) -> tuple[str, np.ndarray]:
    x = extract_triagem_feature(rgb_uint8, model_bundle)
    x_norm = (x - model_bundle["mean"]) / model_bundle["scale"]
    scores = ((model_bundle["coef"] @ x_norm) + model_bundle["intercept"]).astype(np.float32)
    classes = model_bundle["classes"].astype(str)
    return str(classes[int(np.argmax(scores))]).upper(), scores


def triagem_scores_por_classe(model_bundle, scores: np.ndarray | None) -> dict[str, float]:
    if scores is None:
        return {}
    classes = model_bundle["classes"].astype(str)
    return {str(cls).upper(): float(score) for cls, score in zip(classes, scores)}


def estimar_area_visual_triagem(rgb_uint8: np.ndarray) -> tuple[float, float]:
    gray = Image.fromarray(rgb_uint8.astype(np.uint8), mode="RGB").convert("L").resize(TRIAGEM_GUARD_AREA_RESIZE)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    threshold = max(0.18, float(np.percentile(arr, 20) + 0.08))
    area = float((arr > threshold).mean())
    return area, threshold


def aplicar_guardas_triagem(
    triagem_sigla: str,
    triagem_scores: np.ndarray | None,
    triagem_model,
    rgb_uint8: np.ndarray,
) -> tuple[str, dict[str, float | str | bool]]:
    debug: dict[str, float | str | bool] = {"enabled": bool(TRIAGEM_GUARDS_ENABLED), "changed": False, "raw": triagem_sigla}
    if not TRIAGEM_GUARDS_ENABLED or triagem_scores is None or not triagem_model:
        return triagem_sigla, debug
    scores = triagem_scores_por_classe(triagem_model, triagem_scores)
    area, threshold = estimar_area_visual_triagem(rgb_uint8)
    debug.update({"area": area, "threshold": threshold})

    final_sigla = triagem_sigla
    if final_sigla == "SC" and area > TRIAGEM_GUARD_ANTI_SC_AREA_MIN:
        candidatas = [sigla for sigla in ("CE", "CD", "CV") if sigla in scores]
        if candidatas:
            final_sigla = max(candidatas, key=lambda sigla: scores.get(sigla, -np.inf))
            debug["motivo"] = "anti_sc_area"

    if TRIAGEM_GUARD_ANTI_CV_ENABLED and final_sigla == "CV" and area > TRIAGEM_GUARD_ANTI_CV_AREA_MIN:
        score_cv = scores.get("CV", -np.inf)
        score_cd = scores.get("CD", -np.inf)
        score_ce = scores.get("CE", -np.inf)
        margem_cv_cd = score_cv - score_cd
        margem_ce_cd = score_ce - score_cd
        debug.update({"margem_cv_cd": margem_cv_cd, "margem_ce_cd": margem_ce_cd})
        if margem_cv_cd < TRIAGEM_GUARD_CV_CD_MARGIN_MAX and margem_ce_cd < TRIAGEM_GUARD_CE_CD_MARGIN_MAX:
            final_sigla = "CD"
            debug["motivo"] = "anti_cv_cd_area_margem"

    debug["final"] = final_sigla
    debug["changed"] = final_sigla != triagem_sigla
    return final_sigla, debug


def load_classifier_base_svc_model():
    global _CLASSIFIER_BASE_SVC_BUNDLE
    if _CLASSIFIER_BASE_SVC_BUNDLE is not None:
        return _CLASSIFIER_BASE_SVC_BUNDLE
    model_path = Path(get_path(CLASSIFIER_BASE_SVC_REL_PATH)).resolve()
    if not model_path.exists():
        logging.warning("[CLASSIF] Base SVC nao encontrado em %s", model_path)
        _CLASSIFIER_BASE_SVC_BUNDLE = False
        return None
    try:
        data = np.load(model_path, allow_pickle=False)
        scale = data["scale"].astype(np.float32)
        _CLASSIFIER_BASE_SVC_BUNDLE = {
            "feature_names": data["feature_names"].astype(str),
            "classes": data["classes"].astype(np.int32),
            "mean": data["mean"].astype(np.float32),
            "scale": np.where(scale == 0.0, 1.0, scale),
            "support_vectors": data["support_vectors"].astype(np.float32),
            "n_support": data["n_support"].astype(np.int32),
            "dual_coef": data["dual_coef"].astype(np.float32),
            "intercept": data["intercept"].astype(np.float32),
            "gamma": float(data["gamma"]),
            "probA": data["probA"].astype(np.float32),
            "probB": data["probB"].astype(np.float32),
        }
        logging.info("[CLASSIF] Base SVC carregado de %s", model_path)
    except Exception as exc:
        logging.exception("[CLASSIF] Falha ao carregar base SVC %s: %s", model_path, exc)
        _CLASSIFIER_BASE_SVC_BUNDLE = False
        return None
    return _CLASSIFIER_BASE_SVC_BUNDLE


def load_classifier_ordinal_model():
    global _CLASSIFIER_ORDINAL_BUNDLE
    if _CLASSIFIER_ORDINAL_BUNDLE is not None:
        return _CLASSIFIER_ORDINAL_BUNDLE
    model_path = Path(get_path(CLASSIFIER_ORDINAL_REL_PATH)).resolve()
    if not model_path.exists():
        logging.warning("[CLASSIF] Ordinal nao encontrado em %s", model_path)
        _CLASSIFIER_ORDINAL_BUNDLE = False
        return None
    try:
        data = np.load(model_path, allow_pickle=False)
        scale = data["scale"].astype(np.float32)
        _CLASSIFIER_ORDINAL_BUNDLE = {
            "feature_names": data["feature_names"].astype(str),
            "mean": data["mean"].astype(np.float32),
            "scale": np.where(scale == 0.0, 1.0, scale),
            "coef": data["coef"].astype(np.float32),
            "intercept": data["intercept"].astype(np.float32),
        }
        logging.info("[CLASSIF] Ordinal carregado de %s", model_path)
    except Exception as exc:
        logging.exception("[CLASSIF] Falha ao carregar ordinal %s: %s", model_path, exc)
        _CLASSIFIER_ORDINAL_BUNDLE = False
        return None
    return _CLASSIFIER_ORDINAL_BUNDLE


def load_classifier_specialist_45_model():
    global _CLASSIFIER_SPECIALIST_45_BUNDLE
    if _CLASSIFIER_SPECIALIST_45_BUNDLE is not None:
        return _CLASSIFIER_SPECIALIST_45_BUNDLE
    model_path = Path(get_path(CLASSIFIER_SPECIALIST_45_REL_PATH)).resolve()
    if not model_path.exists():
        logging.warning("[CLASSIF] Specialist 4x5 nao encontrado em %s", model_path)
        _CLASSIFIER_SPECIALIST_45_BUNDLE = False
        return None
    try:
        data = np.load(model_path, allow_pickle=False)
        scale = data["scale"].astype(np.float32)
        _CLASSIFIER_SPECIALIST_45_BUNDLE = {
            "feature_names": data["feature_names"].astype(str),
            "median": data["median"].astype(np.float32),
            "mean": data["mean"].astype(np.float32),
            "scale": np.where(scale == 0.0, 1.0, scale),
            "coef": data["coef"].astype(np.float32),
            "intercept": data["intercept"].astype(np.float32),
            "classes": data["classes"].astype(np.int32),
            "threshold": float(data["threshold"]),
        }
        logging.info("[CLASSIF] Specialist 4x5 carregado de %s", model_path)
    except Exception as exc:
        logging.exception("[CLASSIF] Falha ao carregar specialist 4x5 %s: %s", model_path, exc)
        _CLASSIFIER_SPECIALIST_45_BUNDLE = False
        return None
    return _CLASSIFIER_SPECIALIST_45_BUNDLE


def load_classifier_specialist_234_model():
    global _CLASSIFIER_SPECIALIST_234_BUNDLE
    if _CLASSIFIER_SPECIALIST_234_BUNDLE is not None:
        return _CLASSIFIER_SPECIALIST_234_BUNDLE
    model_path = Path(get_path(CLASSIFIER_SPECIALIST_234_REL_PATH)).resolve()
    if not model_path.exists():
        logging.warning("[CLASSIF] Specialist 2x3x4 nao encontrado em %s", model_path)
        _CLASSIFIER_SPECIALIST_234_BUNDLE = False
        return None
    try:
        data = np.load(model_path, allow_pickle=False)
        scale = data["scale"].astype(np.float32)
        _CLASSIFIER_SPECIALIST_234_BUNDLE = {
            "feature_names": data["feature_names"].astype(str),
            "classes": data["classes"].astype(np.int32),
            "mean": data["mean"].astype(np.float32),
            "scale": np.where(scale == 0.0, 1.0, scale),
            "support_vectors": data["support_vectors"].astype(np.float32),
            "n_support": data["n_support"].astype(np.int32),
            "dual_coef": data["dual_coef"].astype(np.float32),
            "intercept": data["intercept"].astype(np.float32),
            "gamma": float(data["gamma"]),
            "probA": data["probA"].astype(np.float32),
            "probB": data["probB"].astype(np.float32),
            "threshold": float(data["threshold"]),
        }
        logging.info("[CLASSIF] Specialist 2x3x4 carregado de %s", model_path)
    except Exception as exc:
        logging.exception("[CLASSIF] Falha ao carregar specialist 2x3x4 %s: %s", model_path, exc)
        _CLASSIFIER_SPECIALIST_234_BUNDLE = False
        return None
    return _CLASSIFIER_SPECIALIST_234_BUNDLE


def _sigmoid_predict_runtime(decision: float, prob_a: float, prob_b: float) -> float:
    f_apb = (prob_a * decision) + prob_b
    if f_apb >= 0.0:
        return float(np.exp(-f_apb) / (1.0 + np.exp(-f_apb)))
    return float(1.0 / (1.0 + np.exp(f_apb)))


def _multiclass_probability_runtime(pairwise_prob: np.ndarray) -> np.ndarray:
    k = pairwise_prob.shape[0]
    p = np.full(k, 1.0 / max(k, 1), dtype=np.float64)
    q = np.zeros((k, k), dtype=np.float64)
    for t in range(k):
        for j in range(t):
            q[t, t] += pairwise_prob[j, t] * pairwise_prob[j, t]
            q[t, j] = q[j, t]
        for j in range(t + 1, k):
            q[t, t] += pairwise_prob[j, t] * pairwise_prob[j, t]
            q[t, j] = -pairwise_prob[j, t] * pairwise_prob[t, j]
    max_iter = max(100, k)
    eps = 0.005 / max(k, 1)
    for _ in range(max_iter):
        q_p = q @ p
        p_q_p = float(np.sum(p * q_p))
        max_error = float(np.max(np.abs(q_p - p_q_p)))
        if max_error < eps:
            break
        for t in range(k):
            if q[t, t] <= 0.0:
                continue
            diff = (-q_p[t] + p_q_p) / q[t, t]
            p[t] += diff
            denom = 1.0 + diff
            p_q_p = (p_q_p + diff * ((diff * q[t, t]) + (2.0 * q_p[t]))) / max(denom * denom, 1e-12)
            q_p = (q_p + (diff * q[:, t])) / max(denom, 1e-12)
            p /= max(denom, 1e-12)
    p = np.clip(p, 0.0, 1.0)
    p /= max(float(p.sum()), 1e-12)
    return p.astype(np.float32)


def predict_classifier_base_svc(model_bundle, features: np.ndarray) -> tuple[int, np.ndarray]:
    x_norm = (features.astype(np.float32) - model_bundle["mean"]) / model_bundle["scale"]
    sv = model_bundle["support_vectors"]
    gamma = float(model_bundle["gamma"])
    diff = sv - x_norm[None, :]
    kvalues = np.exp(-gamma * np.sum(diff * diff, axis=1, dtype=np.float32)).astype(np.float32)

    classes = model_bundle["classes"].astype(np.int32)
    nr_class = int(classes.size)
    n_support = model_bundle["n_support"].astype(np.int32)
    dual_coef = model_bundle["dual_coef"].astype(np.float32)
    intercept = model_bundle["intercept"].astype(np.float32)
    prob_a = model_bundle["probA"].astype(np.float32)
    prob_b = model_bundle["probB"].astype(np.float32)

    starts = np.zeros(nr_class, dtype=np.int32)
    for idx in range(1, nr_class):
        starts[idx] = starts[idx - 1] + n_support[idx - 1]

    votes = np.zeros(nr_class, dtype=np.int32)
    pairwise = np.zeros((nr_class, nr_class), dtype=np.float32)
    p = 0
    for i in range(nr_class):
        for j in range(i + 1, nr_class):
            si = int(starts[i])
            sj = int(starts[j])
            ci = int(n_support[i])
            cj = int(n_support[j])
            coef_i = dual_coef[j - 1]
            coef_j = dual_coef[i]
            decision = 0.0
            if ci > 0:
                decision += float(np.dot(coef_i[si:si + ci], kvalues[si:si + ci]))
            if cj > 0:
                decision += float(np.dot(coef_j[sj:sj + cj], kvalues[sj:sj + cj]))
            decision += float(intercept[p])
            if decision > 0.0:
                votes[i] += 1
            else:
                votes[j] += 1
            pij = _sigmoid_predict_runtime(decision, float(prob_a[p]), float(prob_b[p]))
            pij = min(max(pij, 1e-7), 1.0 - 1e-7)
            pairwise[i, j] = pij
            pairwise[j, i] = 1.0 - pij
            p += 1

    probs = _multiclass_probability_runtime(pairwise)
    pred_idx = int(np.argmax(probs))
    vote_idx = int(np.argmax(votes))
    if votes[vote_idx] > votes[pred_idx]:
        pred_idx = vote_idx
    return int(classes[pred_idx]), probs


def predict_classifier_ordinal(model_bundle, features: np.ndarray) -> tuple[int, np.ndarray]:
    x_norm = (features.astype(np.float32) - model_bundle["mean"]) / model_bundle["scale"]
    logits = (model_bundle["coef"] @ x_norm) + model_bundle["intercept"]
    probs = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    for idx in range(1, probs.size):
        if probs[idx] > probs[idx - 1]:
            probs[idx] = probs[idx - 1]
    class_probs = np.zeros(5, dtype=np.float32)
    class_probs[0] = 1.0 - probs[0]
    class_probs[1] = probs[0] - probs[1]
    class_probs[2] = probs[1] - probs[2]
    class_probs[3] = probs[2] - probs[3]
    class_probs[4] = probs[3]
    class_probs = np.clip(class_probs, 0.0, 1.0)
    class_probs /= max(float(class_probs.sum()), 1e-6)
    return int(np.argmax(class_probs) + 1), class_probs


def predict_classifier_specialist_45(model_bundle, features: np.ndarray) -> float:
    x = features.astype(np.float32).copy()
    nan_mask = ~np.isfinite(x)
    if nan_mask.any():
        x[nan_mask] = model_bundle["median"][nan_mask]
    x_norm = (x - model_bundle["mean"]) / model_bundle["scale"]
    logits = float(np.dot(model_bundle["coef"], x_norm) + model_bundle["intercept"])
    prob_pos = float(1.0 / (1.0 + np.exp(-logits)))
    classes = model_bundle["classes"].astype(np.int32)
    if classes.size == 2 and int(classes[1]) == 5:
        return prob_pos
    if classes.size == 2 and int(classes[0]) == 5:
        return 1.0 - prob_pos
    return prob_pos


def top2_classes_from_probs(probs: np.ndarray, classes: np.ndarray) -> tuple[int, int, float]:
    order = np.argsort(probs)[::-1]
    top1_idx = int(order[0])
    top2_idx = int(order[1]) if order.size > 1 else top1_idx
    top1 = int(classes[top1_idx])
    top2 = int(classes[top2_idx])
    margin = float(probs[top1_idx] - probs[top2_idx]) if order.size > 1 else 1.0
    return top1, top2, margin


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
    elif r.score_gordura >= params.lim_escassa_mais and r.score_gordura < params.lim_mediana:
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


def to_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def clamp_modbus_int(value: float) -> int:
    return max(ROI_INT_MIN, min(ROI_INT_MAX, int(round(value))))


def elapsed_ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def garantir_variaveis_base() -> None:
    base_vars = {
        "fps": 0.0,
        "keep_alive_frame": False,
    }
    for nome, valor in base_vars.items():
        if VarHandler.get(nome) is None:
            VarHandler.set(nome, valor)
    for nome, valor in ENTRADAS_MODBUS_DEFAULTS.items():
        if VarHandler.get(nome) is None:
            VarHandler.set(nome, valor)
    for nome, valor in SAIDAS_MODBUS_DEFAULTS.items():
        if VarHandler.get(nome) is None:
            VarHandler.set(nome, valor)


def entradas_modbus_habilitadas() -> dict:
    return {
        nome: to_int(VarHandler.get(nome), valor_default) == 1
        for nome, valor_default in ENTRADAS_MODBUS_DEFAULTS.items()
    }


def publicar_resultado_modbus(resultado: dict) -> None:
    for nome, valor_default in SAIDAS_MODBUS_DEFAULTS.items():
        VarHandler.set(nome, to_int(resultado.get(nome), valor_default))
    SysHandler.set("_ta_update", True)


def sincronizar_entradas_automacao(read_automation_atual):
    update_from_automation = SysHandler.get("_ta_update_from_automation")
    new_read_automation = SysHandler.get("_ta_read_update")
    houve_atualizacao = bool(update_from_automation)
    if read_automation_atual != new_read_automation:
        houve_atualizacao = True
        read_automation_atual = new_read_automation.copy()
    return read_automation_atual, houve_atualizacao


def garantir_pastas_saida() -> tuple[Path, Path]:
    pasta_imagens = Path(get_path("auditabilidade/imagens")).resolve()
    pasta_csv = Path(get_path("auditabilidade/csv")).resolve()
    pasta_imagens.mkdir(parents=True, exist_ok=True)
    pasta_csv.mkdir(parents=True, exist_ok=True)
    logging.info("[AUDIT] Pasta base de imagens: %s", pasta_imagens)
    logging.info("[CSV] Pasta base de CSV: %s", pasta_csv)
    return pasta_imagens, pasta_csv


def nome_pasta_para_data(nome: str):
    try:
        return datetime.strptime(nome, "%Y-%m-%d").date()
    except ValueError:
        return None


def remover_arquivo_se_existir(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return


def limpar_pastas_imagens_antigas(pasta_imagens: Path, referencia: datetime | None = None) -> None:
    if not pasta_imagens.exists():
        return
    data_referencia = (referencia or datetime.now()).date()
    data_minima = data_referencia - timedelta(days=5)
    for item in pasta_imagens.iterdir():
        if item.is_dir():
            data_pasta = nome_pasta_para_data(item.name)
            if data_pasta is not None and data_pasta < data_minima:
                shutil.rmtree(item, ignore_errors=True)
                logging.info("[AUDIT] Pasta removida por retencao: %s", item)
        elif item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES:
            data_arquivo = datetime.fromtimestamp(item.stat().st_mtime).date()
            if data_arquivo < data_minima:
                remover_arquivo_se_existir(item)
                logging.info("[AUDIT] Arquivo legado removido por retencao: %s", item.name)


def preparar_pasta_imagens_saida(pasta_imagens: Path, referencia: datetime | None = None) -> Path:
    global ULTIMA_DATA_LIMPEZA_IMAGENS
    instante = referencia or datetime.now()
    data_atual = instante.date()
    if ULTIMA_DATA_LIMPEZA_IMAGENS != data_atual:
        try:
            limpar_pastas_imagens_antigas(pasta_imagens, instante)
        except Exception as exc:
            logging.error("[AUDIT] Falha ao limpar retencao de imagens: %s", exc)
        ULTIMA_DATA_LIMPEZA_IMAGENS = data_atual
    pasta_dia = pasta_imagens / instante.strftime("%Y-%m-%d")
    try:
        pasta_dia.mkdir(parents=True, exist_ok=True)
        return pasta_dia
    except Exception as exc:
        logging.error("[AUDIT] Falha ao criar pasta diaria %s: %s", pasta_dia, exc)
        raise RuntimeError(f"Falha ao criar pasta diaria de imagens: {pasta_dia}") from exc


def orientacao_para_sigla(orientacao_int: int) -> str:
    return ORIENTACOES.get(to_int(orientacao_int, 3), ORIENTACOES[3])["sigla"]


def orientacao_para_label(orientacao_int: int) -> str:
    return ORIENTACOES.get(to_int(orientacao_int, 3), ORIENTACOES[3])["label"]


def sigla_para_label(sigla: str) -> str:
    sigla = str(sigla).upper()
    for orientacao in ORIENTACOES.values():
        if orientacao["sigla"] == sigla:
            return orientacao["label"]
    return ORIENTACOES[3]["label"]


def label_para_sigla(label: str) -> str:
    label = str(label).upper()
    for orientacao in ORIENTACOES.values():
        if orientacao["label"] == label:
            return orientacao["sigla"]
    return ORIENTACOES[3]["sigla"]


def timestamp_nome_padrao() -> str:
    return datetime.now().strftime("%Y-%m-%d-%H-%M-%S-%f")


def timestamp_csv_padrao() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")


def classe_texto_para_sufixo_audit(classe_texto: str) -> str:
    base = str(classe_texto).strip().upper()
    if "-" in base:
        base = base.split("-", 1)[1]
    base = base.replace(" ", "_").replace("__", "_")
    return base or "SEM_CLASSIFICACAO"


def gerar_nomes_saida(resultado: dict) -> tuple[str, str]:
    timestamp_nome = str(resultado.get("timestamp_nome") or timestamp_nome_padrao())
    triagem_sigla = str(resultado.get("triagem_sigla") or orientacao_para_sigla(resultado.get("orientacao_int", 3))).upper()
    classe_texto = str(resultado.get("classe_texto") or "")
    sufixo_classe = classe_texto_para_sufixo_audit(classe_texto)
    nome_base = f"{timestamp_nome}-{triagem_sigla}-{sufixo_classe}"
    return f"{nome_base}.png", f"{timestamp_nome}-{triagem_sigla}-AUDIT_{sufixo_classe}.png"


def salvar_frame(path: Path, frame) -> None:
    t0 = time.perf_counter()
    if not path.parent.exists():
        logging.info("[AUDIT] Nao salvou imagem; pasta de destino nao existe: %s", path.parent)
        raise RuntimeError(f"Pasta de destino nao existe: {path.parent}")
    if not cv.imwrite(str(path), frame):
        logging.info("[AUDIT] Nao salvou imagem em: %s", path)
        raise RuntimeError(f"Falha ao salvar imagem: {path}")
    if not path.exists():
        logging.info("[AUDIT] Nao salvou imagem; arquivo nao existe apos gravacao: %s", path)
        raise RuntimeError(f"Arquivo de imagem nao encontrado apos gravacao: {path}")
    logging.info("[AUDIT] Imagem salva em: %s", path)
    logging.info("[PERF] etapa=salvar_frame arquivo=%s ms=%.2f", path.name, elapsed_ms(t0))


def salvar_imagens_saida(resultado: dict, pasta_imagens: Path, entradas: dict) -> tuple[Path | None, Path | None]:
    t0 = time.perf_counter()
    pasta_imagens_dia = preparar_pasta_imagens_saida(pasta_imagens)
    nome_original, nome_audit = gerar_nomes_saida(resultado)
    caminho_original = None
    caminho_audit = None
    if entradas["habilita_save_img_orig_int"]:
        caminho_original = pasta_imagens_dia / nome_original
        salvar_frame(caminho_original, resultado["frame_original"])
    if entradas["habilita_save_img_audit_int"]:
        caminho_audit = pasta_imagens_dia / nome_audit
        salvar_frame(caminho_audit, resultado["frame_audit"])
    logging.info("[PERF] etapa=salvar_imagens_saida ms=%.2f", elapsed_ms(t0))
    return caminho_original, caminho_audit


def csv_diario_path(pasta_csv: Path, timestamp_csv: str) -> Path:
    return pasta_csv / f"{timestamp_csv[:10]}-resultados.csv"


def nome_para_csv(path: Path | None) -> str:
    if path is None:
        return ""
    return path.name


def caminho_para_csv(path: Path | None) -> str:
    if path is None:
        return ""
    return str(path.parent)


def construir_linha_csv(resultado: dict, caminho_original: Path | None, caminho_audit: Path | None) -> dict:
    row = {
        "timestamp": str(resultado["timestamp_csv"]),
        "timestamp_nome": str(resultado.get("timestamp_nome") or ""),
        "arquivo_original": nome_para_csv(caminho_original),
        "caminho_original": caminho_para_csv(caminho_original),
        "arquivo_audit": nome_para_csv(caminho_audit),
        "caminho_audit": caminho_para_csv(caminho_audit),
        "tempo_analise_ms": to_int(resultado.get("tempo_analise_ms"), 0),
        "tempo_triagem_ms": to_int(resultado.get("tempo_triagem_ms"), 0),
        "tempo_segmentar_carcaca_ms": to_int(resultado.get("tempo_segmentar_carcaca_ms"), 0),
        "tempo_segmentar_gordura_ms": to_int(resultado.get("tempo_segmentar_gordura_ms"), 0),
        "tempo_metricas_ms": to_int(resultado.get("tempo_metricas_ms"), 0),
        "tempo_painel_ms": to_int(resultado.get("tempo_painel_ms"), 0),
        "triagem_int": to_int(resultado.get("triagem_int"), 0),
        "triagem_sigla": str(resultado.get("triagem_sigla") or orientacao_para_sigla(resultado.get("orientacao_int", 3))),
        "orientacao_int": to_int(resultado.get("orientacao_int"), 3),
        "orientacao_str": orientacao_para_sigla(resultado.get("orientacao_int", 3)),
        "classe_num": to_int(resultado.get("classe_num"), 0),
        "classe_texto": str(resultado.get("classe_texto") or ""),
        "score_gordura": f"{float(resultado.get('score_gordura', 0.0)):.2f}",
        "motivo_fluxo": str(resultado.get("motivo_fluxo") or ""),
        "gordura_total_int": to_int(resultado.get("gordura_total_int"), 0),
        "gordura_esquerda_int": to_int(resultado.get("gordura_esquerda_int"), 0),
        "gordura_direita_int": to_int(resultado.get("gordura_direita_int"), 0),
    }
    for roi_name in ROI_NAMES:
        row[f"{roi_name}_int"] = to_int(resultado.get(f"{roi_name}_int"), 0)
        for side_name in SIDE_NAMES:
            row[f"{roi_name}_{side_name}_int"] = to_int(resultado.get(f"{roi_name}_{side_name}_int"), 0)
    for zona_idx in range(1, 8):
        row[f"z{zona_idx}_int"] = to_int(resultado.get(f"z{zona_idx}_int"), 0)
    return row


def append_csv_diario(resultado: dict, pasta_csv: Path, caminho_original: Path | None, caminho_audit: Path | None) -> None:
    t0 = time.perf_counter()
    timestamp_csv = str(resultado.get("timestamp_csv") or timestamp_csv_padrao())
    resultado["timestamp_csv"] = timestamp_csv
    pasta_csv.mkdir(parents=True, exist_ok=True)
    if not pasta_csv.exists():
        logging.info("[CSV] Nao salvou CSV; pasta de destino nao existe: %s", pasta_csv)
        raise RuntimeError(f"Pasta de CSV nao existe: {pasta_csv}")
    csv_path = csv_diario_path(pasta_csv, timestamp_csv)
    existe = csv_path.exists()
    row = construir_linha_csv(resultado, caminho_original, caminho_audit)
    with csv_path.open("a", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=CSV_HEADERS)
        if not existe:
            writer.writeheader()
        writer.writerow(row)
    if not csv_path.exists():
        logging.info("[CSV] Nao salvou CSV; arquivo nao existe apos gravacao: %s", csv_path)
        raise RuntimeError(f"Arquivo CSV nao encontrado apos gravacao: {csv_path}")
    logging.info("[CSV] CSV salvo em: %s", csv_path)
    logging.info("[PERF] etapa=append_csv_diario arquivo=%s ms=%.2f", csv_path.name, elapsed_ms(t0))


def ftp_habilitado(entradas: dict) -> bool:
    return bool(FTP_ENABLED) and bool(entradas["habilita_send_ftp_int"])


def carregar_config_ftp() -> tuple[str, str, str, str, int] | None:
    ftp_host = str(FTP_HOST).strip()
    ftp_user = str(FTP_USER).strip()
    ftp_pass = str(FTP_PASS).strip()
    ftp_remote_dir = str(FTP_REMOTE_DIR).strip()
    ftp_port = to_int(FTP_PORT, DEFAULT_FTP_PORT)
    if not all([ftp_host, ftp_user, ftp_pass, ftp_remote_dir]):
        logging.warning("[FTP] Configuracao incompleta")
        return None
    return ftp_host, ftp_user, ftp_pass, ftp_remote_dir, ftp_port


def upload_paths_ftp(paths: list[Path], entradas: dict) -> list[str]:
    t0_total = time.perf_counter()
    if not ftp_habilitado(entradas):
        return []
    config = carregar_config_ftp()
    if config is None:
        return []
    ftp_host, ftp_user, ftp_pass, ftp_remote_dir, ftp_port = config
    existing_paths = [local_path for local_path in paths if local_path is not None and local_path.exists()]
    if not existing_paths:
        return []
    enviados: list[str] = []
    try:
        with ftplib.FTP(timeout=FTP_TIMEOUT_SECONDS) as ftp:
            ftp.connect(ftp_host, ftp_port)
            ftp.login(ftp_user, ftp_pass)
            ftp.cwd(ftp_remote_dir)
            for local_path in existing_paths:
                t0_arquivo = time.perf_counter()
                try:
                    with local_path.open("rb") as fp:
                        ftp.storbinary(f"STOR {local_path.name}", fp)
                    enviados.append(local_path.name)
                    logging.info("[FTP] Enviado: %s", local_path.name)
                    logging.info("[PERF] etapa=upload_ftp arquivo=%s ms=%.2f", local_path.name, elapsed_ms(t0_arquivo))
                except OSError as exc:
                    logging.error("[FTP] Falha ao abrir arquivo %s: %s", local_path.name, exc)
                except ftplib.all_errors as exc:
                    logging.error("[FTP] Erro ao enviar %s: %s", local_path.name, exc)
    except ftplib.all_errors as exc:
        logging.error("[FTP] Erro na conexao FTP: %s", exc)
    logging.info("[PERF] etapa=upload_paths_ftp arquivos=%s ms=%.2f", len(enviados), elapsed_ms(t0_total))
    return enviados


def processar_saida_final(resultado: dict, pasta_imagens: Path, pasta_csv: Path) -> None:
    t0_total = time.perf_counter()
    entradas = entradas_modbus_habilitadas()
    caminho_original = None
    caminho_audit = None
    t0_imagens = time.perf_counter()
    try:
        caminho_original, caminho_audit = salvar_imagens_saida(resultado, pasta_imagens, entradas)
    except Exception as exc:
        logging.error("[AUDIT] Falha ao salvar imagens de saida: %s", exc)
    logging.info("[PERF] etapa=saida_final_imagens ms=%.2f", elapsed_ms(t0_imagens))

    if entradas["habilita_save_log_csv_int"]:
        t0_csv = time.perf_counter()
        try:
            append_csv_diario(resultado, pasta_csv, caminho_original, caminho_audit)
            logging.info("[CSV] Linha adicionada ao diario do dia %s", str(resultado["timestamp_csv"])[:10])
        except Exception as exc:
            logging.error("[CSV] Falha ao gravar CSV diario: %s", exc)
        logging.info("[PERF] etapa=saida_final_csv ms=%.2f", elapsed_ms(t0_csv))

    caminhos_ftp = [caminho_original, caminho_audit]
    if entradas["habilita_save_log_csv_int"]:
        csv_path = csv_diario_path(pasta_csv, str(resultado.get("timestamp_csv") or timestamp_csv_padrao()))
        if csv_path.exists():
            caminhos_ftp.append(csv_path)

    caminhos_ftp_existentes = [path for path in caminhos_ftp if path is not None and path.exists()]
    t0_ftp = time.perf_counter()
    arquivos_enviados = upload_paths_ftp(caminhos_ftp, entradas)
    logging.info("[PERF] etapa=saida_final_ftp ms=%.2f", elapsed_ms(t0_ftp))
    if caminhos_ftp_existentes and not arquivos_enviados and ftp_habilitado(entradas):
        logging.warning("[FTP] Nenhum arquivo foi enviado apesar do FTP estar habilitado")
    logging.info("[PERF] etapa=processar_saida_final ms=%.2f", elapsed_ms(t0_total))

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


def label_orientacao_para_painel(rotulo: str) -> str:
    return sigla_para_label(rotulo)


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


def row_edges_runtime(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def build_mask_from_edges_runtime(
    h: int,
    w: int,
    left: np.ndarray,
    right: np.ndarray,
    row_has: np.ndarray,
) -> np.ndarray:
    x = np.arange(w, dtype=np.float32)[None, :]
    mask = (x >= left[:, None]) & (x <= right[:, None]) & row_has[:, None]
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_closing(mask, iterations=1)
    return componente_central(mask)


def refinar_contorno_regularizado_linhas(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask

    h, w = mask.shape
    left, right, row_has = row_edges_runtime(mask)
    rows = np.flatnonzero(row_has)
    if rows.size < 30:
        return mask

    left_smooth = ndi.percentile_filter(left, percentile=72.0, size=23, mode="nearest")
    right_smooth = ndi.percentile_filter(right, percentile=28.0, size=23, mode="nearest")
    left_smooth = ndi.gaussian_filter1d(left_smooth, sigma=2.8, mode="nearest")
    right_smooth = ndi.gaussian_filter1d(right_smooth, sigma=2.8, mode="nearest")
    right_smooth = np.maximum(right_smooth, left_smooth + 14.0)

    candidate = build_mask_from_edges_runtime(h, w, left_smooth, right_smooth, row_has)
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
    sample_y = np.linspace(float(ys[0]), float(ys[-1]), ORIENTACAO_PROFILE_SAMPLES)
    src_y = ys.astype(np.float32)
    left_i = np.interp(sample_y, src_y, left_reach[ys]).astype(np.float32)
    right_i = np.interp(sample_y, src_y, right_reach[ys]).astype(np.float32)
    width_i = np.maximum(left_i + right_i, 1e-3)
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
    chest_width = row_width[chest_mask]
    chest_cut = float(np.nanquantile(chest_width, PEITO_CHEST_PEAK_QUANTILE))
    chest_peak_mask = chest_mask & (row_width >= chest_cut)
    chest_asym = float(np.nanmedian((left_reach - right_reach)[chest_peak_mask])) if np.any(chest_peak_mask) else 0.0
    delta_left = left_inf - left_ref
    delta_right = right_inf - right_ref
    width_delta_score = delta_left - delta_right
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

def calcular_orientacao_carcaca(
    carcaca: np.ndarray,
    center_x: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
) -> ResultadoOrientacao:
    features, left_ref, right_ref, left_inf, right_inf = extrair_features_orientacao(carcaca, center_x, y, cb, cr)
    rotulo = "CV"
    model_bundle = load_orientacao_model()
    if model_bundle:
        try:
            rotulo = predict_orientacao_model(model_bundle, features)
        except Exception as exc:
            logging.exception("[ORIENTACAO] Falha na inferencia do modelo: %s", exc)
            rotulo = "CV"
    else:
        logging.warning("[ORIENTACAO] Modelo indisponivel; assumindo CV")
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
        carcaca_esq_px, gordura_esq_px, gordura_esq_pct, gordura_esq_int = calcular_percentual_regiao(
            carcaca_esquerda[top:bottom, :],
            gordura_esquerda[top:bottom, :],
        )
        carcaca_dir_px, gordura_dir_px, gordura_dir_pct, gordura_dir_int = calcular_percentual_regiao(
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
                carcaca_esquerda_px=carcaca_esq_px,
                gordura_esquerda_px=gordura_esq_px,
                gordura_esquerda_pct=gordura_esq_pct,
                gordura_esquerda_int=gordura_esq_int,
                carcaca_direita_px=carcaca_dir_px,
                gordura_direita_px=gordura_dir_px,
                gordura_direita_pct=gordura_dir_pct,
                gordura_direita_int=gordura_dir_int,
            )
        )
    return resultados


def coluna_side_por_triagem(triagem_sigla: str) -> str:
    sigla = str(triagem_sigla).upper()
    if sigla == "CE":
        return CE_COLUNA_SIDE
    if sigla == "CD":
        return CD_COLUNA_SIDE
    return CE_COLUNA_SIDE


def calcular_base_geometrica_zonas(carcaca: np.ndarray) -> tuple[int, int, int, dict[str, float]]:
    if not carcaca.any():
        return 0, 0, 0, {}
    row_has = carcaca.any(axis=1)
    ys = np.flatnonzero(row_has)
    if ys.size == 0:
        return 0, 0, 0, {}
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
    max_width_y = int(np.flatnonzero(row_has)[int(np.argmax(valid_width))]) if valid_width.size else top_body
    meta = {
        "body_top": float(top_body),
        "body_bottom": float(bottom_body),
        "body_h": float(body_h),
        "body_area_px": float(carcaca.sum()),
        "max_width_y": float(max_width_y),
        "max_width_px": float(width_smooth[max_width_y]) if valid_width.size else 0.0,
        "median_width_px": float(np.median(valid_width)) if valid_width.size else 0.0,
    }
    return top_body, bottom_body, body_h, meta


def selecionar_lados_anatomicos(
    esquerda: np.ndarray,
    direita: np.ndarray,
    coluna_side: str,
) -> tuple[np.ndarray, np.ndarray]:
    if coluna_side == "direita":
        return direita, esquerda
    return esquerda, direita


def mascara_zona_anatomica(
    shape: tuple[int, int],
    top: int,
    bottom: int,
    side: str,
    carcaca: np.ndarray,
    coluna_mask: np.ndarray,
    barriga_mask: np.ndarray,
) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[top:bottom, :] = True
    if side == "coluna":
        return mask & coluna_mask
    if side == "barriga":
        return mask & barriga_mask
    return mask & carcaca


def calcular_resultados_zonas_anatomicas(
    carcaca: np.ndarray,
    gordura: np.ndarray,
    carcaca_esquerda: np.ndarray,
    carcaca_direita: np.ndarray,
    gordura_esquerda: np.ndarray,
    gordura_direita: np.ndarray,
    triagem_sigla: str,
) -> list[ResultadoZonaAnatomica]:
    top_body, bottom_body, body_h, _ = calcular_base_geometrica_zonas(carcaca)
    if not carcaca.any() or body_h <= 0:
        return []
    coluna_mask, barriga_mask = selecionar_lados_anatomicos(
        carcaca_esquerda,
        carcaca_direita,
        coluna_side_por_triagem(triagem_sigla),
    )
    resultados: list[ResultadoZonaAnatomica] = []
    for output_name, label, name, start_frac, end_frac, side, color in ANATOMICAL7_ZONE_SPECS:
        z_top = top_body + int(round(body_h * start_frac))
        z_bottom = top_body + int(round(body_h * end_frac))
        z_top = max(top_body, min(z_top, bottom_body - 1))
        z_bottom = max(z_top + 1, min(z_bottom, bottom_body))
        zona_mask = mascara_zona_anatomica(
            carcaca.shape,
            z_top,
            z_bottom,
            side,
            carcaca,
            coluna_mask,
            barriga_mask,
        )
        ys_zone, xs_zone = np.where(zona_mask)
        if xs_zone.size:
            centroid_x = float(xs_zone.mean())
            centroid_y = float(ys_zone.mean())
        else:
            centroid_x = float(carcaca.shape[1] / 2.0)
            centroid_y = float((z_top + z_bottom) / 2.0)
        carcaca_px, gordura_px, gordura_pct, gordura_int = calcular_percentual_regiao(zona_mask, gordura & zona_mask)
        carcaca_esq_px, gordura_esq_px, gordura_esq_pct, gordura_esq_int = calcular_percentual_regiao(
            zona_mask & carcaca_esquerda,
            gordura_esquerda & zona_mask,
        )
        carcaca_dir_px, gordura_dir_px, gordura_dir_pct, gordura_dir_int = calcular_percentual_regiao(
            zona_mask & carcaca_direita,
            gordura_direita & zona_mask,
        )
        resultados.append(
            ResultadoZonaAnatomica(
                name=name,
                output_name=output_name,
                label=label,
                top=z_top,
                bottom=z_bottom,
                side=side,
                color=tuple(color),
                centroid_x=centroid_x,
                centroid_y=centroid_y,
                carcaca_px=carcaca_px,
                gordura_px=gordura_px,
                gordura_pct=gordura_pct,
                gordura_int=gordura_int,
                carcaca_esquerda_px=carcaca_esq_px,
                gordura_esquerda_px=gordura_esq_px,
                gordura_esquerda_pct=gordura_esq_pct,
                gordura_esquerda_int=gordura_esq_int,
                carcaca_direita_px=carcaca_dir_px,
                gordura_direita_px=gordura_dir_px,
                gordura_direita_pct=gordura_dir_pct,
                gordura_direita_int=gordura_dir_int,
            )
        )
    return resultados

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
    return x0, y0, x1, y1


def segmentar_carcaca_grabcut_crop(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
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
    small = cv.resize(
        crop,
        (max(8, cw // downsample), max(8, ch // downsample)),
        interpolation=cv.INTER_AREA,
    )
    hs, ws = small.shape[:2]
    small_rgb = small.astype(np.float32)
    small_ycbcr = np.asarray(Image.fromarray(small, mode="RGB").convert("YCbCr"), dtype=np.float32)
    small_y = small_ycbcr[..., 0]
    small_cb = small_ycbcr[..., 1]
    small_cr = small_ycbcr[..., 2]
    small_warm = (small_rgb[..., 0] - small_rgb[..., 2]) + (0.45 * (small_rgb[..., 1] - small_rgb[..., 2]))
    small_y_mean = ndi.uniform_filter(small_y, size=5)
    small_y_mean2 = ndi.uniform_filter(small_y * small_y, size=5)
    small_y_std = np.sqrt(np.maximum(small_y_mean2 - (small_y_mean * small_y_mean), 0.0))
    small_y_grad = np.hypot(ndi.sobel(small_y, axis=0), ndi.sobel(small_y, axis=1))

    def finalize_candidate(crop_mask: np.ndarray) -> np.ndarray:
        carcaca = np.zeros((h, w), dtype=bool)
        carcaca[y0:y1, x0:x1] = crop_mask
        carcaca = ndi.binary_closing(carcaca, iterations=1)
        carcaca = ndi.binary_fill_holes(carcaca)
        carcaca = componente_maior(carcaca)
        return ndi.binary_fill_holes(carcaca)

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

    def estimate_bright_background() -> np.ndarray:
        side_w = max(3, int(round(ws * 0.08)))
        border_sample = np.zeros((hs, ws), dtype=bool)
        border_sample[:, :side_w] = True
        border_sample[:, max(ws - side_w, 0):] = True
        border_y = small_y[border_sample]
        border_chroma = (np.abs(small_cb - 128.0) + np.abs(small_cr - 128.0))[border_sample]
        y_thr = float(max(132.0, np.percentile(border_y, 82)))
        chroma_thr = float(min(42.0, max(10.0, np.percentile(border_chroma, 60) + 4.0)))
        bright_bg = (small_y >= y_thr) & ((np.abs(small_cb - 128.0) + np.abs(small_cr - 128.0)) <= chroma_thr)
        bright_bg &= small_y_std <= max(8.0, np.percentile(small_y_std[border_sample], 88) + 1.5)
        bright_seed = np.zeros((hs, ws), dtype=bool)
        bright_seed[:, : max(2, side_w // 2)] = bright_bg[:, : max(2, side_w // 2)]
        bright_seed[:, max(ws - max(2, side_w // 2), 0):] = bright_bg[:, max(ws - max(2, side_w // 2), 0):]
        top_h = max(3, int(round(hs * 0.08)))
        bright_seed[:top_h, :] |= bright_bg[:top_h, :]
        bright_bg = ndi.binary_propagation(bright_seed, mask=bright_bg)
        return ndi.binary_closing(bright_bg, iterations=1)

    plate_bg, plate_like_soft, plate_stats = estimate_plate_background()
    bright_bg = estimate_bright_background()
    plate_like_soft_crop = cv.resize(
        plate_like_soft.astype(np.uint8) * 255,
        (cw, ch),
        interpolation=cv.INTER_NEAREST,
    ) > 0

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
        return score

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
        core &= central & ~plate_bg & ~bright_bg
        core = ndi.binary_opening(core, iterations=1)
        core = componente_central(core)
        if not core.any():
            fallback = central & ~plate_bg & ~bright_bg & (small_y > max(34.0, plate_stats["y_med"] - 8.0))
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

        support = (central & ~plate_bg & ~bright_bg) & (small_y > np.maximum(34.0, y_thr))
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

    def build_foreground_seed_contrast() -> np.ndarray:
        edge = max(2, int(round(ws * 0.08)))
        left_y = np.median(small_y[:, :edge], axis=1).astype(np.float32)
        right_y = np.median(small_y[:, ws - edge:], axis=1).astype(np.float32)
        left_warm = np.median(small_warm[:, :edge], axis=1).astype(np.float32)
        right_warm = np.median(small_warm[:, ws - edge:], axis=1).astype(np.float32)
        left_y = ndi.gaussian_filter1d(left_y, sigma=2.0, mode="nearest")
        right_y = ndi.gaussian_filter1d(right_y, sigma=2.0, mode="nearest")
        left_warm = ndi.gaussian_filter1d(left_warm, sigma=2.0, mode="nearest")
        right_warm = ndi.gaussian_filter1d(right_warm, sigma=2.0, mode="nearest")

        score_left = (0.55 * np.abs(small_y - left_y[:, None])) + (0.90 * np.abs(small_warm - left_warm[:, None])) + (0.45 * small_y_std)
        score_right = (0.55 * np.abs(small_y - right_y[:, None])) + (0.90 * np.abs(small_warm - right_warm[:, None])) + (0.45 * small_y_std)
        score = np.minimum(score_left, score_right)
        x_coords = np.arange(ws, dtype=np.float32)[None, :]
        candidate = (score > 10.5) & ((small_y > 40.0) | (small_y_std > 3.5))
        candidate &= (x_coords >= (ws * 0.04)) & (x_coords <= (ws * 0.92))
        candidate &= ~plate_bg & ~bright_bg
        seed = (score > 17.0) & candidate
        seed &= (x_coords >= (ws * 0.10)) & (x_coords <= (ws * 0.86))
        seed = ndi.binary_opening(seed, iterations=1)
        if seed.any():
            support = ndi.binary_closing(candidate, iterations=1)
            support = ndi.binary_dilation(support, iterations=1)
            seed = ndi.binary_dilation(seed, iterations=1)
            seed = ndi.binary_propagation(seed, mask=support | seed)
        return componente_central(seed)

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
        cleaned = ndi.binary_closing(cleaned, iterations=1)
        cleaned = ndi.binary_fill_holes(cleaned)
        if int(cleaned.sum()) < int(base_area * 0.58):
            return mask
        return cleaned if cleaned.any() else mask

    def run_grabcut_mask_seed(seed_mask: np.ndarray) -> np.ndarray:
        if not seed_mask.any():
            return np.zeros((h, w), dtype=bool)
        gc_mask = np.full((hs, ws), cv.GC_PR_BGD, dtype=np.uint8)
        border = 2
        gc_mask[:border, :] = cv.GC_BGD
        gc_mask[-border:, :] = cv.GC_BGD
        gc_mask[:, :border] = cv.GC_BGD
        gc_mask[:, -border:] = cv.GC_BGD
        gc_mask[:, int(ws * 0.94):] = cv.GC_BGD
        gc_mask[(plate_bg | bright_bg) & ~seed_mask] = cv.GC_BGD
        gc_mask[seed_mask] = cv.GC_PR_FGD
        core = ndi.binary_erosion(seed_mask, iterations=2)
        if core.any():
            gc_mask[core] = cv.GC_FGD
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv.grabCut(small, gc_mask, None, bgd_model, fgd_model, 1, cv.GC_INIT_WITH_MASK)
        crop_mask = np.isin(gc_mask, [cv.GC_FGD, cv.GC_PR_FGD])
        crop_mask = componente_maior(crop_mask)
        crop_mask = cv.resize(
            crop_mask.astype(np.uint8) * 255,
            (cw, ch),
            interpolation=cv.INTER_NEAREST,
        ) > 0
        return finalize_candidate(crop_mask)

    def run_grabcut_rect(rect_fracs: tuple[float, float, float, float]) -> np.ndarray:
        mask = np.zeros((hs, ws), dtype=np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        rect = (
            max(1, int(round(ws * rect_fracs[0]))),
            max(1, int(round(hs * rect_fracs[1]))),
            max(4, int(round(ws * rect_fracs[2]))),
            max(4, int(round(hs * rect_fracs[3]))),
        )
        cv.grabCut(small, mask, rect, bgd_model, fgd_model, 1, cv.GC_INIT_WITH_RECT)
        fg = np.where((mask == cv.GC_FGD) | (mask == cv.GC_PR_FGD), 255, 0).astype(np.uint8)
        fg = cv.morphologyEx(fg, cv.MORPH_OPEN, np.ones((1, 1), np.uint8), iterations=1)
        fg = cv.morphologyEx(fg, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
        contours_info = cv.findContours(fg, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        contours = contours_info[0] if len(contours_info) == 2 else contours_info[1]
        if not contours:
            return np.zeros((h, w), dtype=bool)
        largest = max(contours, key=cv.contourArea)
        clean = np.zeros_like(fg)
        cv.drawContours(clean, [largest], -1, 255, thickness=cv.FILLED)
        crop_mask = cv.resize(clean, (cw, ch), interpolation=cv.INTER_NEAREST) > 0
        return finalize_candidate(crop_mask)

    best_mask = run_grabcut_mask_seed(build_foreground_seed())
    best_score = score_candidate(best_mask)
    contrast_mask = run_grabcut_mask_seed(build_foreground_seed_contrast())
    contrast_score = score_candidate(contrast_mask)
    if contrast_score > (best_score + 0.12):
        best_mask = contrast_mask
        best_score = contrast_score

    rect_candidates = [
        (
            GRABCUT_CROP_RECT_X_FRAC,
            GRABCUT_CROP_RECT_Y_FRAC,
            GRABCUT_CROP_RECT_W_FRAC,
            GRABCUT_CROP_RECT_H_FRAC,
        ),
        (
            GRABCUT_CROP_RETRY_RECT_X_FRAC,
            GRABCUT_CROP_RETRY_RECT_Y_FRAC,
            GRABCUT_CROP_RETRY_RECT_W_FRAC,
            GRABCUT_CROP_RETRY_RECT_H_FRAC,
        ),
        (0.04, 0.02, 0.92, 0.96),
        (0.08, 0.02, 0.84, 0.96),
    ]
    for rect_fracs in rect_candidates:
        candidate = run_grabcut_rect(rect_fracs)
        score = score_candidate(candidate)
        if score > best_score:
            best_score = score
            best_mask = candidate
    cleaned_mask = remover_artefatos_placa(best_mask)
    cleaned_score = score_candidate(cleaned_mask)
    if cleaned_score >= (best_score - 0.18):
        best_mask = cleaned_mask
        best_score = cleaned_score
    collapsed_area_ratio = float(best_mask.sum()) / max(1.0, float(h * w))
    needs_plausibility_check = collapsed_area_ratio < 0.18 or best_score < 6.7
    if needs_plausibility_check:
        heuristic_fn = globals().get("segmentar_carcaca_heuristica")
        fallback_fn = globals().get("segmentar_carcaca_grabcut")
        if callable(heuristic_fn):
            heuristic_mask = heuristic_fn(rgb, y, cb, cr)
            heuristic_area = float(heuristic_mask.sum())
            crop_to_heuristic_ratio = float(best_mask.sum()) / max(heuristic_area, 1.0)
            if heuristic_area > 0.0 and crop_to_heuristic_ratio < 0.58 and callable(fallback_fn):
                fallback_mask = fallback_fn(rgb, y, cb, cr)
                fallback_score = score_candidate(fallback_mask)
                if fallback_score >= (best_score - 0.05):
                    best_mask = fallback_mask
    return best_mask


def segmentar_carcaca_grabcut_crop_bgmodel_grabcut_fullres(
    rgb: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
) -> np.ndarray:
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

    gc_mask = np.full((ch, cw), cv.GC_PR_BGD, dtype=np.uint8)
    border = max(3, int(round(cw * 0.02)))
    gc_mask[:, :border] = cv.GC_BGD
    gc_mask[:, max(cw - border, 0):] = cv.GC_BGD
    gc_mask[:2, :] = cv.GC_BGD
    gc_mask[max(ch - 2, 0):, :] = cv.GC_BGD
    gc_mask[candidate] = cv.GC_PR_FGD
    core = ndi.binary_erosion(candidate, iterations=2)
    if core.any():
        gc_mask[core] = cv.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv.grabCut(
        crop,
        gc_mask,
        None,
        bgd_model,
        fgd_model,
        GRABCUT_CROP_BGMODEL_FULLRES_ITER,
        cv.GC_INIT_WITH_MASK,
    )
    crop_mask = np.isin(gc_mask, [cv.GC_FGD, cv.GC_PR_FGD])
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
    pad_rows = 24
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
        return np.zeros((h, w), dtype=bool)

    mask_join = ndi.binary_closing(mask_join, iterations=1)
    mask_join = ndi.binary_fill_holes(mask_join)
    return componente_central(mask_join)


def _carcaca_row_bounds(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if not mask.any():
        return None
    row_has = mask.any(axis=1)
    if not row_has.any():
        return None
    left = np.argmax(mask, axis=1).astype(np.float32)
    right = (mask.shape[1] - 1 - np.argmax(mask[:, ::-1], axis=1)).astype(np.float32)
    widths = (right - left + 1.0).astype(np.float32)
    return row_has, left, widths


def _carcaca_band_width(mask: np.ndarray, start_frac: float, end_frac: float) -> float:
    bounds = _carcaca_row_bounds(mask)
    if bounds is None:
        return 0.0
    row_has, _, widths = bounds
    ys = np.flatnonzero(row_has)
    top = int(ys[0])
    bottom = int(ys[-1])
    body_h = bottom - top + 1
    if body_h <= 0:
        return 0.0
    y0 = top + int(round(body_h * start_frac))
    y1 = top + int(round(body_h * end_frac))
    y0 = max(top, min(y0, bottom))
    y1 = max(y0 + 1, min(y1, bottom + 1))
    band = widths[y0:y1]
    return float(np.median(band)) if band.size else 0.0


def _mask_touch_ratio_runtime(mask: np.ndarray) -> tuple[float, float]:
    if not mask.any():
        return 1.0, 1.0
    row_has = mask.any(axis=1)
    if not row_has.any():
        return 1.0, 1.0
    left_touch = float(np.mean(np.argmax(mask, axis=1)[row_has] <= 1))
    right_touch = float(
        np.mean((mask.shape[1] - 1 - np.argmax(mask[:, ::-1], axis=1))[row_has] >= (mask.shape[1] - 2))
    )
    return left_touch, right_touch


def _row_segments(mask_row: np.ndarray) -> list[tuple[int, int]]:
    xs = np.flatnonzero(mask_row)
    if xs.size == 0:
        return []
    splits = np.where(np.diff(xs) > 1)[0]
    starts = np.r_[xs[0], xs[splits + 1]]
    ends = np.r_[xs[splits], xs[-1]]
    return [(int(x0), int(x1)) for x0, x1 in zip(starts, ends)]


def _carcaca_bottom_row(mask: np.ndarray) -> int:
    if not mask.any():
        return -1
    row_has = mask.any(axis=1)
    ys = np.flatnonzero(row_has)
    return int(ys[-1]) if ys.size else -1


def preencher_gap_peito_simples(mask: np.ndarray) -> np.ndarray:
    bounds = _carcaca_row_bounds(mask)
    if bounds is None:
        return mask
    row_has, _, _ = bounds
    ys = np.flatnonzero(row_has)
    if ys.size == 0:
        return mask
    top = int(ys[0])
    bottom = int(ys[-1])
    body_h = bottom - top + 1
    if body_h <= 0:
        return mask

    h, w = mask.shape
    y0 = top + int(round(body_h * 0.60))
    y1 = top + int(round(body_h * 0.74))
    y0 = max(top, min(y0, bottom))
    y1 = max(y0 + 1, min(y1, bottom + 1))
    if y1 <= y0:
        return mask

    run_best: list[tuple[int, int, int]] = []
    run_curr: list[tuple[int, int, int]] = []
    left_x0_min = int(round(w * 0.20))
    left_x1_max = int(round(w * 0.44))
    right_x0_min = int(round(w * 0.55))

    for yy in range(y0, y1):
        segments = _row_segments(mask[yy])
        valid = None
        if len(segments) == 2:
            (left_x0, left_x1), (right_x0, right_x1) = segments
            left_w = left_x1 - left_x0 + 1
            right_w = right_x1 - right_x0 + 1
            gap = right_x0 - left_x1 - 1
            if (
                left_x0 >= left_x0_min
                and left_x1 <= left_x1_max
                and right_x0 >= right_x0_min
                and left_w >= 6
                and left_w <= 90
                and right_w >= 72
                and gap >= 42
                and gap <= 150
            ):
                valid = (yy, left_x1, right_x0)
        if valid is not None:
            run_curr.append(valid)
        else:
            if len(run_curr) > len(run_best):
                run_best = run_curr
            run_curr = []
    if len(run_curr) > len(run_best):
        run_best = run_curr

    if len(run_best) < 4:
        return mask

    fill = np.zeros_like(mask, dtype=bool)
    for yy, left_x1, right_x0 in run_best:
        fill[yy, left_x1 : right_x0 + 1] = True
    fill = ndi.binary_closing(fill, structure=np.ones((5, 7), dtype=bool), iterations=1)
    return mask | fill


def preferir_crop_continuacao_inferior(mask_atual: np.ndarray, mask_crop: np.ndarray) -> bool:
    if not mask_atual.any() or not mask_crop.any():
        return False
    bottom_atual = _carcaca_bottom_row(mask_atual)
    bottom_crop = _carcaca_bottom_row(mask_crop)
    if bottom_atual < 0 or bottom_crop < 0:
        return False
    if bottom_crop <= (bottom_atual + 90):
        return False

    area_atual = float(mask_atual.sum())
    area_crop = float(mask_crop.sum())
    if area_crop <= (area_atual * 1.04) or area_crop >= (area_atual * 1.28):
        return False

    largura_fundo_atual = _carcaca_band_width(mask_atual, 0.84, 0.99)
    largura_fundo_crop = _carcaca_band_width(mask_crop, 0.84, 0.99)
    if largura_fundo_crop <= max((largura_fundo_atual * 1.30), (largura_fundo_atual + 80.0)):
        return False

    left_touch, right_touch = _mask_touch_ratio_runtime(mask_crop)
    if left_touch > 0.06 or right_touch > 0.06:
        return False
    return True


def preferir_roi_join_em_carcaca_truncada(mask_atual: np.ndarray, mask_roi_join: np.ndarray) -> bool:
    if not mask_atual.any() or not mask_roi_join.any():
        return False
    area_atual = float(mask_atual.sum())
    area_roi_join = float(mask_roi_join.sum())
    if area_roi_join <= (area_atual * 0.94) or area_roi_join >= (area_atual * 1.22):
        return False

    largura_baixa_atual = _carcaca_band_width(mask_atual, 0.70, 0.94)
    largura_baixa_roi_join = _carcaca_band_width(mask_roi_join, 0.70, 0.94)
    if largura_baixa_roi_join <= max((largura_baixa_atual * 1.12), (largura_baixa_atual + 22.0)):
        return False

    largura_fundo_atual = _carcaca_band_width(mask_atual, 0.84, 0.99)
    largura_fundo_roi_join = _carcaca_band_width(mask_roi_join, 0.84, 0.99)
    if largura_fundo_roi_join <= max((largura_fundo_atual * 1.35), (largura_fundo_atual + 70.0)):
        return False

    left_touch, right_touch = _mask_touch_ratio_runtime(mask_roi_join)
    if left_touch > 0.02 or right_touch > 0.02:
        return False
    return True


def mesclar_roi_join_na_faixa_inferior(mask_atual: np.ndarray, mask_roi_join: np.ndarray) -> np.ndarray:
    if not mask_atual.any():
        return mask_roi_join
    if not mask_roi_join.any():
        return mask_atual

    bounds = _carcaca_row_bounds(mask_atual)
    if bounds is None:
        return mask_atual
    row_has, left, widths = bounds
    ys = np.flatnonzero(row_has)
    top = int(ys[0])
    bottom = int(ys[-1])
    body_h = bottom - top + 1
    if body_h <= 0:
        return mask_atual

    y_join = top + int(round(body_h * 0.72))
    y_join = max(0, min(y_join, mask_atual.shape[0] - 1))
    lower_band = np.zeros_like(mask_atual, dtype=bool)
    lower_band[y_join:, :] = True

    right = left + widths - 1.0
    allowed_band = np.zeros_like(mask_atual, dtype=bool)
    xs = np.arange(mask_atual.shape[1], dtype=np.float32)
    denom = float(max(bottom - y_join, 1))
    for yy in range(y_join, min(bottom + 1, mask_atual.shape[0])):
        if not row_has[yy]:
            continue
        rel = float(yy - y_join) / denom
        left_margin = 10.0 + (14.0 * rel)
        right_margin = 18.0 + (18.0 * rel)
        left_lim = left[yy] - left_margin
        right_lim = right[yy] + right_margin
        allowed_band[yy, :] = (xs >= left_lim) & (xs <= right_lim)

    merged = mask_atual | (mask_roi_join & lower_band & allowed_band)
    merged = ndi.binary_closing(merged, iterations=1)
    merged = ndi.binary_fill_holes(merged)
    merged = componente_central(merged)
    if not merged.any():
        return mask_atual

    area_atual = float(mask_atual.sum())
    area_merged = float(merged.sum())
    if area_merged <= area_atual or area_merged >= (area_atual * 1.18):
        return mask_atual

    left_touch, right_touch = _mask_touch_ratio_runtime(merged)
    if left_touch > 0.02 or right_touch > 0.02:
        return mask_atual
    return merged


def mesclar_crop_continuacao_inferior(mask_atual: np.ndarray, mask_crop: np.ndarray) -> np.ndarray:
    if not mask_atual.any():
        return mask_crop
    if not mask_crop.any():
        return mask_atual

    bounds = _carcaca_row_bounds(mask_atual)
    if bounds is None:
        return mask_atual
    row_has, _, _ = bounds
    ys = np.flatnonzero(row_has)
    top = int(ys[0])
    bottom = int(ys[-1])
    body_h = bottom - top + 1
    if body_h <= 0:
        return mask_atual

    split_y = top + int(round(body_h * 0.70))
    split_y = max(top, min(split_y, mask_atual.shape[0] - 1))
    lower_band = np.zeros_like(mask_atual, dtype=bool)
    lower_band[split_y:, :] = True

    raw = mask_atual.copy()
    raw[split_y:, :] = mask_crop[split_y:, :]
    lower_part = ndi.binary_closing(raw & lower_band, structure=np.ones((3, 51), dtype=bool), iterations=1)
    merged = mask_atual.copy()
    merged[split_y:, :] = lower_part[split_y:, :]
    merged = ndi.binary_closing(merged, iterations=1)
    merged = componente_central(merged)
    if not merged.any():
        return mask_atual

    run_best: list[tuple[int, int, int]] = []
    run_curr: list[tuple[int, int, int]] = []
    left_max = int(round(mask_atual.shape[1] * 0.12))
    right_min = int(round(mask_atual.shape[1] * 0.55))
    gap_min = 40
    gap_max = int(round(mask_atual.shape[1] * 0.42))
    scan_bottom = min(mask_atual.shape[0], split_y + 420)

    for yy in range(split_y, scan_bottom):
        segments = _row_segments(merged[yy])
        valid = None
        if len(segments) == 2:
            (left_x0, left_x1), (right_x0, right_x1) = segments
            left_w = left_x1 - left_x0 + 1
            right_w = right_x1 - right_x0 + 1
            gap = right_x0 - left_x1 - 1
            if (
                left_x0 <= left_max
                and right_x0 >= right_min
                and left_w >= 36
                and right_w >= 54
                and gap >= gap_min
                and gap <= gap_max
            ):
                valid = (yy, left_x1, right_x0)
        if valid is not None:
            run_curr.append(valid)
        else:
            if len(run_curr) > len(run_best):
                run_best = run_curr
            run_curr = []
    if len(run_curr) > len(run_best):
        run_best = run_curr

    if len(run_best) >= 18:
        bridge = np.zeros_like(mask_atual, dtype=bool)
        for yy, left_x1, right_x0 in run_best:
            bridge[yy, left_x1 : right_x0 + 1] = True
        bridge = ndi.binary_opening(bridge, structure=np.ones((3, 3), dtype=bool), iterations=1)
        bridge = ndi.binary_closing(bridge, structure=np.ones((5, 9), dtype=bool), iterations=1)
        bridge = componente_central(bridge)
        merged |= bridge

    merged = preencher_gap_peito_simples(merged)
    merged = componente_central(merged)
    if not merged.any():
        return mask_atual

    area_atual = float(mask_atual.sum())
    area_merged = float(merged.sum())
    if area_merged <= area_atual or area_merged >= (area_atual * 1.55):
        return mask_atual

    left_touch, right_touch = _mask_touch_ratio_runtime(merged)
    if left_touch > 0.06 or right_touch > 0.06:
        return mask_atual
    return merged


def segmentar_carcaca(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    base_mask = segmentar_carcaca_grabcut_crop_bgmodel_grabcut_fullres(rgb, y, cb, cr)
    crop_mask = segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)
    if preferir_crop_continuacao_inferior(base_mask, crop_mask):
        return refinar_contorno_regularizado_linhas(mesclar_crop_continuacao_inferior(base_mask, crop_mask))
    roi_join_mask = segmentar_carcaca_grabcut_crop_roi_join(rgb, y, cb, cr)
    if preferir_roi_join_em_carcaca_truncada(base_mask, roi_join_mask):
        return refinar_contorno_regularizado_linhas(mesclar_roi_join_na_faixa_inferior(base_mask, roi_join_mask))
    return refinar_contorno_regularizado_linhas(base_mask)


def segmentar_gordura(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray, carcaca: np.ndarray) -> np.ndarray:
    """
    Metodo `relative_warm_v4` com guardas de superficie validadas em 2026-04-06.

    Resumo operacional:
    - trabalha so dentro da mascara da carcaca
    - combina brilho relativo, baixa cromaticidade, baixa dominancia vermelha e calor tonal
    - exclui carne vermelha antes da propagacao principal
    - cresce `seed -> support`, aplica `warm_near` e depois vetos rasos de topo e meio
    - o veto do meio roda em fast-gate: so calcula textura/gradiente quando o componente ja e suspeito por cor
    """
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

    rows = np.flatnonzero(carcaca.any(axis=1))
    if rows.size and gordura.any():
        body_top = int(rows[0])
        body_bottom = int(rows[-1])
        y_frac = (np.arange(carcaca.shape[0], dtype=np.float32)[:, None] - body_top) / max(
            float(body_bottom - body_top),
            1.0,
        )
        depth = calcular_profundidade_borda_carcaca(carcaca)

        edge_yellow = carcaca & ~gordura
        edge_yellow &= depth >= 0.0
        edge_yellow &= depth <= 0.16
        edge_yellow &= y_frac >= 0.18
        edge_yellow &= y_frac <= 0.70
        edge_yellow &= warm_score >= quantile_clip(warm_score, carcaca, 0.42)
        edge_yellow &= bright_score >= quantile_clip(bright_score, carcaca, 0.20)
        edge_yellow &= lab_b >= quantile_clip(lab_b, carcaca, 0.34)
        edge_yellow &= red_delta <= quantile_clip(red_delta, carcaca, 0.98)
        edge_yellow &= sat_norm <= quantile_clip(sat_norm, carcaca, 0.99)
        edge_yellow &= chroma_l1 <= quantile_clip(chroma_l1, carcaca, 0.99)
        edge_yellow &= ndi.binary_dilation(gordura, iterations=12)
        edge_yellow = ndi.binary_closing(edge_yellow, iterations=1) & carcaca & ~gordura
        edge_yellow = filtrar_componentes(edge_yellow, min_area=10)

        labels_edge, total_edge = ndi.label(edge_yellow)
        edge_keep = np.zeros_like(gordura)
        warm_min = quantile_clip(warm_score, carcaca, 0.44)
        bright_min = quantile_clip(bright_score, carcaca, 0.20)
        for label_idx in range(1, total_edge + 1):
            component = labels_edge == label_idx
            if int(component.sum()) < 10:
                continue
            if (
                float(np.median(warm_score[component])) >= warm_min
                and float(np.median(bright_score[component])) >= bright_min
            ):
                edge_keep |= component
        if edge_keep.any():
            gordura |= edge_keep

        orange_edge = carcaca & ~gordura
        orange_edge &= depth >= 0.0
        orange_edge &= depth <= 0.18
        orange_edge &= y_frac >= 0.18
        orange_edge &= y_frac <= 0.70
        orange_edge &= warm_score >= quantile_clip(warm_score, carcaca, 0.44)
        orange_edge &= bright_score >= quantile_clip(bright_score, carcaca, 0.18)
        orange_edge &= lab_b >= quantile_clip(lab_b, carcaca, 0.32)
        orange_edge &= red_delta <= quantile_clip(red_delta, carcaca, 0.995)
        orange_edge &= sat_norm <= quantile_clip(sat_norm, carcaca, 0.995)
        orange_edge &= chroma_l1 <= quantile_clip(chroma_l1, carcaca, 0.995)
        orange_edge &= y >= quantile_clip(y, carcaca, 0.08)
        orange_edge &= ndi.binary_dilation(gordura, iterations=14)
        orange_edge = ndi.binary_closing(orange_edge, iterations=1) & carcaca & ~gordura
        orange_edge = filtrar_componentes(orange_edge, min_area=10)

        labels_orange, total_orange = ndi.label(orange_edge)
        orange_keep = np.zeros_like(gordura)
        for label_idx in range(1, total_orange + 1):
            component = labels_orange == label_idx
            area = int(component.sum())
            if area < 10:
                continue
            ys_comp, xs_comp = np.where(component)
            comp_h = int(ys_comp.max() - ys_comp.min() + 1)
            comp_w = int(xs_comp.max() - xs_comp.min() + 1)
            median_depth = float(np.median(depth[component]))
            median_y = float(np.median(y[component]))
            if (
                (comp_h >= 18 or comp_w <= 28 or median_depth <= 0.13)
                and median_y >= quantile_clip(y, carcaca, 0.10)
            ):
                orange_keep |= component
        if orange_keep.any():
            gordura |= orange_keep

    gordura = ndi.binary_fill_holes(gordura)
    gordura = ndi.binary_closing(gordura, iterations=2)
    gordura = filtrar_componentes(gordura, min_area=FAT_RELATIVE_MIN_COMPONENT_AREA)
    gordura = refinar_gordura_sem_carne_escura(rgb, y, cb, cr, carcaca, gordura)
    return gordura & carcaca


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
    gb = g - b
    max_channel = np.maximum(np.maximum(r, g), b)
    min_channel = np.minimum(np.minimum(r, g), b)
    sat_norm = (max_channel - min_channel) / np.maximum(max_channel, 1.0)
    hsv_v = max_channel / 255.0
    hls_l = ((max_channel + min_channel) * 0.5) / 255.0
    chroma_l1 = np.abs(cb - 128.0) + np.abs(cr - 128.0)
    lab_l, lab_b = rgb_to_lab_l_b(rgb)

    warm_score = (0.64 * robust_norm_in_mask(lab_b, carcaca)) + (
        0.36 * robust_norm_in_mask(gb, carcaca)
    )
    bright_score = (
        0.34 * robust_norm_in_mask(y, carcaca)
        + 0.28 * robust_norm_in_mask(lab_l, carcaca)
        + 0.22 * robust_norm_in_mask(hsv_v, carcaca)
        + 0.16 * robust_norm_in_mask(hls_l, carcaca)
    )

    bright_anchor = gordura & (
        (
            (bright_score >= quantile_clip(bright_score, carcaca, 0.58))
            & (warm_score >= quantile_clip(warm_score, carcaca, 0.34))
            & (chroma_l1 <= quantile_clip(chroma_l1, carcaca, 0.90))
        )
        | (
            (warm_score >= quantile_clip(warm_score, carcaca, 0.66))
            & (bright_score >= quantile_clip(bright_score, carcaca, 0.32))
        )
    )
    cold_shadow = gordura & (
        (bright_score <= quantile_clip(bright_score, carcaca, 0.46))
        & (warm_score <= quantile_clip(warm_score, carcaca, 0.54))
        & (lab_b <= quantile_clip(lab_b, carcaca, 0.46))
    )
    blue_gray_shadow = gordura & (
        (lab_b <= quantile_clip(lab_b, carcaca, 0.40))
        & (gb <= quantile_clip(gb, carcaca, 0.42))
        & (bright_score <= quantile_clip(bright_score, carcaca, 0.60))
    )
    red_dark_meat = gordura & (
        (red_delta >= quantile_clip(red_delta, carcaca, 0.68))
        & (sat_norm >= quantile_clip(sat_norm, carcaca, 0.48))
        & (bright_score <= quantile_clip(bright_score, carcaca, 0.62))
        & (warm_score <= quantile_clip(warm_score, carcaca, 0.64))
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

    cleaned = ndi.binary_opening(cleaned, iterations=1)
    cleaned = ndi.binary_closing(cleaned, iterations=1)
    cleaned = filtrar_componentes(cleaned, min_area=FAT_RELATIVE_MIN_COMPONENT_AREA)

    depth = calcular_profundidade_borda_carcaca(carcaca)
    lateral_keep = cleaned & (
        (depth >= 0.0)
        & (depth <= 0.28)
        & (warm_score >= quantile_clip(warm_score, carcaca, 0.10))
        & (bright_score >= quantile_clip(bright_score, carcaca, 0.18))
        & (chroma_l1 <= quantile_clip(chroma_l1, carcaca, 0.96))
        & (sat_norm <= quantile_clip(sat_norm, carcaca, 0.95))
    )
    lateral_keep = filtrar_componentes(lateral_keep, min_area=18)

    dark_suspicious = cleaned & (cold_shadow | blue_gray_shadow | red_dark_meat)
    if dark_suspicious.any():
        protected_dark = componentes_que_tocam_referencia(
            dark_suspicious,
            bright_anchor | lateral_keep,
            dilation=3,
        )
        cleaned &= ~(dark_suspicious & ~protected_dark)
        anchor_ring = ndi.binary_dilation(bright_anchor, iterations=9)
        cleaned &= ~(dark_suspicious & ~anchor_ring)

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
        edge_yellow &= warm_score >= quantile_clip(warm_score, carcaca, 0.42)
        edge_yellow &= bright_score >= quantile_clip(bright_score, carcaca, 0.20)
        edge_yellow &= lab_b >= quantile_clip(lab_b, carcaca, 0.34)
        edge_yellow &= red_delta <= quantile_clip(red_delta, carcaca, 0.98)
        edge_yellow &= sat_norm <= quantile_clip(sat_norm, carcaca, 0.99)
        edge_yellow &= chroma_l1 <= quantile_clip(chroma_l1, carcaca, 0.99)
        edge_yellow &= ndi.binary_dilation(cleaned, iterations=12)
        edge_yellow = ndi.binary_closing(edge_yellow, iterations=1) & carcaca & ~cleaned
        edge_yellow = filtrar_componentes(edge_yellow, min_area=10)

        labels_edge, total_edge = ndi.label(edge_yellow)
        edge_keep = np.zeros_like(cleaned)
        warm_min = quantile_clip(warm_score, carcaca, 0.44)
        bright_min = quantile_clip(bright_score, carcaca, 0.20)
        for label_idx in range(1, total_edge + 1):
            component = labels_edge == label_idx
            if int(component.sum()) < 10:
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
        orange_edge &= warm_score >= quantile_clip(warm_score, carcaca, 0.44)
        orange_edge &= bright_score >= quantile_clip(bright_score, carcaca, 0.18)
        orange_edge &= lab_b >= quantile_clip(lab_b, carcaca, 0.32)
        orange_edge &= red_delta <= quantile_clip(red_delta, carcaca, 0.995)
        orange_edge &= sat_norm <= quantile_clip(sat_norm, carcaca, 0.995)
        orange_edge &= chroma_l1 <= quantile_clip(chroma_l1, carcaca, 0.995)
        orange_edge &= y >= quantile_clip(y, carcaca, 0.08)
        orange_edge &= ndi.binary_dilation(cleaned, iterations=14)
        orange_edge = ndi.binary_closing(orange_edge, iterations=1) & carcaca & ~cleaned
        orange_edge = filtrar_componentes(orange_edge, min_area=10)

        labels_orange, total_orange = ndi.label(orange_edge)
        orange_keep = np.zeros_like(cleaned)
        for label_idx in range(1, total_orange + 1):
            component = labels_orange == label_idx
            if int(component.sum()) < 10:
                continue
            ys, xs = np.where(component)
            comp_h = int(ys.max() - ys.min() + 1)
            comp_w = int(xs.max() - xs.min() + 1)
            median_depth = float(np.median(depth[component]))
            median_y = float(np.median(y[component]))
            if (
                (comp_h >= 18 or comp_w <= 28 or median_depth <= 0.13)
                and median_y >= quantile_clip(y, carcaca, 0.10)
            ):
                orange_keep |= component
        if orange_keep.any():
            cleaned |= orange_keep

    return cleaned & carcaca


def safe_stats_runtime(arr: np.ndarray, mask: np.ndarray, prefix: str) -> dict[str, float]:
    values = arr[mask]
    if values.size == 0:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_q25": 0.0,
            f"{prefix}_q50": 0.0,
            f"{prefix}_q75": 0.0,
        }
    return {
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_std": float(values.std()),
        f"{prefix}_q25": float(np.quantile(values, 0.25)),
        f"{prefix}_q50": float(np.quantile(values, 0.50)),
        f"{prefix}_q75": float(np.quantile(values, 0.75)),
    }


def longest_true_run_runtime(values: np.ndarray) -> int:
    best = 0
    current = 0
    for value in values:
        if value:
            current += 1
            if current > best:
                best = current
        else:
            current = 0
    return best


def component_stats_runtime(mask: np.ndarray) -> tuple[int, float]:
    labels, count = ndi.label(mask)
    if count == 0:
        return 0, 0.0
    areas = np.bincount(labels.ravel())[1:]
    total = max(int(mask.sum()), 1)
    return int(count), float(areas.max() / total)


def row_profile_stats_runtime(carcaca: np.ndarray, gordura: np.ndarray) -> dict[str, float]:
    valid_rows = carcaca.any(axis=1)
    if not valid_rows.any():
        return {
            "occupied_rows_share": 0.0,
            "longest_run_rows_share": 0.0,
            "mean_width_share": 0.0,
            "max_width_share": 0.0,
            "mean_fill_share": 0.0,
            "edge_touch_rows_share": 0.0,
            "left_touch_rows_share": 0.0,
            "right_touch_rows_share": 0.0,
        }

    occupied_rows: list[float] = []
    width_shares: list[float] = []
    fill_shares: list[float] = []
    edge_touch: list[float] = []
    left_touch: list[float] = []
    right_touch: list[float] = []
    fat_rows_binary: list[bool] = []

    for row_idx in np.where(valid_rows)[0]:
        carc_row = carcaca[row_idx]
        fat_row = gordura[row_idx] & carc_row
        carc_x = np.flatnonzero(carc_row)
        if carc_x.size == 0:
            continue
        width = int(carc_x[-1] - carc_x[0] + 1)
        fat_x = np.flatnonzero(fat_row)
        if fat_x.size == 0:
            occupied_rows.append(0.0)
            width_shares.append(0.0)
            fill_shares.append(0.0)
            edge_touch.append(0.0)
            left_touch.append(0.0)
            right_touch.append(0.0)
            fat_rows_binary.append(False)
            continue
        fat_width = int(fat_x[-1] - fat_x[0] + 1)
        occupied_rows.append(1.0)
        fat_rows_binary.append(True)
        width_shares.append(fat_width / max(width, 1))
        fill_shares.append(float(fat_row.sum() / max(int(carc_row.sum()), 1)))
        left_hit = abs(int(fat_x[0]) - int(carc_x[0])) <= 1
        right_hit = abs(int(fat_x[-1]) - int(carc_x[-1])) <= 1
        left_touch.append(1.0 if left_hit else 0.0)
        right_touch.append(1.0 if right_hit else 0.0)
        edge_touch.append(1.0 if (left_hit or right_hit) else 0.0)

    fat_rows_binary_np = np.asarray(fat_rows_binary, dtype=bool)
    return {
        "occupied_rows_share": float(np.mean(occupied_rows)) if occupied_rows else 0.0,
        "longest_run_rows_share": float(longest_true_run_runtime(fat_rows_binary_np) / max(int(valid_rows.sum()), 1)),
        "mean_width_share": float(np.mean(width_shares)) if width_shares else 0.0,
        "max_width_share": float(np.max(width_shares)) if width_shares else 0.0,
        "mean_fill_share": float(np.mean(fill_shares)) if fill_shares else 0.0,
        "edge_touch_rows_share": float(np.mean(edge_touch)) if edge_touch else 0.0,
        "left_touch_rows_share": float(np.mean(left_touch)) if left_touch else 0.0,
        "right_touch_rows_share": float(np.mean(right_touch)) if right_touch else 0.0,
    }


def global_fat_position_stats_runtime(carcaca: np.ndarray, gordura: np.ndarray) -> dict[str, float]:
    ys_c, xs_c = np.where(carcaca)
    ys_f, xs_f = np.where(gordura)
    if ys_c.size == 0:
        return {
            "fat_centroid_y_norm": 0.5,
            "fat_centroid_x_norm": 0.5,
            "fat_y_q25_norm": 0.5,
            "fat_y_q50_norm": 0.5,
            "fat_y_q75_norm": 0.5,
            "fat_top_half_share": 0.0,
            "fat_bottom_half_share": 0.0,
        }
    y0 = int(ys_c.min())
    y1 = int(ys_c.max())
    x0 = int(xs_c.min())
    x1 = int(xs_c.max())
    h = max(1, y1 - y0 + 1)
    w = max(1, x1 - x0 + 1)
    if ys_f.size == 0:
        return {
            "fat_centroid_y_norm": 0.5,
            "fat_centroid_x_norm": 0.5,
            "fat_y_q25_norm": 0.5,
            "fat_y_q50_norm": 0.5,
            "fat_y_q75_norm": 0.5,
            "fat_top_half_share": 0.0,
            "fat_bottom_half_share": 0.0,
        }
    ys_norm = (ys_f - y0) / h
    xs_norm = (xs_f - x0) / w
    return {
        "fat_centroid_y_norm": float(ys_norm.mean()),
        "fat_centroid_x_norm": float(xs_norm.mean()),
        "fat_y_q25_norm": float(np.quantile(ys_norm, 0.25)),
        "fat_y_q50_norm": float(np.quantile(ys_norm, 0.50)),
        "fat_y_q75_norm": float(np.quantile(ys_norm, 0.75)),
        "fat_top_half_share": float(np.mean(ys_norm < 0.5)),
        "fat_bottom_half_share": float(np.mean(ys_norm >= 0.5)),
    }


def build_extra_features_runtime(
    carcaca: np.ndarray,
    gordura: np.ndarray,
    carcaca_esq: np.ndarray,
    carcaca_dir: np.ndarray,
    gordura_esq: np.ndarray,
    gordura_dir: np.ndarray,
    classificacao: ResultadoClassificacao,
) -> dict[str, float]:
    roi_sum = max(
        float(classificacao.roi_1_norm + classificacao.roi_2_norm + classificacao.roi_3_norm + classificacao.roi_4_norm),
        1e-6,
    )
    extra: dict[str, float] = {
        "roi_1_share": float(classificacao.roi_1_norm / roi_sum),
        "roi_2_share": float(classificacao.roi_2_norm / roi_sum),
        "roi_3_share": float(classificacao.roi_3_norm / roi_sum),
        "roi_4_share": float(classificacao.roi_4_norm / roi_sum),
        "roi_12_share": float((classificacao.roi_1_norm + classificacao.roi_2_norm) / roi_sum),
        "roi_34_share": float((classificacao.roi_3_norm + classificacao.roi_4_norm) / roi_sum),
        "roi_34_minus_12": float(
            ((classificacao.roi_3_norm + classificacao.roi_4_norm) - (classificacao.roi_1_norm + classificacao.roi_2_norm))
            / roi_sum
        ),
        "roi_3_minus_1": float((classificacao.roi_3_norm - classificacao.roi_1_norm) / roi_sum),
        "roi_4_minus_2": float((classificacao.roi_4_norm - classificacao.roi_2_norm) / roi_sum),
    }

    comp_count, largest_share = component_stats_runtime(gordura)
    extra["fat_component_count"] = float(comp_count)
    extra["fat_largest_component_share"] = largest_share
    extra.update(global_fat_position_stats_runtime(carcaca, gordura))

    total_profile = row_profile_stats_runtime(carcaca, gordura)
    extra["fat_occupied_rows_share"] = total_profile["occupied_rows_share"]
    extra["fat_longest_run_rows_share"] = total_profile["longest_run_rows_share"]
    extra["fat_mean_width_share"] = total_profile["mean_width_share"]
    extra["fat_max_width_share"] = total_profile["max_width_share"]
    extra["fat_mean_fill_share"] = total_profile["mean_fill_share"]
    extra["fat_edge_touch_rows_share"] = total_profile["edge_touch_rows_share"]
    extra["fat_left_touch_rows_share"] = total_profile["left_touch_rows_share"]
    extra["fat_right_touch_rows_share"] = total_profile["right_touch_rows_share"]

    gordura_total = max(int(gordura.sum()), 1)
    extra["fat_left_share_total"] = float(gordura_esq.sum() / gordura_total)
    extra["fat_right_share_total"] = float(gordura_dir.sum() / gordura_total)
    extra["side_balance_share"] = float(abs(extra["fat_left_share_total"] - extra["fat_right_share_total"]))

    h, _ = carcaca.shape
    for idx, roi in enumerate(ROI_BANDS, start=1):
        top = int(round(h * roi["top_frac"]))
        bottom = int(round(h * roi["bottom_frac"]))
        carcaca_roi = carcaca[top:bottom, :]
        gordura_roi = gordura[top:bottom, :]
        roi_comp_count, roi_largest_share = component_stats_runtime(gordura_roi)
        roi_profile = row_profile_stats_runtime(carcaca_roi, gordura_roi)
        extra[f"roi_{idx}_component_count"] = float(roi_comp_count)
        extra[f"roi_{idx}_largest_component_share"] = roi_largest_share
        extra[f"roi_{idx}_occupied_rows_share"] = roi_profile["occupied_rows_share"]
        extra[f"roi_{idx}_longest_run_rows_share"] = roi_profile["longest_run_rows_share"]
        extra[f"roi_{idx}_mean_width_share"] = roi_profile["mean_width_share"]
        extra[f"roi_{idx}_mean_fill_share"] = roi_profile["mean_fill_share"]
    return extra


def build_raw_features_runtime(rgb_uint8: np.ndarray, carcaca: np.ndarray, gordura: np.ndarray) -> dict[str, float]:
    ycbcr = np.asarray(Image.fromarray(rgb_uint8, mode="RGB").convert("YCbCr"), dtype=np.float32)
    y = ycbcr[..., 0]
    cb = ycbcr[..., 1]
    cr = ycbcr[..., 2]
    lab_l, lab_b = rgb_to_lab_l_b(rgb_uint8.astype(np.float32))
    rgb_f = rgb_uint8.astype(np.float32)
    red_ratio = rgb_f[..., 0] / np.maximum(rgb_f.sum(axis=2), 1.0)
    lean = carcaca & (~gordura)

    feat: dict[str, float] = {}
    for base_name, arr in [
        ("y", y),
        ("cb", cb),
        ("cr", cr),
        ("lab_l", lab_l),
        ("lab_b", lab_b),
        ("red_ratio", red_ratio),
    ]:
        feat.update(safe_stats_runtime(arr, carcaca, f"carc_{base_name}"))
        feat.update(safe_stats_runtime(arr, gordura, f"fat_{base_name}"))
        feat.update(safe_stats_runtime(arr, lean, f"lean_{base_name}"))
        feat[f"delta_fat_lean_{base_name}_mean"] = feat[f"fat_{base_name}_mean"] - feat[f"lean_{base_name}_mean"]
        feat[f"delta_fat_lean_{base_name}_q50"] = feat[f"fat_{base_name}_q50"] - feat[f"lean_{base_name}_q50"]

    h, _ = carcaca.shape
    for idx, roi in enumerate(ROI_BANDS, start=1):
        top = int(round(h * roi["top_frac"]))
        bottom = int(round(h * roi["bottom_frac"]))
        carc_roi = carcaca[top:bottom, :]
        fat_roi = gordura[top:bottom, :]
        lean_roi = carc_roi & (~fat_roi)
        for base_name, arr in [
            ("y", y[top:bottom, :]),
            ("cb", cb[top:bottom, :]),
            ("cr", cr[top:bottom, :]),
            ("lab_l", lab_l[top:bottom, :]),
            ("lab_b", lab_b[top:bottom, :]),
        ]:
            fat_stats = safe_stats_runtime(arr, fat_roi, f"roi_{idx}_fat_{base_name}")
            lean_stats = safe_stats_runtime(arr, lean_roi, f"roi_{idx}_lean_{base_name}")
            feat.update(fat_stats)
            feat.update(lean_stats)
            feat[f"roi_{idx}_delta_{base_name}_mean"] = (
                fat_stats[f"roi_{idx}_fat_{base_name}_mean"] - lean_stats[f"roi_{idx}_lean_{base_name}_mean"]
            )
            feat[f"roi_{idx}_delta_{base_name}_q50"] = (
                fat_stats[f"roi_{idx}_fat_{base_name}_q50"] - lean_stats[f"roi_{idx}_lean_{base_name}_q50"]
            )
    return feat


def build_classifier_feature_payload(
    rgb_uint8: np.ndarray,
    carcaca: np.ndarray,
    gordura: np.ndarray,
    carcaca_esq: np.ndarray,
    carcaca_dir: np.ndarray,
    gordura_esq: np.ndarray,
    gordura_dir: np.ndarray,
    roi_resultados: list[ResultadoROI],
    classificacao_regra: ResultadoClassificacao,
    gordura_total_int: int,
    esquerda_int: int,
    direita_int: int,
) -> dict[str, float]:
    gordura_pct = (float(gordura.sum()) / float(max(int(carcaca.sum()), 1))) * 100.0
    base_feat = {
        "gordura_total_int": float(gordura_total_int),
        "gordura_esquerda_int": float(esquerda_int),
        "gordura_direita_int": float(direita_int),
        "roi_1_int": float(roi_resultados[0].gordura_int),
        "roi_2_int": float(roi_resultados[1].gordura_int),
        "roi_3_int": float(roi_resultados[2].gordura_int),
        "roi_4_int": float(roi_resultados[3].gordura_int),
        "roi_1_esquerda_int": float(roi_resultados[0].gordura_esquerda_int),
        "roi_2_esquerda_int": float(roi_resultados[1].gordura_esquerda_int),
        "roi_3_esquerda_int": float(roi_resultados[2].gordura_esquerda_int),
        "roi_4_esquerda_int": float(roi_resultados[3].gordura_esquerda_int),
        "roi_1_direita_int": float(roi_resultados[0].gordura_direita_int),
        "roi_2_direita_int": float(roi_resultados[1].gordura_direita_int),
        "roi_3_direita_int": float(roi_resultados[2].gordura_direita_int),
        "roi_4_direita_int": float(roi_resultados[3].gordura_direita_int),
        "roi_1_norm": float(classificacao_regra.roi_1_norm),
        "roi_2_norm": float(classificacao_regra.roi_2_norm),
        "roi_3_norm": float(classificacao_regra.roi_3_norm),
        "roi_4_norm": float(classificacao_regra.roi_4_norm),
        "score_gordura": float(classificacao_regra.score_gordura),
        "desvio_roi": float(classificacao_regra.desvio_roi),
        "assimetria_lateral": float(classificacao_regra.assimetria_lateral),
        "score_final": float(classificacao_regra.score_final),
        "gordura_pct": float(gordura_pct),
        "carcaca_px_k": float(int(carcaca.sum()) / 1000.0),
    }
    extra_feat = build_extra_features_runtime(
        carcaca,
        gordura,
        carcaca_esq,
        carcaca_dir,
        gordura_esq,
        gordura_dir,
        classificacao_regra,
    )
    raw_feat = build_raw_features_runtime(rgb_uint8, carcaca, gordura)
    payload: dict[str, float] = {}
    payload.update(base_feat)
    payload.update(extra_feat)
    payload.update(raw_feat)
    return payload


def classificar_por_modelos_runtime(
    feature_payload: dict[str, float],
    classificacao_regra: ResultadoClassificacao,
) -> tuple[int, dict[str, float] | None]:
    base_bundle = load_classifier_base_svc_model()
    ordinal_bundle = load_classifier_ordinal_model()
    specialist_bundle = load_classifier_specialist_45_model()
    specialist_234_bundle = load_classifier_specialist_234_model()
    if base_bundle is None or ordinal_bundle is None or specialist_bundle is None:
        return int(classificacao_regra.classe_num), None

    base_vector = np.asarray([float(feature_payload.get(name, 0.0)) for name in base_bundle["feature_names"]], dtype=np.float32)
    ordinal_vector = np.asarray([float(feature_payload.get(name, 0.0)) for name in ordinal_bundle["feature_names"]], dtype=np.float32)
    specialist_vector = np.asarray([float(feature_payload.get(name, 0.0)) for name in specialist_bundle["feature_names"]], dtype=np.float32)

    classe_base, base_probs = predict_classifier_base_svc(base_bundle, base_vector)
    classe_ordinal, ordinal_probs = predict_classifier_ordinal(ordinal_bundle, ordinal_vector)
    p5_specialist = predict_classifier_specialist_45(specialist_bundle, specialist_vector)
    top1_base, top2_base, base_margin = top2_classes_from_probs(base_probs, base_bundle["classes"])

    classe_final = int(classe_base)
    used_specialist_234 = 0.0
    classe_234 = -1.0
    p234_max = 0.0
    if specialist_234_bundle is not None and {top1_base, top2_base}.issubset({2, 3, 4}) and base_margin <= SPECIALIST_234_MARGIN_MAX:
        specialist_234_vector = np.asarray([float(feature_payload.get(name, 0.0)) for name in specialist_234_bundle["feature_names"]], dtype=np.float32)
        classe_234_pred, probs_234 = predict_classifier_base_svc(specialist_234_bundle, specialist_234_vector)
        p234_max = float(np.max(probs_234))
        classe_234 = float(classe_234_pred)
        if p234_max >= float(specialist_234_bundle["threshold"]):
            classe_final = int(classe_234_pred)
            used_specialist_234 = 1.0
    if classe_base in (4, 5) and classe_ordinal in (4, 5) and p5_specialist >= float(specialist_bundle["threshold"]):
        classe_final = 5
    if (
        classe_ordinal == 5
        and float(feature_payload.get("roi_1_norm", 0.0)) >= RULE6_MIN_ROI1_NORM
        and float(feature_payload.get("roi_4_norm", 0.0)) >= RULE6_MIN_ROI4_NORM
        and float(feature_payload.get("roi_4_norm", 0.0)) <= RULE6_MAX_ROI4_NORM
    ):
        classe_final = 6

    debug = {
        "classe_base": float(classe_base),
        "classe_ordinal": float(classe_ordinal),
        "classe_234": float(classe_234),
        "p5_specialist": float(p5_specialist),
        "p234_specialist_max": float(p234_max),
        "used_specialist_234": float(used_specialist_234),
        "base_prob_max": float(np.max(base_probs)),
        "base_margin": float(base_margin),
        "ordinal_prob_max": float(np.max(ordinal_probs)),
    }
    return classe_final, debug


def mask_to_image(mask: np.ndarray) -> Image.Image:
    return Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), mode="L")


def pil_rgb_to_bgr_array(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return rgb[..., ::-1].copy()


def rotacionar_frame_input(frame_bgr: np.ndarray) -> np.ndarray:
    return cv.rotate(frame_bgr, INPUT_FRAME_ROTATION)


def ler_modo_stream() -> int:
    valor = to_int(VarHandler.get(STREAM_IMAGE_SELECT_VAR), STREAM_IMAGE_SELECT_INPUT)
    if valor in (STREAM_IMAGE_SELECT_INPUT, STREAM_IMAGE_SELECT_PROCESSED):
        return valor
    return STREAM_IMAGE_SELECT_INPUT


def selecionar_frame_stream(img_original: np.ndarray, resultado: dict | None):
    modo_stream = ler_modo_stream()
    if modo_stream == STREAM_IMAGE_SELECT_PROCESSED and resultado and resultado.get("frame_stream") is not None:
        return resultado["frame_stream"]
    return img_original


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
            if valid_rows[y_idx]:
                pts.append((int(round(center_x[y_idx])), y_idx))
        if len(pts) >= 2:
            draw.line(pts, fill=CENTERLINE_COLOR, width=CENTERLINE_WIDTH)
        elif len(pts) == 1:
            x_val, y_val = pts[0]
            draw.ellipse([(x_val - CENTERLINE_WIDTH, y_val - CENTERLINE_WIDTH), (x_val + CENTERLINE_WIDTH, y_val + CENTERLINE_WIDTH)], fill=CENTERLINE_COLOR)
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
        panel_cx = width + (SIDE_PANEL_WIDTH / 2.0)
        image_x0 = 0
        image_x1 = width - 1
        separator_x = width
    else:
        canvas.paste(out, (SIDE_PANEL_WIDTH, 0))
        panel_cx = SIDE_PANEL_WIDTH / 2.0
        image_x0 = SIDE_PANEL_WIDTH
        image_x1 = SIDE_PANEL_WIDTH + width - 1
        separator_x = SIDE_PANEL_WIDTH
    draw.line([(separator_x, 0), (separator_x, height - 1)], fill=(42, 42, 42), width=2)
    topo_box_fill = escurecer_cor(CENTERLINE_COLOR, 0.18)
    if not hide_percentuais:
        desenhar_texto_com_box(draw, (panel_cx - 48, 24), f"{total_esquerda_int}%", 24, CENTERLINE_COLOR, topo_box_fill, CENTERLINE_COLOR)
        desenhar_texto_com_box(draw, (panel_cx + 48, 24), f"{total_direita_int}%", 24, CENTERLINE_COLOR, topo_box_fill, CENTERLINE_COLOR)
    anatomico = any(hasattr(roi, "side") for roi in rois)
    if anatomico:
        titulo_y = 74
        desenhar_texto_com_box(
            draw,
            (panel_cx, titulo_y),
            "ZONAS",
            18,
            (235, 235, 235),
            (32, 32, 32),
            CENTERLINE_COLOR,
            padding=(10, 5),
            radius=7,
            shadow_offset=(2, 2),
        )
        list_y = titulo_y + 44
        for zona in rois:
            color = zona.color
            box_fill = escurecer_cor(color, 0.18)
            z_code = str(getattr(zona, "output_name", zona.label)).upper()
            nome_zona = zona.label.replace(z_code, "", 1).strip()
            desenhar_texto_com_box(
                draw,
                (panel_cx - 84, list_y),
                z_code,
                16,
                color,
                box_fill,
                color,
                padding=(6, 4),
                radius=5,
                shadow_offset=(2, 2),
            )
            try:
                draw.text((panel_cx - 54, list_y), nome_zona, fill=(230, 230, 230), anchor="lm", font_size=17)
            except TypeError:
                draw.text((panel_cx - 54, list_y), nome_zona, fill=(230, 230, 230), anchor="lm")
            if not hide_percentuais:
                try:
                    draw.text((panel_cx + 112, list_y), f"{zona.gordura_int}%", fill=color, anchor="rm", font_size=17)
                except TypeError:
                    draw.text((panel_cx + 112, list_y), f"{zona.gordura_int}%", fill=color, anchor="rm")
            list_y += 40
    for roi in rois:
        y0 = roi.top
        y1 = max(roi.bottom - 1, roi.top)
        color = roi.color
        draw.rectangle([(image_x0 + 1, y0), (image_x1 - 1, y1)], outline=color, width=3)
        center_y = int(round(min(max(roi.centroid_y, y0 + 30.0), y1 - 30.0)))
        step_y = min(36, max(26, (y1 - y0) // 5))
        box_fill = escurecer_cor(color, 0.18)
        if anatomico:
            label_x = image_x0 + float(roi.centroid_x)
            label_y = float(center_y)
            label_text = roi.label
            output_name = str(getattr(roi, "output_name", "")).lower()
            if output_name == "z7":
                label_y = max(float(y0 + 18), label_y - 18.0)
            elif output_name == "z4":
                label_y = min(float(y1 - 18), label_y + 18.0)
            half_w_est = max(46, int(round(len(label_text) * 18 * 0.42)))
            label_x = min(max(label_x, image_x0 + half_w_est + 4), image_x1 - half_w_est - 4)
            desenhar_texto_com_box(draw, (label_x, label_y), label_text, 18, color, box_fill, color, padding=(7, 5), radius=6, shadow_offset=(2, 2))
        else:
            desenhar_texto_com_box(draw, (panel_cx, center_y - step_y), roi.label, 28, color, box_fill, color, padding=(8, 5))
            if not hide_percentuais:
                desenhar_texto_com_box(draw, (panel_cx, center_y), f"{roi.gordura_int}%", 20, color, box_fill, color)
                desenhar_texto_com_box(draw, (panel_cx, center_y + step_y), f"E{roi.gordura_esquerda_int}% D{roi.gordura_direita_int}%", 14, color, box_fill, color, padding=(10, 5))
    if SHOW_ORIENTACAO_NO_PAINEL:
        if classificacao and classificacao.classe_texto:
            desenhar_texto_com_box(draw, (panel_cx, height - 84), classificacao.classe_texto, 18, (245, 245, 245), (36, 36, 36), CENTERLINE_COLOR, padding=(12, 6), radius=12)
            desenhar_texto_com_box(draw, (panel_cx, height - 56), f"score {classificacao.score_gordura:.1f}", 14, CENTERLINE_COLOR, (32, 32, 32), CENTERLINE_COLOR, padding=(10, 5), radius=10)
        desenhar_texto_com_box(draw, (panel_cx, height - 28), orientacao.orientacao, 20, (245, 245, 245), (36, 36, 36), CENTERLINE_COLOR, padding=(12, 6), radius=12)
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
    zonas: list[ResultadoZonaAnatomica] | None = None,
) -> Image.Image:
    base = Image.fromarray(rgb.astype(np.uint8), mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    carcaca_borda = ndi.binary_dilation(carcaca, iterations=3) ^ carcaca
    arr = np.array(overlay, copy=True)
    arr[gordura] = np.array([0, 210, 255, 72], dtype=np.uint8)
    arr[carcaca_borda] = np.array([50, 220, 90, 255], dtype=np.uint8)
    overlay = Image.fromarray(arr, mode="RGBA")
    composed = Image.alpha_composite(base, overlay).convert("RGB")
    composed = desenhar_linha_central(composed, center_x, valid_rows)
    regioes = zonas if zonas else rois
    return desenhar_rois(composed, regioes, total_esquerda_int, total_direita_int, orientacao, classificacao)


def montar_painel(
    original: np.ndarray,
    carcaca: np.ndarray,
    gordura: np.ndarray,
    overlay: Image.Image,
) -> Image.Image:
    mask_carcaca = mask_to_image(carcaca).convert("RGB")
    mask_gordura = mask_to_image(gordura).convert("RGB")
    quadros = [
        add_label(Image.fromarray(original.astype(np.uint8), mode="RGB"), "Original"),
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


def montar_audit_simples(
    rgb: np.ndarray,
    triagem_sigla: str,
    classe_texto: str,
) -> Image.Image:
    base = Image.fromarray(rgb.astype(np.uint8), mode="RGB").convert("RGB")
    canvas = Image.new("RGB", (base.width, base.height + 92), (24, 24, 24))
    canvas.paste(base, (0, 0))
    draw = ImageDraw.Draw(canvas)
    titulo = sigla_para_label(triagem_sigla)
    desenhar_texto_com_box(draw, (base.width / 2.0, base.height + 28), titulo, 22, (245, 245, 245), (36, 36, 36), CENTERLINE_COLOR, padding=(14, 8), radius=12)
    desenhar_texto_com_box(draw, (base.width / 2.0, base.height + 64), classe_texto, 18, CENTERLINE_COLOR, (32, 32, 32), CENTERLINE_COLOR, padding=(12, 6), radius=10)
    return canvas


def montar_resultado_precoce(
    nome: str,
    frame_bgr: np.ndarray,
    rgb: np.ndarray,
    triagem_sigla: str,
    classe_num: int,
    motivo_fluxo: str,
    tempo_triagem_ms: int,
) -> dict:
    orientacao_int = next((codigo for codigo, dados in ORIENTACOES.items() if dados["sigla"] == triagem_sigla), 0)
    classe_texto = classe_texto_por_numero(classe_num)
    audit = montar_audit_simples(rgb, triagem_sigla, classe_texto)
    resultado = {
        "nome": nome,
        "triagem_int": orientacao_int,
        "triagem_sigla": triagem_sigla,
        "orientacao_sigla": triagem_sigla,
        "orientacao_int": orientacao_int,
        "classe_num": classe_num,
        "classe_texto": classe_texto,
        "score_gordura": 0.0,
        "motivo_fluxo": motivo_fluxo,
        "gordura_total_int": 0,
        "gordura_esquerda_int": 0,
        "gordura_direita_int": 0,
        "frame_stream": pil_rgb_to_bgr_array(audit),
        "frame_original": frame_bgr.copy(),
        "frame_audit": pil_rgb_to_bgr_array(audit),
        "tempo_triagem_ms": tempo_triagem_ms,
        "tempo_segmentar_carcaca_ms": 0,
        "tempo_segmentar_gordura_ms": 0,
        "tempo_metricas_ms": 0,
        "tempo_painel_ms": 0,
    }
    for roi_name in ROI_NAMES:
        resultado[f"{roi_name}_int"] = 0
        for side_name in SIDE_NAMES:
            resultado[f"{roi_name}_{side_name}_int"] = 0
    for zona_idx in range(1, 8):
        resultado[f"z{zona_idx}_int"] = 0
    return resultado


def analisar_bgr_frame(nome: str, frame_bgr: np.ndarray) -> dict:
    t0_total = time.perf_counter()
    rgb_uint8 = frame_bgr[..., ::-1].copy()
    rgb = rgb_uint8.astype(np.float32)
    t0_ycbcr = time.perf_counter()
    ycbcr = np.asarray(Image.fromarray(rgb_uint8, mode="RGB").convert("YCbCr"), dtype=np.float32)
    y, cb, cr = [ycbcr[..., idx] for idx in range(3)]
    logging.info("[PERF] etapa=analisar_bgr_frame_ycbcr ms=%.2f", elapsed_ms(t0_ycbcr))
    t0_triagem = time.perf_counter()
    triagem_sigla = "CV"
    triagem_sigla_raw = "CV"
    triagem_scores = None
    triagem_guard_debug = {"enabled": False, "changed": False, "raw": triagem_sigla, "final": triagem_sigla}
    triagem_model = load_triagem_model()
    if triagem_model:
        try:
            triagem_sigla_raw, triagem_scores = predict_triagem_model(triagem_model, rgb_uint8)
            triagem_sigla, triagem_guard_debug = aplicar_guardas_triagem(triagem_sigla_raw, triagem_scores, triagem_model, rgb_uint8)
        except Exception as exc:
            logging.exception("[TRIAGEM] Falha na inferencia do modelo: %s", exc)
            triagem_sigla = "CV"
            triagem_sigla_raw = "CV"
    else:
        logging.warning("[TRIAGEM] Modelo indisponivel; assumindo CV")
    if triagem_guard_debug.get("changed"):
        logging.info("[TRIAGEM_GUARD] raw=%s final=%s debug=%s", triagem_sigla_raw, triagem_sigla, triagem_guard_debug)
    logging.info(
        "[TRIAGEM] sigla=%s raw=%s scores=%s guard=%s",
        triagem_sigla,
        triagem_sigla_raw,
        None if triagem_scores is None else np.array2string(triagem_scores, precision=3),
        triagem_guard_debug,
    )
    tempo_triagem_ms = int(round(elapsed_ms(t0_triagem)))
    logging.info("[PERF] etapa=analisar_bgr_frame_triagem ms=%.2f", float(tempo_triagem_ms))
    if triagem_sigla == "SC":
        resultado = montar_resultado_precoce(nome, frame_bgr, rgb_uint8, "SC", 8, "sem_carcaca", tempo_triagem_ms)
        logging.info("[PERF] etapa=analisar_bgr_frame_total ms=%.2f", elapsed_ms(t0_total))
        return resultado
    if triagem_sigla == "CV":
        resultado = montar_resultado_precoce(nome, frame_bgr, rgb_uint8, "CV", 7, "carcaca_virada", tempo_triagem_ms)
        logging.info("[PERF] etapa=analisar_bgr_frame_total ms=%.2f", elapsed_ms(t0_total))
        return resultado
    t0_carcaca = time.perf_counter()
    carcaca = segmentar_carcaca(rgb, y, cb, cr)
    tempo_segmentar_carcaca_ms = int(round(elapsed_ms(t0_carcaca)))
    logging.info("[PERF] etapa=analisar_bgr_frame_segmentar_carcaca ms=%.2f", float(tempo_segmentar_carcaca_ms))
    t0_gordura = time.perf_counter()
    gordura = segmentar_gordura(rgb, y, cb, cr, carcaca)
    tempo_segmentar_gordura_ms = int(round(elapsed_ms(t0_gordura)))
    logging.info("[PERF] etapa=analisar_bgr_frame_segmentar_gordura ms=%.2f", float(tempo_segmentar_gordura_ms))
    t0_geometria = time.perf_counter()
    center_x, valid_rows = calcular_linha_central(carcaca)
    carcaca_esquerda, carcaca_direita = dividir_lados(carcaca, center_x)
    logging.info("[PERF] etapa=analisar_bgr_frame_geometria ms=%.2f", elapsed_ms(t0_geometria))
    t0_orientacao = time.perf_counter()
    orientacao_int = next((codigo for codigo, dados in ORIENTACOES.items() if dados["sigla"] == triagem_sigla), 3)
    orientacao = ResultadoOrientacao(
        orientacao=sigla_para_label(triagem_sigla),
        score=0.0,
        esquerda_ref_px=0.0,
        direita_ref_px=0.0,
        esquerda_inf_px=0.0,
        direita_inf_px=0.0,
    )
    logging.info("[PERF] etapa=analisar_bgr_frame_orientacao ms=%.2f", elapsed_ms(t0_orientacao))
    t0_metricas = time.perf_counter()
    gordura_esquerda = gordura & carcaca_esquerda
    gordura_direita = gordura & carcaca_direita
    _, _, _, esquerda_int = calcular_percentual_regiao(carcaca_esquerda, gordura_esquerda)
    _, _, _, direita_int = calcular_percentual_regiao(carcaca_direita, gordura_direita)
    roi_resultados = calcular_resultados_rois(carcaca, gordura, carcaca_esquerda, carcaca_direita, gordura_esquerda, gordura_direita)
    zona_resultados = calcular_resultados_zonas_anatomicas(
        carcaca,
        gordura,
        carcaca_esquerda,
        carcaca_direita,
        gordura_esquerda,
        gordura_direita,
        triagem_sigla,
    )
    gordura_total_int = clamp_modbus_int((float(gordura.sum()) / float(max(int(carcaca.sum()), 1))) * 100.0)
    classificacao_regra = classificar_carcaca_por_percentuais(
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
    classe_num_regra = int(classificacao_regra.classe_num)
    feature_payload = build_classifier_feature_payload(
        rgb_uint8=rgb_uint8,
        carcaca=carcaca,
        gordura=gordura,
        carcaca_esq=carcaca_esquerda,
        carcaca_dir=carcaca_direita,
        gordura_esq=gordura_esquerda,
        gordura_dir=gordura_direita,
        roi_resultados=roi_resultados,
        classificacao_regra=classificacao_regra,
        gordura_total_int=gordura_total_int,
        esquerda_int=esquerda_int,
        direita_int=direita_int,
    )
    classe_num_final, classif_debug = classificar_por_modelos_runtime(feature_payload, classificacao_regra)
    classificacao = classificacao_regra
    classificacao.classe_num = int(classe_num_final)
    classificacao.classe_texto = classe_texto_por_numero(classificacao.classe_num)
    tempo_metricas_ms = int(round(elapsed_ms(t0_metricas)))
    logging.info("[PERF] etapa=analisar_bgr_frame_metricas ms=%.2f", float(tempo_metricas_ms))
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
        zona_resultados,
    )
    tempo_painel_ms = 0
    logging.info("[PERF] etapa=analisar_bgr_frame_painel ms=%.2f", float(tempo_painel_ms))
    carcaca_px = int(carcaca.sum())
    gordura_px = int(gordura.sum())
    resultado = {
        "nome": nome,
        "triagem_int": orientacao_int,
        "triagem_sigla": triagem_sigla,
        "orientacao": orientacao,
        "orientacao_sigla": triagem_sigla,
        "orientacao_int": orientacao_int,
        "classe_num": classificacao.classe_num,
        "classe_texto": classificacao.classe_texto,
        "score_gordura": classificacao.score_gordura,
        "motivo_fluxo": "classificacao_normal",
        "gordura_total_int": gordura_total_int,
        "gordura_esquerda_int": esquerda_int,
        "gordura_direita_int": direita_int,
        "frame_stream": pil_rgb_to_bgr_array(overlay),
        "frame_original": frame_bgr.copy(),
        "frame_audit": pil_rgb_to_bgr_array(overlay),
        "tempo_triagem_ms": tempo_triagem_ms,
        "tempo_segmentar_carcaca_ms": tempo_segmentar_carcaca_ms,
        "tempo_segmentar_gordura_ms": tempo_segmentar_gordura_ms,
        "tempo_metricas_ms": tempo_metricas_ms,
        "tempo_painel_ms": tempo_painel_ms,
    }
    if classif_debug is not None:
        logging.info(
            "[CLASSIF] base=%s ord=%s p5=%.4f final=%s regra=%s",
            int(round(classif_debug["classe_base"])),
            int(round(classif_debug["classe_ordinal"])),
            float(classif_debug["p5_specialist"]),
            int(classificacao.classe_num),
            classe_num_regra,
        )
    for roi in roi_resultados:
        resultado[f"{roi.name}_int"] = roi.gordura_int
        resultado[f"{roi.name}_esquerda_int"] = roi.gordura_esquerda_int
        resultado[f"{roi.name}_direita_int"] = roi.gordura_direita_int
    for zona in zona_resultados:
        resultado[f"{zona.output_name}_int"] = zona.gordura_int
    logging.info("[PERF] etapa=analisar_bgr_frame_total ms=%.2f", elapsed_ms(t0_total))
    return resultado


def analisar_frame(img, frameid, timestamp):
    """
    Processa o frame atual e devolve os campos operacionais da CVU300.

    No runtime atual, cada frame/trigger gera uma saida final independente.
    """
    t0 = time.perf_counter()
    resultado = analisar_bgr_frame(f"frame_{frameid}", img)
    resultado["tempo_analise_ms"] = int(round((time.perf_counter() - t0) * 1000.0))
    resultado["salvar_saida"] = True
    resultado["timestamp_nome"] = timestamp_nome_padrao()
    resultado["timestamp_csv"] = timestamp_csv_padrao()
    logging.info("[PERF] etapa=analisar_frame frameid=%s ms=%s", frameid, resultado["tempo_analise_ms"])
    return resultado


garantir_variaveis_base()
pasta_imagens, pasta_csv = garantir_pastas_saida()

input_stream = ImageInputStream()  # camera object used to capture images
output_stream = ImageOutputStream()  # stream object that allows writing to the stream

img, frameid, timestamp = input_stream()
img = rotacionar_frame_input(img)
last_timestamp = timestamp
read_automation = SysHandler.get("_ta_read_update")

while True:
    img, frameid, timestamp = input_stream()
    img = rotacionar_frame_input(img)
    loop_time = timestamp - last_timestamp
    t0 = time.perf_counter()
    user_current_tab = VarHandler.get("_sys_current_tab")
    read_automation, houve_atualizacao_automacao = sincronizar_entradas_automacao(read_automation)
    if houve_atualizacao_automacao:
        logging.debug("[MODBUS] Entradas de automacao sincronizadas antes da leitura do frame")

    resultado = analisar_frame(img, frameid, timestamp)
    if resultado:
        publicar_resultado_modbus(resultado)
    if resultado and resultado.get("salvar_saida"):
        processar_saida_final(resultado, pasta_imagens, pasta_csv)
    t0_output = time.perf_counter()
    output_stream(selecionar_frame_stream(img, resultado), frameid, timestamp)
    logging.info("[PERF] etapa=output_stream frameid=%s ms=%.2f", frameid, elapsed_ms(t0_output))
    tf = time.perf_counter()
    fps = 1.0 / max(tf - t0, 1e-6)
    VarHandler.set("fps", round(fps, 2))
    VarHandler.set("keep_alive_frame", not VarHandler.get("keep_alive_frame"))
    SysHandler.set("_ta_update", True)
    logging.info("[PERF] etapa=loop_total frameid=%s loop_time_ms=%s proc_ms=%.2f", frameid, round(loop_time, 2), (tf - t0) * 1000.0)
    last_timestamp = timestamp
