from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


ORIENTACOES = {
    1: {"sigla": "CE", "label": "CARCACA ESQUERDA"},
    2: {"sigla": "CD", "label": "CARCACA DIREITA"},
    3: {"sigla": "CV", "label": "CARCACA VIRADA"},
}

ROI_BANDS = [
    {"name": "roi_1", "label": "1", "top_frac": 0.00, "bottom_frac": 0.25, "color": (235, 55, 55)},
    {"name": "roi_2", "label": "2", "top_frac": 0.25, "bottom_frac": 0.41, "color": (55, 90, 235)},
    {"name": "roi_3", "label": "3", "top_frac": 0.41, "bottom_frac": 0.66, "color": (55, 200, 90)},
    {"name": "roi_4", "label": "4", "top_frac": 0.66, "bottom_frac": 1.00, "color": (235, 190, 40)},
]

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

ORIENTACAO_PROFILE_SAMPLES = 24
ORIENTACAO_CV_WIDTH_MAX = 0.31
ORIENTACAO_CV_TEXTURE_MIN = 2.6
ORIENTACAO_CV_WHITE_BONE_MAX = 0.50
ORIENTACAO_SIDE_LOW_ASYM_WEIGHT = 1.6
ORIENTACAO_SIDE_TIP_SHIFT_WEIGHT = 0.7
ORIENTACAO_SIDE_MEAN_ASYM_WEIGHT = 0.35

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

CARCACA_TISSUE_THRESHOLD = 0.0
CARCACA_MIN_Y = 65.0
CARCACA_SEED_THRESHOLD = 10.0
CARCACA_EXPAND_THRESHOLD = -10.0
CARCACA_EXPAND_MIN_Y = 60.0
RIGHT_ARTIFACT_TISSUE_THRESHOLD = 12.0
RIGHT_ARTIFACT_DISTANCE = 22.0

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


def rgb_to_lab_l_b(rgb):
    rgb_norm = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    rgb_linear = np.where(
        rgb_norm <= 0.04045,
        rgb_norm / 12.92,
        ((rgb_norm + 0.055) / 1.055) ** 2.4,
    )
    y_xyz = (
        (0.2126729 * rgb_linear[..., 0])
        + (0.7151522 * rgb_linear[..., 1])
        + (0.0721750 * rgb_linear[..., 2])
    )
    epsilon = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    fy = np.where(y_xyz > epsilon, np.cbrt(y_xyz), ((kappa * y_xyz) + 16.0) / 116.0)
    fz = np.where(z > epsilon, np.cbrt(z), ((kappa * z) + 16.0) / 116.0)
    lab_l = ((116.0 * fy) - 16.0).astype(np.float32)
    lab_b = (200.0 * (fy - fz)).astype(np.float32)
    return lab_l, lab_b


def clamp_modbus_int(value):
    return max(ROI_INT_MIN, min(ROI_INT_MAX, int(round(value))))


def sigla_para_label(sigla):
    sigla = str(sigla).upper()
    for orientacao in ORIENTACOES.values():
        if orientacao["sigla"] == sigla:
            return orientacao["label"]
    return ORIENTACOES[3]["label"]


def label_para_sigla(label):
    label = str(label).upper()
    for orientacao in ORIENTACOES.values():
        if orientacao["label"] == label:
            return orientacao["sigla"]
    return ORIENTACOES[3]["sigla"]


def componente_central(mask):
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


def filtrar_componentes(mask, min_area):
    labels, total = ndi.label(mask)
    if total == 0:
        return mask

    tamanhos = ndi.sum(mask, labels, range(1, total + 1))
    keep = np.zeros(total + 1, dtype=bool)
    for idx, tamanho in enumerate(tamanhos, start=1):
        if int(tamanho) >= int(min_area):
            keep[idx] = True
    return keep[labels]


def componentes_que_tocam_referencia(mask, referencia, dilation):
    labels, total = ndi.label(mask)
    if total == 0:
        return np.zeros_like(mask, dtype=bool)
    ref = ndi.binary_dilation(referencia, iterations=max(1, int(dilation)))
    touched = np.unique(labels[ref & (labels > 0)])
    if touched.size == 0:
        return np.zeros_like(mask, dtype=bool)
    keep = np.zeros(total + 1, dtype=bool)
    keep[touched] = True
    return keep[labels]


def extrair_segmentos_linha(row_mask):
    xs = np.flatnonzero(row_mask)
    if xs.size == 0:
        return []

    gaps = np.where(np.diff(xs) > 1)[0]
    starts = np.concatenate(([0], gaps + 1))
    ends = np.concatenate((gaps, [xs.size - 1]))
    return [(int(xs[start]), int(xs[end])) for start, end in zip(starts, ends)]


def calcular_linha_central(carcaca):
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


def dividir_lados(carcaca, center_x):
    _, w = carcaca.shape
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    center_map = center_x[:, None]
    esquerda = carcaca & (x_coords <= center_map)
    direita = carcaca & ~esquerda
    return esquerda, direita


def extrair_profile_orientacao(carcaca, center_x):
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


def extrair_features_orientacao(carcaca, center_x, y, cb, cr):
    h, w = carcaca.shape
    row_has_mask = carcaca.any(axis=1)
    valid_rows = np.flatnonzero(row_has_mask)
    profile = extrair_profile_orientacao(carcaca, center_x)

    if valid_rows.size == 0:
        return {
            "score": 0.0,
            "tip_shift": 0.0,
            "chest_shift": 0.0,
            "low_asym": 0.0,
            "mean_asym": 0.0,
            "median_width_norm": 0.0,
            "white_bone_ratio": 0.0,
            "horiz_texture": 0.0,
            "profile": profile,
        }, 0.0, 0.0, 0.0, 0.0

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

    row_idx = np.arange(h)
    ref_mask = row_has_mask & (row_idx >= ref_top) & (row_idx < ref_bottom)
    chest_mask = row_has_mask & (row_idx >= chest_top) & (row_idx < chest_bottom)
    tip_mask = row_has_mask & (row_idx >= tip_top) & (row_idx < tip_bottom)

    if int(ref_mask.sum()) < PEITO_MIN_ROWS or int(chest_mask.sum()) < PEITO_MIN_ROWS:
        fallback_score = float(np.nanmean(left_reach[row_has_mask]) - np.nanmean(right_reach[row_has_mask]))
        return {
            "score": fallback_score,
            "tip_shift": 0.0,
            "chest_shift": 0.0,
            "low_asym": fallback_score,
            "mean_asym": fallback_score,
            "median_width_norm": 0.0,
            "white_bone_ratio": 0.0,
            "horiz_texture": 0.0,
            "profile": profile,
        }, 0.0, 0.0, 0.0, 0.0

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

    low_mask = row_has_mask & (row_idx >= (y_min + int(round(body_h * 0.60)))) & (row_idx < (y_min + int(round(body_h * 0.95))))
    low_asym = float(np.nanmedian((left_reach - right_reach)[low_mask])) if np.any(low_mask) else 0.0
    mean_asym = float(np.nanmean((left_reach - right_reach)[row_has_mask])) if np.any(row_has_mask) else 0.0
    ref_body_mask = row_has_mask & (row_idx >= (y_min + int(round(body_h * 0.22)))) & (row_idx < (y_min + int(round(body_h * 0.62))))
    median_width_norm = float(np.nanmedian(row_width[ref_body_mask]) / max(1.0, float(body_h))) if np.any(ref_body_mask) else 0.0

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

    return {
        "score": score,
        "tip_shift": tip_score,
        "chest_shift": chest_shift,
        "low_asym": low_asym,
        "mean_asym": mean_asym,
        "median_width_norm": median_width_norm,
        "white_bone_ratio": white_bone_ratio,
        "horiz_texture": horiz_texture,
        "profile": profile,
    }, left_ref, right_ref, left_inf, right_inf


def classificar_orientacao_heuristica(features):
    if (
        features["median_width_norm"] <= ORIENTACAO_CV_WIDTH_MAX
        and features["horiz_texture"] >= ORIENTACAO_CV_TEXTURE_MIN
        and features["white_bone_ratio"] <= ORIENTACAO_CV_WHITE_BONE_MAX
    ):
        return "CARCACA_VIRADA"

    side_score = (
        (ORIENTACAO_SIDE_LOW_ASYM_WEIGHT * features["low_asym"])
        - (ORIENTACAO_SIDE_TIP_SHIFT_WEIGHT * features["tip_shift"])
        + (ORIENTACAO_SIDE_MEAN_ASYM_WEIGHT * features["mean_asym"])
    )
    return "CD" if side_score >= 0.0 else "CE"


def calcular_orientacao_carcaca(carcaca, center_x, y, cb, cr):
    features, left_ref, right_ref, left_inf, right_inf = extrair_features_orientacao(carcaca, center_x, y, cb, cr)
    rotulo = classificar_orientacao_heuristica(features)
    return {
        "orientacao": sigla_para_label(rotulo),
        "score": features["score"],
        "esquerda_ref_px": left_ref,
        "direita_ref_px": right_ref,
        "esquerda_inf_px": left_inf,
        "direita_inf_px": right_inf,
    }


def calcular_percentual_regiao(carcaca_mask, gordura_mask):
    carcaca_px = int(carcaca_mask.sum())
    gordura_px = int(gordura_mask.sum())
    gordura_pct = (gordura_px / carcaca_px) * 100.0 if carcaca_px else 0.0
    return carcaca_px, gordura_px, gordura_pct, clamp_modbus_int(gordura_pct)


def calcular_resultados_rois(carcaca, gordura, carcaca_esquerda, carcaca_direita, gordura_esquerda, gordura_direita):
    h, w = carcaca.shape
    resultados = []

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
        carcaca_esq_px, gordura_esq_px, gordura_esq_pct, gordura_esq_int = calcular_percentual_regiao(carcaca_esquerda & roi_mask, gordura_esquerda & roi_mask)
        carcaca_dir_px, gordura_dir_px, gordura_dir_pct, gordura_dir_int = calcular_percentual_regiao(carcaca_direita & roi_mask, gordura_direita & roi_mask)

        resultados.append({
            "name": roi["name"],
            "label": roi["label"],
            "top": top,
            "bottom": bottom,
            "color": tuple(roi["color"]),
            "centroid_x": centroid_x,
            "centroid_y": centroid_y,
            "carcaca_px": carcaca_px,
            "gordura_px": gordura_px,
            "gordura_pct": gordura_pct,
            "gordura_int": gordura_int,
            "carcaca_esquerda_px": carcaca_esq_px,
            "gordura_esquerda_px": gordura_esq_px,
            "gordura_esquerda_pct": gordura_esq_pct,
            "gordura_esquerda_int": gordura_esq_int,
            "carcaca_direita_px": carcaca_dir_px,
            "gordura_direita_px": gordura_dir_px,
            "gordura_direita_pct": gordura_dir_pct,
            "gordura_direita_int": gordura_dir_int,
        })

    return resultados


def segmentar_carcaca(rgb, y, cb, cr):
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    warm_score = (r - b) + (0.6 * (g - b)) + (0.25 * (y - 110.0))
    local_mean = ndi.gaussian_filter(y, sigma=3)
    local_sq = ndi.gaussian_filter(y ** 2, sigma=3)
    local_std = np.sqrt(np.maximum(local_sq - local_mean ** 2, 0.0))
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

    dist = ndi.distance_transform_edt(carcaca)
    right_seed_col = max(w - 23, 0)
    right_seed = np.zeros_like(carcaca, dtype=bool)
    right_seed[:, right_seed_col:] = carcaca[:, right_seed_col:]
    right_removable = carcaca & (dist < 20.0) & (tissue_score < 8.0)
    right_artifact = ndi.binary_propagation(right_seed, mask=right_removable)
    carcaca = carcaca & ~right_artifact
    carcaca = ndi.binary_closing(carcaca, iterations=2)
    carcaca = ndi.binary_fill_holes(carcaca)
    carcaca = componente_central(carcaca)

    broad_tissue = (tissue_score > CARCACA_EXPAND_THRESHOLD) & (y > CARCACA_EXPAND_MIN_Y)
    carcaca_seed = ndi.binary_dilation(carcaca, iterations=5)
    carcaca = ndi.binary_propagation(carcaca_seed, mask=(broad_tissue | carcaca_seed))
    carcaca = ndi.binary_closing(carcaca, iterations=2)
    carcaca = ndi.binary_fill_holes(carcaca)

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


def segmentar_gordura(rgb, y, cb, cr, carcaca):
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

    def robust_norm(channel):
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


def mask_to_image(mask):
    return Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), mode="L")


def pil_rgb_to_bgr_array(image):
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return rgb[..., ::-1].copy()


def add_label(image, label):
    canvas = Image.new("RGB", (image.width, image.height + 30), (18, 18, 18))
    canvas.paste(image.convert("RGB"), (0, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), label, fill=(240, 240, 240))
    return canvas


def desenhar_linha_central(image, center_x, valid_rows):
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
    return out


def desenhar_resumo(draw, resultado, orientacao_label):
    texto = (
        "ORI={orientacao} TOTAL={total}% E={esquerda}% D={direita}%".format(
            orientacao=orientacao_label,
            total=int(resultado["gordura_total_int"]),
            esquerda=int(resultado["gordura_esquerda_int"]),
            direita=int(resultado["gordura_direita_int"]),
        )
    )
    draw.rectangle([(0, 0), (620, 28)], fill=(18, 18, 18))
    draw.text((10, 7), texto, fill=(240, 240, 240))


def desenhar_rois(image, rois):
    out = image.copy()
    draw = ImageDraw.Draw(out)
    w = out.width

    for roi in rois:
        y0 = roi["top"]
        y1 = max(roi["bottom"] - 1, roi["top"])
        color = roi["color"]
        draw.rectangle([(0, y0), (w - 1, y1)], outline=color, width=2)
        texto = "{label}: {total}% | E{esq}% D{dir}%".format(
            label=roi["label"],
            total=int(roi["gordura_int"]),
            esq=int(roi["gordura_esquerda_int"]),
            dir=int(roi["gordura_direita_int"]),
        )
        text_y = max(30, min(y1 - 18, y0 + 4))
        draw.rectangle([(8, text_y - 2), (210, text_y + 16)], fill=(18, 18, 18))
        draw.text((12, text_y), texto, fill=color)
    return out


def montar_overlay(rgb, carcaca, gordura, rois, center_x, valid_rows, orientacao_label, resultado):
    base = Image.fromarray(rgb.astype(np.uint8), mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    carcaca_borda = ndi.binary_dilation(carcaca, iterations=3) ^ carcaca
    arr = np.array(overlay, copy=True)
    arr[gordura] = np.array([220, 40, 40, 120], dtype=np.uint8)
    arr[carcaca_borda] = np.array([50, 220, 90, 255], dtype=np.uint8)
    overlay = Image.fromarray(arr, mode="RGBA")
    composed = Image.alpha_composite(base, overlay).convert("RGB")
    composed = desenhar_linha_central(composed, center_x, valid_rows)
    composed = desenhar_rois(composed, rois)
    draw = ImageDraw.Draw(composed)
    desenhar_resumo(draw, resultado, orientacao_label)
    return composed


def montar_painel(original, carcaca, gordura, overlay):
    mask_carcaca = mask_to_image(carcaca).convert("RGB")
    mask_gordura = mask_to_image(gordura).convert("RGB")
    quadros = [
        add_label(Image.fromarray(original.astype(np.uint8), mode="RGB"), "Original"),
        add_label(mask_carcaca, "Mascara carcaca"),
        add_label(mask_gordura, "Mascara gordura"),
        add_label(overlay, "Overlay"),
    ]
    largura = max(img.width for img in quadros)
    altura = max(img.height for img in quadros)
    painel = Image.new("RGB", (largura * 2, altura * 2), (24, 24, 24))
    posicoes = [(0, 0), (largura, 0), (0, altura), (largura, altura)]
    for img, pos in zip(quadros, posicoes):
        painel.paste(img, pos)
    return painel


def analisar_bgr_frame(nome, frame_bgr):
    rgb_uint8 = frame_bgr[..., ::-1].copy()
    rgb = rgb_uint8.astype(np.float32)
    ycbcr = np.asarray(Image.fromarray(rgb_uint8, mode="RGB").convert("YCbCr"), dtype=np.float32)
    y = ycbcr[..., 0]
    cb = ycbcr[..., 1]
    cr = ycbcr[..., 2]

    carcaca = segmentar_carcaca(rgb, y, cb, cr)
    gordura = segmentar_gordura(rgb, y, cb, cr, carcaca)
    center_x, valid_rows = calcular_linha_central(carcaca)
    carcaca_esquerda, carcaca_direita = dividir_lados(carcaca, center_x)
    orientacao = calcular_orientacao_carcaca(carcaca, center_x, y, cb, cr)
    gordura_esquerda = gordura & carcaca_esquerda
    gordura_direita = gordura & carcaca_direita

    carcaca_px, gordura_px, gordura_pct, gordura_total_int = calcular_percentual_regiao(carcaca, gordura)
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

    orientacao_sigla = label_para_sigla(orientacao["orientacao"])
    orientacao_int = 3
    for codigo, dados in ORIENTACOES.items():
        if dados["sigla"] == orientacao_sigla:
            orientacao_int = codigo
            break

    resultado = {
        "nome": nome,
        "carcaca_px": carcaca_px,
        "gordura_px": gordura_px,
        "gordura_total_pct": gordura_pct,
        "gordura_total_int": gordura_total_int,
        "gordura_esquerda_pct": esquerda_pct,
        "gordura_esquerda_int": esquerda_int,
        "gordura_direita_pct": direita_pct,
        "gordura_direita_int": direita_int,
        "orientacao_label": orientacao["orientacao"],
        "orientacao_sigla": orientacao_sigla,
        "orientacao_int": orientacao_int,
        "orientacao_score": orientacao["score"],
        "carcaca_mask": carcaca,
        "gordura_mask": gordura,
    }

    for roi in roi_resultados:
        resultado["{0}_pct".format(roi["name"])] = roi["gordura_pct"]
        resultado["{0}_int".format(roi["name"])] = roi["gordura_int"]
        resultado["{0}_esquerda_pct".format(roi["name"])] = roi["gordura_esquerda_pct"]
        resultado["{0}_esquerda_int".format(roi["name"])] = roi["gordura_esquerda_int"]
        resultado["{0}_direita_pct".format(roi["name"])] = roi["gordura_direita_pct"]
        resultado["{0}_direita_int".format(roi["name"])] = roi["gordura_direita_int"]

    overlay = montar_overlay(
        rgb,
        carcaca,
        gordura,
        roi_resultados,
        center_x,
        valid_rows,
        orientacao["orientacao"],
        resultado,
    )
    painel = montar_painel(rgb, carcaca, gordura, overlay)
    resultado["frame_overlay"] = pil_rgb_to_bgr_array(overlay)
    resultado["frame_audit"] = pil_rgb_to_bgr_array(painel)
    return resultado
