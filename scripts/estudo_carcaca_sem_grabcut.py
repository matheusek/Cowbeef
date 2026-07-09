from __future__ import annotations

import csv
import importlib.util
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


ROOT = Path(__file__).resolve().parents[1]
SOURCE_SCRIPT = ROOT / "scripts" / "testar_percentual_gordura.py"
IMAGE_DIR = ROOT / "banco de dados" / "gordura"
OUTPUT_DIR = ROOT / "resultados" / "estudo_carcaca_sem_grabcut_2026-04-09"


def load_base_module():
    spec = importlib.util.spec_from_file_location("prima_testar_percentual_gordura", SOURCE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Nao foi possivel carregar {SOURCE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


base = load_base_module()


@dataclass
class MethodResult:
    arquivo: str
    metodo: str
    tempo_carcaca_ms: float
    tempo_pipeline_ms: float
    carcaca_px: int
    gordura_px: int
    gordura_pct: float
    area_ratio: float
    top: float
    bottom: float
    height_cov: float
    width_cov: float
    left_touch: float
    right_touch: float
    edge_jitter: float
    score_plausibilidade: float
    classe_texto: str
    orientacao: str


def warm_channel(rgb: np.ndarray) -> np.ndarray:
    return (rgb[..., 0] - rgb[..., 2]) + (0.45 * (rgb[..., 1] - rgb[..., 2]))


def base_seed_fast(rgb: np.ndarray, y: np.ndarray) -> np.ndarray:
    carcaca = base.segmentar_carcaca_fast_pass(
        rgb,
        y,
        downsample=base.CARCACA_DOWNSAMPLE,
        tissue_warm_min=base.CARCACA_FAST_TISSUE_WARM_MIN,
        broad_warm_min=base.CARCACA_FAST_BROAD_WARM_MIN,
        broad_bright_warm_min=base.CARCACA_FAST_BROAD_BRIGHT_WARM_MIN,
        right_margin_top=4.5,
        right_margin_bottom=7.0,
        roi_iters=3,
        central_left_frac=0.08,
        central_right_frac=0.90,
    )
    if base.mascara_carcaca_ruim(carcaca):
        carcaca = base.segmentar_carcaca_fast_pass(
            rgb,
            y,
            downsample=base.CARCACA_DOWNSAMPLE,
            tissue_warm_min=base.CARCACA_FAST_FALLBACK_TISSUE_WARM_MIN,
            broad_warm_min=base.CARCACA_FAST_FALLBACK_BROAD_WARM_MIN,
            broad_bright_warm_min=base.CARCACA_FAST_FALLBACK_BROAD_BRIGHT_WARM_MIN,
            right_margin_top=base.CARCACA_FAST_FALLBACK_RIGHT_MARGIN_TOP,
            right_margin_bottom=base.CARCACA_FAST_FALLBACK_RIGHT_MARGIN_BOTTOM,
            roi_iters=base.CARCACA_FAST_FALLBACK_ROI_ITERS,
            central_left_frac=base.CARCACA_FAST_FALLBACK_CENTRAL_LEFT_FRAC,
            central_right_frac=base.CARCACA_FAST_FALLBACK_CENTRAL_RIGHT_FRAC,
        )
    return base.componente_central(carcaca)


def finalize_mask(rgb: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    refined = base.expandir_carcaca_recall(rgb, y, mask)
    refined = base.refinar_carcaca_por_roi(rgb, y, refined)
    refined = base.componente_central(refined)
    refined = base.suavizar_contorno_carcaca(refined)
    return refined


def method_heuristica(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    return base.segmentar_carcaca_heuristica(rgb, y, cb, cr)


def method_fastpass(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    return finalize_mask(rgb, y, base_seed_fast(rgb, y))


def method_fundo_conectado(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    seed = base_seed_fast(rgb, y)
    if not seed.any():
        return seed
    mask = base.segmentar_carcaca_por_fundo(rgb, y, seed)
    return finalize_mask(rgb, y, mask)


def method_watershed_seed(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    seed = base_seed_fast(rgb, y)
    if not seed.any():
        return seed
    h, w = y.shape
    warm = warm_channel(rgb)
    edge = max(8, int(round(w * 0.06)))
    bg_y = np.median(np.concatenate([y[:, :edge], y[:, -edge:]], axis=1), axis=1).astype(np.float32)
    bg_warm = np.median(np.concatenate([warm[:, :edge], warm[:, -edge:]], axis=1), axis=1).astype(np.float32)
    score = (
        y
        + (0.38 * np.maximum(warm - bg_warm[:, None], 0.0))
        + (0.16 * np.maximum(y - bg_y[:, None], 0.0))
    )
    score = ndi.gaussian_filter(score, sigma=(1.0, 1.2), mode="nearest")
    grad = np.hypot(ndi.sobel(score, axis=0), ndi.sobel(score, axis=1))
    grad = (grad / max(1e-6, float(grad.max())) * 255.0).astype(np.uint8)

    markers = np.zeros((h, w), dtype=np.int16)
    border = max(6, int(round(w * 0.04)))
    markers[:, :border] = 1
    markers[:, w - border:] = 1
    markers[: max(4, int(round(h * 0.02))), :] = 1
    markers[seed] = 2
    labels = ndi.watershed_ift(grad, markers)
    mask = labels == 2
    mask = ndi.binary_fill_holes(mask)
    mask = base.componente_central(mask)
    return finalize_mask(rgb, y, mask)


def _candidate_from_background(rgb: np.ndarray, y: np.ndarray, seed: np.ndarray) -> np.ndarray:
    h, w = y.shape
    warm = warm_channel(rgb)
    edge = max(8, int(round(w * base.CARCACA_BG_EDGE_FRAC)))
    bg_y = ndi.gaussian_filter1d(
        np.median(np.concatenate([y[:, :edge], y[:, -edge:]], axis=1), axis=1).astype(np.float32),
        sigma=2.5,
        mode="nearest",
    )
    bg_warm = ndi.gaussian_filter1d(
        np.median(np.concatenate([warm[:, :edge], warm[:, -edge:]], axis=1), axis=1).astype(np.float32),
        sigma=2.5,
        mode="nearest",
    )
    broad = (
        ((y > (bg_y[:, None] + 10.0)) & (warm > (bg_warm[:, None] + 4.0)))
        | ((y > (bg_y[:, None] + 18.0)) & (warm > -28.0))
        | ((y > 92.0) & (warm > -12.0))
    )
    broad &= y > 48.0
    envelope = ndi.binary_dilation(seed, iterations=18)
    candidate = broad & envelope
    candidate = ndi.binary_opening(candidate, iterations=1)
    candidate = ndi.binary_closing(candidate, iterations=2)
    return candidate


def _row_edges_from_mask(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def _build_silhouette_from_edges(
    h: int,
    w: int,
    left: np.ndarray,
    right: np.ndarray,
    row_has: np.ndarray,
) -> np.ndarray:
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    mask = (x_coords >= left[:, None]) & (x_coords <= right[:, None]) & row_has[:, None]
    mask = ndi.binary_closing(mask, iterations=1)
    mask = ndi.binary_fill_holes(mask)
    return base.componente_central(mask)


def _fixed_precut(
    rgb: np.ndarray,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
    left_frac: float = 0.08,
    right_frac: float = 0.08,
):
    h, w = y.shape
    left_cut = int(round(w * left_frac))
    right_cut = int(round(w * right_frac))
    x0 = min(max(0, left_cut), max(0, w - 40))
    x1 = max(min(w, w - right_cut), x0 + 40)
    return (rgb[:, x0:x1, :], y[:, x0:x1], cb[:, x0:x1], cr[:, x0:x1], x0, x1, h, w)


def _restore_mask(mask_crop: np.ndarray, x0: int, x1: int, h: int, w: int) -> np.ndarray:
    out = np.zeros((h, w), dtype=bool)
    out[:, x0:x1] = mask_crop
    return base.componente_central(out)


def method_silhueta_linhas(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    seed = base_seed_fast(rgb, y)
    if not seed.any():
        return seed
    candidate = _candidate_from_background(rgb, y, seed) | seed
    left, right, row_has = _row_edges_from_mask(candidate)
    if not row_has.any():
        return seed
    left = ndi.percentile_filter(left, percentile=70.0, size=19, mode="nearest")
    right = ndi.percentile_filter(right, percentile=30.0, size=19, mode="nearest")
    left = ndi.gaussian_filter1d(left, sigma=2.2, mode="nearest")
    right = ndi.gaussian_filter1d(right, sigma=2.2, mode="nearest")
    mask = _build_silhouette_from_edges(y.shape[0], y.shape[1], left, right, row_has)
    return finalize_mask(rgb, y, mask)


def method_silhueta_snap(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    seed = base_seed_fast(rgb, y)
    if not seed.any():
        return seed
    base_mask = method_silhueta_linhas(rgb, y, cb, cr)
    if not base_mask.any():
        return seed
    h, w = y.shape
    warm = warm_channel(rgb)
    score = ndi.gaussian_filter(y + (0.32 * np.maximum(warm, -20.0)), sigma=(1.0, 1.0), mode="nearest")
    grad_x = ndi.sobel(score, axis=1)
    left, right, row_has = _row_edges_from_mask(base_mask)
    left_snapped = left.copy()
    right_snapped = right.copy()
    search = 12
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
            left_snapped[row] = float(lx0 + int(np.argmax(left_slice)))
        if right_slice.size:
            right_snapped[row] = float(rx0 + int(np.argmax(right_slice)))
    left_snapped = ndi.median_filter(left_snapped, size=15, mode="nearest")
    right_snapped = ndi.median_filter(right_snapped, size=15, mode="nearest")
    left_snapped = ndi.gaussian_filter1d(left_snapped, sigma=2.0, mode="nearest")
    right_snapped = ndi.gaussian_filter1d(right_snapped, sigma=2.0, mode="nearest")
    right_snapped = np.maximum(right_snapped, left_snapped + 12.0)
    mask = _build_silhouette_from_edges(h, w, left_snapped, right_snapped, row_has)
    return finalize_mask(rgb, y, mask)


def method_watershed_precut(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    rgb_c, y_c, cb_c, cr_c, x0, x1, h, w = _fixed_precut(rgb, y, cb, cr)
    mask_crop = method_watershed_seed(rgb_c, y_c, cb_c, cr_c)
    return _restore_mask(mask_crop, x0, x1, h, w)


def method_silhueta_precut(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    rgb_c, y_c, cb_c, cr_c, x0, x1, h, w = _fixed_precut(rgb, y, cb, cr)
    mask_crop = method_silhueta_linhas(rgb_c, y_c, cb_c, cr_c)
    return _restore_mask(mask_crop, x0, x1, h, w)


def method_watershed_snap(rgb: np.ndarray, y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    base_mask = method_watershed_seed(rgb, y, cb, cr)
    if not base_mask.any():
        return base_mask
    h, w = y.shape
    warm = warm_channel(rgb)
    score = ndi.gaussian_filter(y + (0.30 * np.maximum(warm, -18.0)), sigma=(1.0, 1.0), mode="nearest")
    grad_x = ndi.sobel(score, axis=1)
    left, right, row_has = _row_edges_from_mask(base_mask)
    left = ndi.percentile_filter(left, percentile=68.0, size=17, mode="nearest")
    right = ndi.percentile_filter(right, percentile=32.0, size=17, mode="nearest")
    left_snapped = left.copy()
    right_snapped = right.copy()
    search = 10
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
            left_snapped[row] = float(lx0 + int(np.argmax(left_slice)))
        if right_slice.size:
            right_snapped[row] = float(rx0 + int(np.argmax(right_slice)))
    left_snapped = ndi.median_filter(left_snapped, size=17, mode="nearest")
    right_snapped = ndi.median_filter(right_snapped, size=17, mode="nearest")
    left_snapped = ndi.gaussian_filter1d(left_snapped, sigma=2.0, mode="nearest")
    right_snapped = ndi.gaussian_filter1d(right_snapped, sigma=2.0, mode="nearest")
    right_snapped = np.maximum(right_snapped, left_snapped + 14.0)
    mask = _build_silhouette_from_edges(h, w, left_snapped, right_snapped, row_has)
    mask &= ndi.binary_dilation(base_mask, iterations=10)
    mask = ndi.binary_fill_holes(mask)
    mask = base.componente_central(mask)
    return finalize_mask(rgb, y, mask)


METHODS = {
    "heuristica": method_heuristica,
    "fastpass": method_fastpass,
    "fundo_conectado": method_fundo_conectado,
    "watershed_seed": method_watershed_seed,
    "watershed_snap": method_watershed_snap,
    "watershed_precut": method_watershed_precut,
    "silhueta_linhas": method_silhueta_linhas,
    "silhueta_snap": method_silhueta_snap,
    "silhueta_precut": method_silhueta_precut,
}


def edge_jitter(mask: np.ndarray) -> float:
    if not mask.any():
        return 1e9
    left, right, row_has = _row_edges_from_mask(mask)
    if int(row_has.sum()) < 3:
        return 1e9
    dl = np.abs(np.diff(left[row_has]))
    dr = np.abs(np.diff(right[row_has]))
    return float(np.mean(dl + dr))


def avaliar_metodo(path: Path, metodo: str, output_dir: Path) -> MethodResult:
    rgb, ycbcr, _ = base.carregar_arrays(path)
    y, cb, cr = [ycbcr[..., idx] for idx in range(3)]

    t0 = time.perf_counter()
    carcaca = METHODS[metodo](rgb, y, cb, cr)
    t1 = time.perf_counter()

    gordura = base.segmentar_gordura(rgb, y, cb, cr, carcaca)
    center_x, valid_rows = base.calcular_linha_central(carcaca)
    orientacao = base.calcular_orientacao_carcaca(carcaca, center_x, y, cb, cr)
    carcaca_esquerda, carcaca_direita = base.dividir_lados(carcaca, center_x)
    gordura_esquerda = gordura & carcaca_esquerda
    gordura_direita = gordura & carcaca_direita
    _, _, esquerda_pct, esquerda_int = base.calcular_percentual_regiao(carcaca_esquerda, gordura_esquerda)
    _, _, direita_pct, direita_int = base.calcular_percentual_regiao(carcaca_direita, gordura_direita)
    roi_resultados = base.calcular_resultados_rois(
        carcaca,
        gordura,
        carcaca_esquerda,
        carcaca_direita,
        gordura_esquerda,
        gordura_direita,
    )
    gordura_total_int = base.clamp_modbus_int((float(gordura.sum()) / float(max(int(carcaca.sum()), 1))) * 100.0)
    orientacao_sigla = base.ORIENTACAO_DISPLAY_TO_SIGLA.get(orientacao.orientacao, "CV")
    orientacao_int = base.ORIENTACAO_SIGLA_TO_INT.get(orientacao_sigla, 3)
    classificacao = base.classificar_carcaca_por_percentuais(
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
    overlay = base.montar_overlay(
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
    overlay.save(output_dir / f"{path.stem}__overlay_gordura.png", quality=95)
    t2 = time.perf_counter()

    carcaca_px = int(carcaca.sum())
    gordura_px = int(gordura.sum())
    gordura_pct = (gordura_px / carcaca_px) * 100.0 if carcaca_px else 0.0
    top, bottom, height_cov, width_cov = base.candidate_extent_metrics_global(carcaca)
    left_touch, right_touch = base.mask_touch_ratio(carcaca)
    return MethodResult(
        arquivo=path.name,
        metodo=metodo,
        tempo_carcaca_ms=(t1 - t0) * 1000.0,
        tempo_pipeline_ms=(t2 - t0) * 1000.0,
        carcaca_px=carcaca_px,
        gordura_px=gordura_px,
        gordura_pct=gordura_pct,
        area_ratio=base.area_ratio_mask(carcaca),
        top=top,
        bottom=bottom,
        height_cov=height_cov,
        width_cov=width_cov,
        left_touch=left_touch,
        right_touch=right_touch,
        edge_jitter=edge_jitter(carcaca),
        score_plausibilidade=base.score_plausibilidade_carcaca(carcaca),
        classe_texto=classificacao.classe_texto,
        orientacao=orientacao.orientacao,
    )


def escrever_detalhe_csv(rows: list[MethodResult], csv_path: Path) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "arquivo",
                "metodo",
                "tempo_carcaca_ms",
                "tempo_pipeline_ms",
                "carcaca_px",
                "gordura_px",
                "gordura_pct",
                "area_ratio",
                "top",
                "bottom",
                "height_cov",
                "width_cov",
                "left_touch",
                "right_touch",
                "edge_jitter",
                "score_plausibilidade",
                "classe_texto",
                "orientacao",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.arquivo,
                    row.metodo,
                    f"{row.tempo_carcaca_ms:.2f}",
                    f"{row.tempo_pipeline_ms:.2f}",
                    row.carcaca_px,
                    row.gordura_px,
                    f"{row.gordura_pct:.4f}",
                    f"{row.area_ratio:.6f}",
                    f"{row.top:.6f}",
                    f"{row.bottom:.6f}",
                    f"{row.height_cov:.6f}",
                    f"{row.width_cov:.6f}",
                    f"{row.left_touch:.6f}",
                    f"{row.right_touch:.6f}",
                    f"{row.edge_jitter:.4f}",
                    f"{row.score_plausibilidade:.4f}",
                    row.classe_texto,
                    row.orientacao,
                ]
            )


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float32), 95))


def escrever_resumo_csv(rows: list[MethodResult], csv_path: Path) -> None:
    methods = sorted({row.metodo for row in rows})
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "metodo",
                "n",
                "tempo_carcaca_ms_mean",
                "tempo_carcaca_ms_p95",
                "tempo_pipeline_ms_mean",
                "tempo_pipeline_ms_p95",
                "carcaca_px_mean",
                "gordura_pct_mean",
                "score_plausibilidade_mean",
                "edge_jitter_mean",
                "left_touch_mean",
                "right_touch_mean",
                "width_cov_mean",
                "bottom_mean",
            ]
        )
        for method in methods:
            subset = [row for row in rows if row.metodo == method]
            writer.writerow(
                [
                    method,
                    len(subset),
                    f"{np.mean([row.tempo_carcaca_ms for row in subset]):.2f}",
                    f"{p95([row.tempo_carcaca_ms for row in subset]):.2f}",
                    f"{np.mean([row.tempo_pipeline_ms for row in subset]):.2f}",
                    f"{p95([row.tempo_pipeline_ms for row in subset]):.2f}",
                    f"{np.mean([row.carcaca_px for row in subset]):.2f}",
                    f"{np.mean([row.gordura_pct for row in subset]):.4f}",
                    f"{np.mean([row.score_plausibilidade for row in subset]):.4f}",
                    f"{np.mean([row.edge_jitter for row in subset]):.4f}",
                    f"{np.mean([row.left_touch for row in subset]):.4f}",
                    f"{np.mean([row.right_touch for row in subset]):.4f}",
                    f"{np.mean([row.width_cov for row in subset]):.4f}",
                    f"{np.mean([row.bottom for row in subset]):.4f}",
                ]
            )


def escrever_leitura(rows: list[MethodResult], output_dir: Path) -> None:
    methods = sorted({row.metodo for row in rows})
    lines = [
        "# Estudo Carcaca Sem GrabCut",
        "",
        "Metodos avaliados:",
    ]
    for method in methods:
        subset = [row for row in rows if row.metodo == method]
        lines.append(
            f"- `{method}`: carcaca `{np.mean([r.tempo_carcaca_ms for r in subset]):.1f} ms`, "
            f"pipeline `{np.mean([r.tempo_pipeline_ms for r in subset]):.1f} ms`, "
            f"plausibilidade `{np.mean([r.score_plausibilidade for r in subset]):.2f}`"
        )
    lines.extend(
        [
            "",
            "Arquivos:",
            "- `benchmark_detalhe.csv`",
            "- `benchmark_resumo.csv`",
            "- subpastas por metodo contendo apenas `overlay_gordura`",
            "",
            "Observacao:",
            "- estudo rodado sem `grabCut` direto; `scikit-image` nao estava disponivel para `random walker`/`Chan-Vese`/`active contour` classicos",
        ]
    )
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    paths = sorted(IMAGE_DIR.glob("*.png"))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected_methods = sys.argv[1:] if len(sys.argv) > 1 else list(METHODS.keys())
    all_rows: list[MethodResult] = []
    for method in selected_methods:
        if method not in METHODS:
            raise ValueError(f"Metodo invalido: {method}")
        method_dir = OUTPUT_DIR / method
        method_dir.mkdir(parents=True, exist_ok=True)
        for path in paths:
            all_rows.append(avaliar_metodo(path, method, method_dir))
    escrever_detalhe_csv(all_rows, OUTPUT_DIR / "benchmark_detalhe.csv")
    escrever_resumo_csv(all_rows, OUTPUT_DIR / "benchmark_resumo.csv")
    escrever_leitura(all_rows, OUTPUT_DIR)


if __name__ == "__main__":
    main()
