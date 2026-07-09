from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE_SCRIPT = ROOT / "scripts" / "testar_percentual_gordura.py"
IMAGE_DIR = ROOT / "banco de dados" / "gordura"
OUTPUT_DIR = ROOT / "resultados" / "dataset_pseudorotulos_carcaca_2026-04-10"


def load_base_module():
    spec = importlib.util.spec_from_file_location("prima_testar_percentual_gordura_dataset", SOURCE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Nao foi possivel carregar {SOURCE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


base = load_base_module()

# Garante que o pseudo-rotulo use a versao aceita antes do belly rescue.
base.GRABCUT_CROP_BGMODEL_BELLY_TOP_FRAC = 0.70
base.GRABCUT_CROP_BGMODEL_BELLY_BOTTOM_FRAC = 0.60


def edge_jitter(mask: np.ndarray) -> float:
    if not mask.any():
        return 1e9
    h, w = mask.shape
    row_has = mask.any(axis=1)
    if int(row_has.sum()) < 3:
        return 1e9
    left = np.argmax(mask, axis=1).astype(np.float32)
    right = (w - 1 - np.argmax(mask[:, ::-1], axis=1)).astype(np.float32)
    dl = np.abs(np.diff(left[row_has]))
    dr = np.abs(np.diff(right[row_has]))
    return float(np.mean(dl + dr))


def montar_overlay_carcaca(rgb: np.ndarray, carcaca: np.ndarray):
    base_img = Image.fromarray(rgb.astype(np.uint8), mode="RGB").convert("RGBA")
    overlay = np.zeros((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    carcaca_borda = base.ndi.binary_dilation(carcaca, iterations=3) ^ carcaca
    overlay[carcaca] = np.array([60, 210, 120, 92], dtype=np.uint8)
    overlay[carcaca_borda] = np.array([40, 255, 120, 255], dtype=np.uint8)
    overlay_img = Image.fromarray(overlay, mode="RGBA")
    return Image.alpha_composite(base_img, overlay_img).convert("RGB")


def risco_suspeita(score: float, left_touch: float, right_touch: float, bottom: float, area_ratio: float, jitter: float) -> float:
    risco = 0.0
    risco += max(0.0, 3.0 - score) * 3.5
    risco += max(left_touch, right_touch) * 5.0
    risco += max(0.0, 0.82 - bottom) * 20.0
    risco += max(0.0, area_ratio - 0.62) * 14.0
    risco += max(0.0, 0.22 - area_ratio) * 20.0
    risco += max(0.0, jitter - 1.0) * 1.8
    return risco


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=IMAGE_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=0, help="0 = usa todas as imagens")
    parser.add_argument("--recursive", action="store_true", help="Busca imagens recursivamente nas subpastas")
    parser.add_argument(
        "--include-subdirs",
        nargs="*",
        default=None,
        help="Mantem apenas imagens cujas subpastas contenham um dos textos informados",
    )
    return parser.parse_args()


def coletar_imagens(input_dir: Path, limit: int, recursive: bool, include_subdirs: list[str] | None) -> list[Path]:
    files: list[Path] = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        if recursive:
            files.extend(input_dir.rglob(ext))
        else:
            files.extend(input_dir.glob(ext))
    files = sorted(files)
    if include_subdirs:
        filtros = [item.casefold() for item in include_subdirs]
        kept = []
        for path in files:
            rel_parts = [part.casefold() for part in path.relative_to(input_dir).parts[:-1]]
            haystack = " / ".join(rel_parts)
            if any(token in haystack for token in filtros):
                kept.append(path)
        files = kept
    if limit <= 0 or len(files) <= limit:
        return files
    idxs = np.linspace(0, len(files) - 1, num=limit)
    selected = []
    seen = set()
    for idx in idxs:
        pos = int(round(float(idx)))
        pos = max(0, min(len(files) - 1, pos))
        if pos not in seen:
            selected.append(files[pos])
            seen.add(pos)
    return selected


def stem_saida(input_dir: Path, path: Path) -> str:
    rel = path.relative_to(input_dir)
    parts = list(rel.parts[:-1]) + [path.stem]
    safe = "__".join(part.replace(" ", "_") for part in parts)
    return safe


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    orig_dir = output_dir / "originais"
    mask_dir = output_dir / "mascaras_carcaca"
    overlay_dir = output_dir / "overlays_carcaca"
    for d in (orig_dir, mask_dir, overlay_dir):
        d.mkdir(parents=True, exist_ok=True)

    rows = []
    paths = coletar_imagens(args.input_dir, args.limit, args.recursive, args.include_subdirs)
    for path in paths:
        rgb, ycbcr, rgb_uint8 = base.carregar_arrays(path)
        y, cb, cr = [ycbcr[..., idx] for idx in range(3)]
        stem = stem_saida(args.input_dir, path)

        t0 = time.perf_counter()
        carcaca = base.segmentar_carcaca_grabcut_crop_bgmodel_grabcut_fullres(rgb, y, cb, cr)
        tempo_ms = (time.perf_counter() - t0) * 1000.0

        if carcaca.any():
            rows_mask, cols_mask = np.where(carcaca)
            bbox = (int(cols_mask.min()), int(rows_mask.min()), int(cols_mask.max()), int(rows_mask.max()))
        else:
            bbox = (0, 0, 0, 0)

        area_ratio = base.area_ratio_mask(carcaca)
        top, bottom, height_cov, width_cov = base.candidate_extent_metrics_global(carcaca)
        left_touch, right_touch = base.mask_touch_ratio(carcaca)
        score = base.score_plausibilidade_carcaca(carcaca)
        jitter = edge_jitter(carcaca)
        risco = risco_suspeita(score, left_touch, right_touch, bottom, area_ratio, jitter)

        Image.fromarray(rgb_uint8, mode="RGB").save(orig_dir / f"{stem}__original.png", quality=95)
        base.mask_to_image(carcaca).save(mask_dir / f"{stem}__mascara_carcaca.png")
        montar_overlay_carcaca(rgb, carcaca).save(overlay_dir / f"{stem}__overlay_carcaca.png", quality=95)

        rows.append(
            {
                "arquivo": path.name,
                "arquivo_relativo": str(path.relative_to(args.input_dir)),
                "tempo_ms": f"{tempo_ms:.2f}",
                "carcaca_px": int(carcaca.sum()),
                "bbox_xyxy": f"{bbox}",
                "area_ratio": f"{area_ratio:.6f}",
                "top": f"{top:.6f}",
                "bottom": f"{bottom:.6f}",
                "height_cov": f"{height_cov:.6f}",
                "width_cov": f"{width_cov:.6f}",
                "left_touch": f"{left_touch:.6f}",
                "right_touch": f"{right_touch:.6f}",
                "edge_jitter": f"{jitter:.4f}",
                "score_plausibilidade": f"{score:.4f}",
                "risco_suspeita": f"{risco:.4f}",
                "caminho_original": str((orig_dir / f"{stem}__original.png").resolve()),
                "caminho_mascara": str((mask_dir / f"{stem}__mascara_carcaca.png").resolve()),
                "caminho_overlay": str((overlay_dir / f"{stem}__overlay_carcaca.png").resolve()),
            }
        )

    detalhe_path = output_dir / "pseudorotulos_carcaca.csv"
    with detalhe_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=[
                "arquivo",
                "arquivo_relativo",
                "tempo_ms",
                "carcaca_px",
                "bbox_xyxy",
                "area_ratio",
                "top",
                "bottom",
                "height_cov",
                "width_cov",
                "left_touch",
                "right_touch",
                "edge_jitter",
                "score_plausibilidade",
                "risco_suspeita",
                "caminho_original",
                "caminho_mascara",
                "caminho_overlay",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    priorizado = sorted(rows, key=lambda row: float(row["risco_suspeita"]), reverse=True)
    prioridade_path = output_dir / "revisao_priorizada.csv"
    with prioridade_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(priorizado[0].keys()))
        writer.writeheader()
        for row in priorizado:
            writer.writerow(row)

    readme = output_dir / "README.md"
    lines = [
        "# Dataset Pseudo-Rotulos Carcaca",
        "",
        "Base:",
        f"- `{args.input_dir}`",
        f"- total processado: `{len(paths)}`",
        "",
        "Metodo usado:",
        "- `grabcut_crop_bgmodel_grabcut_fullres`",
        "- com `precut` lateral fixo",
        "- com `belly rescue` explicitamente desabilitado para manter a versao aceita do estudo",
        "",
        "Arquivos gerados:",
        "- `originais/<nome>__original.png`",
        "- `mascaras_carcaca/<nome>__mascara_carcaca.png`",
        "- `overlays_carcaca/<nome>__overlay_carcaca.png`",
        "- `pseudorotulos_carcaca.csv`",
        "- `revisao_priorizada.csv`",
        "",
        "Como revisar:",
        "- comece por `revisao_priorizada.csv`",
        "- os maiores `risco_suspeita` sao os casos mais suspeitos para excluir ou revisar",
        "",
        "Metricas de risco consideradas:",
        "- score de plausibilidade baixo",
        "- toque forte na lateral",
        "- carcaça curta embaixo",
        "- area muito grande ou muito pequena",
        "- jitter alto nas bordas",
        "",
    ]
    readme.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
