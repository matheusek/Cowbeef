from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "resultados/preparacao_treino_gordura_s6_2026-06-23/manifest_amostra_treino_gordura_s6_v1.csv"
DEFAULT_OUTPUT_DIR = ROOT / "resultados/features_treino_gordura_s6_2026-06-23"
DEFAULT_OUTPUT_CSV = DEFAULT_OUTPUT_DIR / "features_treino_gordura_s6.csv"

sys.path.insert(0, str((ROOT / "scripts").resolve()))
import validar_runtime_s6_zonas_orange_smoke as smoke  # noqa: E402


FEATURE_FIELDS = [
    "sample_idx",
    "arquivo",
    "banco",
    "dia",
    "classe_codigo",
    "classe_nome",
    "classe_pasta_original",
    "tem_direcionamento",
    "orientacao_nome",
    "duplicate_stem_count",
    "triagem_sigla",
    "triagem_int",
    "orientacao_sigla",
    "orientacao_int",
    "gordura_total_int",
    "gordura_esquerda_int",
    "gordura_direita_int",
    "gordura_lado_abs_diff",
    "gordura_lado_max",
    "gordura_lado_min",
    "z1_int",
    "z2_int",
    "z3_int",
    "z4_int",
    "z5_int",
    "z6_int",
    "z7_int",
    "feat_z_media",
    "feat_z_min",
    "feat_z_max",
    "feat_z_range",
    "feat_z_std",
    "feat_z_count_ge_10",
    "feat_z_count_ge_25",
    "feat_z_count_ge_50",
    "feat_z_count_ge_75",
    "feat_z_nobre_media_z3_z4_z7",
    "feat_z_nobre_min_z3_z4_z7",
    "feat_z_nobre_max_z3_z4_z7",
    "feat_z_picanha_maminha_min_z4_z7",
    "feat_z_dianteiro_media_z1_z2",
    "feat_z_barriga_media_z2_z6_z7",
    "feat_z_coluna_media_z1_z3_z4",
    "feat_z_coxao_z5",
    "feat_z_costelas_z6",
    "feat_z_uniformidade_100_menos_std",
    "feat_z_amplitude_nobre_menos_dianteiro",
    "feat_z_min_presenca_michel_z1_z3_z4_z5_z7",
    "tempo_total_ms",
    "tempo_triagem_ms",
    "tempo_segmentar_carcaca_ms",
    "tempo_segmentar_gordura_ms",
    "tempo_metricas_ms",
    "motivo_fluxo",
    "erro",
    "overlay_path",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--max-images", type=int, default=0, help="0 processa tudo")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-overlay-every", type=int, default=0, help="0 nao salva overlays")
    parser.add_argument("--overlay-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "overlays")
    return parser.parse_args()


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def load_done(output_csv: Path) -> set[str]:
    if not output_csv.exists():
        return set()
    with output_csv.open(newline="", encoding="utf-8") as fp:
        return {row["arquivo"] for row in csv.DictReader(fp) if row.get("arquivo")}


def ensure_writer(output_csv: Path, resume: bool) -> tuple[Any, csv.DictWriter]:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    append = resume and output_csv.exists()
    fp = output_csv.open("a" if append else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fp, fieldnames=FEATURE_FIELDS)
    if not append:
        writer.writeheader()
    return fp, writer


def get_int(result: dict[str, Any], key: str) -> int:
    value = result.get(key, 0)
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def get_float(result: dict[str, Any], key: str) -> float:
    value = result.get(key, 0.0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def mean(values: list[int]) -> float:
    if not values:
        return 0.0
    return float(sum(values)) / float(len(values))


def zone_features(z: dict[int, int]) -> dict[str, Any]:
    values = [z[idx] for idx in range(1, 8)]
    nobre = [z[3], z[4], z[7]]
    dianteiro = [z[1], z[2]]
    barriga = [z[2], z[6], z[7]]
    coluna = [z[1], z[3], z[4]]
    michel_presence = [z[1], z[3], z[4], z[5], z[7]]
    z_std = float(np.std(np.asarray(values, dtype=np.float32)))
    return {
        "feat_z_media": round(mean(values), 4),
        "feat_z_min": min(values),
        "feat_z_max": max(values),
        "feat_z_range": max(values) - min(values),
        "feat_z_std": round(z_std, 4),
        "feat_z_count_ge_10": sum(1 for value in values if value >= 10),
        "feat_z_count_ge_25": sum(1 for value in values if value >= 25),
        "feat_z_count_ge_50": sum(1 for value in values if value >= 50),
        "feat_z_count_ge_75": sum(1 for value in values if value >= 75),
        "feat_z_nobre_media_z3_z4_z7": round(mean(nobre), 4),
        "feat_z_nobre_min_z3_z4_z7": min(nobre),
        "feat_z_nobre_max_z3_z4_z7": max(nobre),
        "feat_z_picanha_maminha_min_z4_z7": min(z[4], z[7]),
        "feat_z_dianteiro_media_z1_z2": round(mean(dianteiro), 4),
        "feat_z_barriga_media_z2_z6_z7": round(mean(barriga), 4),
        "feat_z_coluna_media_z1_z3_z4": round(mean(coluna), 4),
        "feat_z_coxao_z5": z[5],
        "feat_z_costelas_z6": z[6],
        "feat_z_uniformidade_100_menos_std": round(max(0.0, 100.0 - z_std), 4),
        "feat_z_amplitude_nobre_menos_dianteiro": round(mean(nobre) - mean(dianteiro), 4),
        "feat_z_min_presenca_michel_z1_z3_z4_z5_z7": min(michel_presence),
    }


def build_row(manifest_row: dict[str, str], result: dict[str, Any], tempo_total_ms: int, overlay_path: str = "", erro: str = "") -> dict[str, Any]:
    gordura_esquerda = get_int(result, "gordura_esquerda_int")
    gordura_direita = get_int(result, "gordura_direita_int")
    z = {idx: get_int(result, f"z{idx}_int") for idx in range(1, 8)}
    out: dict[str, Any] = {
        "sample_idx": manifest_row.get("sample_idx", ""),
        "arquivo": manifest_row.get("arquivo", ""),
        "banco": manifest_row.get("banco", ""),
        "dia": manifest_row.get("dia", ""),
        "classe_codigo": manifest_row.get("classe_codigo", ""),
        "classe_nome": manifest_row.get("classe_nome", ""),
        "classe_pasta_original": manifest_row.get("classe_pasta_original", ""),
        "tem_direcionamento": manifest_row.get("tem_direcionamento", ""),
        "orientacao_nome": manifest_row.get("orientacao_nome", ""),
        "duplicate_stem_count": manifest_row.get("duplicate_stem_count", ""),
        "triagem_sigla": result.get("triagem_sigla", ""),
        "triagem_int": get_int(result, "triagem_int"),
        "orientacao_sigla": result.get("orientacao_sigla", ""),
        "orientacao_int": get_int(result, "orientacao_int"),
        "gordura_total_int": get_int(result, "gordura_total_int"),
        "gordura_esquerda_int": gordura_esquerda,
        "gordura_direita_int": gordura_direita,
        "gordura_lado_abs_diff": abs(gordura_esquerda - gordura_direita),
        "gordura_lado_max": max(gordura_esquerda, gordura_direita),
        "gordura_lado_min": min(gordura_esquerda, gordura_direita),
        "tempo_total_ms": tempo_total_ms,
        "tempo_triagem_ms": get_int(result, "tempo_triagem_ms"),
        "tempo_segmentar_carcaca_ms": get_int(result, "tempo_segmentar_carcaca_ms"),
        "tempo_segmentar_gordura_ms": get_int(result, "tempo_segmentar_gordura_ms"),
        "tempo_metricas_ms": get_int(result, "tempo_metricas_ms"),
        "motivo_fluxo": result.get("motivo_fluxo", ""),
        "erro": erro,
        "overlay_path": overlay_path,
    }
    for idx in range(1, 8):
        out[f"z{idx}_int"] = z[idx]
    out.update(zone_features(z))
    return out


def save_overlay_if_needed(result: dict[str, Any], source_path: Path, overlay_dir: Path, index: int, save_every: int) -> str:
    if save_every <= 0 or index % save_every != 0:
        return ""
    frame = result.get("frame_audit")
    if frame is None:
        return ""
    overlay_dir.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(frame[..., ::-1].astype(np.uint8), mode="RGB")
    output_path = overlay_dir / f"{index:06d}_{source_path.stem}_s6_overlay.jpg"
    image.save(output_path, quality=90)
    return str(output_path)


def main() -> None:
    args = parse_args()
    manifest_rows = load_manifest(args.manifest)
    if args.max_images and args.max_images > 0:
        manifest_rows = manifest_rows[: args.max_images]

    done = load_done(args.output_csv) if args.resume else set()
    runtime = smoke.load_runtime_module()
    fp, writer = ensure_writer(args.output_csv, resume=args.resume)
    processed = 0
    skipped = 0
    try:
        for idx, manifest_row in enumerate(manifest_rows, start=1):
            arquivo = manifest_row.get("arquivo", "")
            if args.resume and arquivo in done:
                skipped += 1
                continue
            source_path = Path(arquivo)
            t0 = time.perf_counter()
            result: dict[str, Any] = {}
            erro = ""
            overlay_path = ""
            try:
                rgb = np.asarray(Image.open(source_path).convert("RGB"), dtype=np.uint8)
                frame_bgr = rgb[..., ::-1].copy()
                result = runtime.analisar_bgr_frame(source_path.name, frame_bgr)
                overlay_path = save_overlay_if_needed(result, source_path, args.overlay_dir, idx, args.save_overlay_every)
            except Exception as exc:  # noqa: BLE001 - CSV must preserve failures and continue.
                erro = f"{type(exc).__name__}: {exc}"
            tempo_total_ms = int(round((time.perf_counter() - t0) * 1000.0))
            writer.writerow(build_row(manifest_row, result, tempo_total_ms, overlay_path=overlay_path, erro=erro))
            fp.flush()
            processed += 1
            if processed % 25 == 0 or erro:
                print(f"processadas={processed} puladas={skipped} atual={source_path.name} erro={erro}")
    finally:
        fp.close()
    print(f"CSV: {args.output_csv}")
    print(f"processadas={processed} puladas={skipped}")


if __name__ == "__main__":
    main()
