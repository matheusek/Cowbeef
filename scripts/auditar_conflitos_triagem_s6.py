from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "resultados/preparacao_treino_gordura_s6_2026-06-23/manifest_amostra_treino_gordura_s6_v1.csv"
DEFAULT_OUTPUT_DIR = ROOT / "resultados/auditoria_conflitos_triagem_s6_2026-06-24"

sys.path.insert(0, str((ROOT / "scripts").resolve()))
import validar_runtime_s6_zonas_orange_smoke as smoke  # noqa: E402


FIELDNAMES = [
    "sample_idx",
    "arquivo",
    "banco",
    "dia",
    "classe_codigo",
    "classe_nome",
    "orientacao_nome",
    "triagem_raw",
    "triagem_final",
    "score_ce",
    "score_cd",
    "score_cv",
    "score_sc",
    "area_visual",
    "area_threshold",
    "guard_changed",
    "guard_motivo",
    "motivo_fluxo",
    "tempo_ms",
    "erro",
    "overlay_path",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--save-overlays", action="store_true")
    parser.add_argument("--save-all-overlays", action="store_true")
    return parser.parse_args()


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def save_overlay(result: dict[str, Any], source_path: Path, overlay_dir: Path, idx: int) -> str:
    frame = result.get("frame_audit")
    if frame is None:
        return ""
    overlay_dir.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(frame[..., ::-1].astype(np.uint8), mode="RGB")
    output = overlay_dir / f"{idx:06d}_{source_path.stem}_triagem.jpg"
    image.save(output, quality=90)
    return str(output)


def make_contact_sheet(rows: list[dict[str, Any]], output_path: Path) -> None:
    items = [(row, Path(str(row["overlay_path"]))) for row in rows if row.get("overlay_path") and Path(str(row["overlay_path"])).exists()]
    if not items:
        return
    thumb_w, thumb_h = 260, 390
    label_h = 64
    cols = 4
    sheet = Image.new("RGB", (cols * thumb_w, ((len(items) + cols - 1) // cols) * (thumb_h + label_h)), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    for i, (row, path) in enumerate(items):
        image = Image.open(path).convert("RGB")
        image.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        x = (i % cols) * thumb_w + (thumb_w - image.width) // 2
        y = (i // cols) * (thumb_h + label_h)
        sheet.paste(image, (x, y))
        tx = (i % cols) * thumb_w + 6
        ty = y + thumb_h + 6
        draw.text((tx, ty), f"{row['classe_nome']} | nome {row['orientacao_nome']} -> {row['triagem_final']}", fill=(245, 245, 245))
        draw.text((tx, ty + 18), f"CE {row['score_ce']} CD {row['score_cd']} CV {row['score_cv']}", fill=(180, 220, 255))
        draw.text((tx, ty + 36), Path(str(row["arquivo"])).name[:38], fill=(180, 180, 180))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=92)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = output_dir / "overlays_conflitos"

    rows = load_manifest(args.manifest)
    if args.max_images > 0:
        rows = rows[: args.max_images]

    runtime = smoke.load_runtime_module()
    model = runtime.load_triagem_model()
    audit_rows: list[dict[str, Any]] = []
    conflict_rows: list[dict[str, Any]] = []

    for idx, manifest_row in enumerate(rows, start=1):
        source_path = Path(manifest_row["arquivo"])
        orientacao_nome = str(manifest_row.get("orientacao_nome", "")).upper()
        t0 = time.perf_counter()
        erro = ""
        result: dict[str, Any] = {}
        raw = ""
        final = ""
        score_map: dict[str, float] = {}
        area = 0.0
        threshold = 0.0
        guard_debug: dict[str, Any] = {}
        try:
            rgb = np.asarray(Image.open(source_path).convert("RGB"), dtype=np.uint8)
            raw, scores = runtime.predict_triagem_model(model, rgb)
            score_map = runtime.triagem_scores_por_classe(model, scores)
            final, guard_debug = runtime.aplicar_guardas_triagem(raw, scores, model, rgb)
            area, threshold = runtime.estimar_area_visual_triagem(rgb)
            if args.save_all_overlays:
                result = runtime.analisar_bgr_frame(source_path.name, rgb[..., ::-1].copy())
        except Exception as exc:  # noqa: BLE001
            erro = f"{type(exc).__name__}: {exc}"
        tempo_ms = int(round((time.perf_counter() - t0) * 1000.0))
        is_conflict = orientacao_nome in {"CE", "CD"} and final in {"CV", "SC"}
        overlay_path = ""
        if args.save_overlays and is_conflict and not result and not erro:
            try:
                rgb = np.asarray(Image.open(source_path).convert("RGB"), dtype=np.uint8)
                result = runtime.analisar_bgr_frame(source_path.name, rgb[..., ::-1].copy())
            except Exception as exc:  # noqa: BLE001
                erro = f"{type(exc).__name__}: {exc}"
        if (args.save_all_overlays or (args.save_overlays and is_conflict)) and result:
            overlay_path = save_overlay(result, source_path, overlay_dir, idx)
        audit = {
            "sample_idx": manifest_row.get("sample_idx", idx),
            "arquivo": str(source_path),
            "banco": manifest_row.get("banco", ""),
            "dia": manifest_row.get("dia", ""),
            "classe_codigo": manifest_row.get("classe_codigo", ""),
            "classe_nome": manifest_row.get("classe_nome", ""),
            "orientacao_nome": orientacao_nome,
            "triagem_raw": raw,
            "triagem_final": final,
            "score_ce": round(score_map.get("CE", 0.0), 3),
            "score_cd": round(score_map.get("CD", 0.0), 3),
            "score_cv": round(score_map.get("CV", 0.0), 3),
            "score_sc": round(score_map.get("SC", 0.0), 3),
            "area_visual": round(area, 6),
            "area_threshold": round(threshold, 6),
            "guard_changed": int(bool(guard_debug.get("changed", False))),
            "guard_motivo": guard_debug.get("motivo", ""),
            "motivo_fluxo": result.get("motivo_fluxo", ""),
            "tempo_ms": tempo_ms,
            "erro": erro,
            "overlay_path": overlay_path,
        }
        audit_rows.append(audit)
        if is_conflict:
            conflict_rows.append(audit)
        if idx % 50 == 0 or is_conflict or erro:
            print(f"{idx}/{len(rows)} conflitos={len(conflict_rows)} arquivo={source_path.name} nome={orientacao_nome} triagem={final} erro={erro}")

    audit_csv = output_dir / "auditoria_triagem_s6.csv"
    conflicts_csv = output_dir / "conflitos_nome_cecd_triagem_cvsc.csv"
    with audit_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(audit_rows)
    with conflicts_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(conflict_rows)

    summary_path = output_dir / "resumo_auditoria_triagem_s6.txt"
    with summary_path.open("w", encoding="utf-8") as fp:
        fp.write(f"manifest={args.manifest}\n")
        fp.write(f"total={len(audit_rows)}\n")
        fp.write(f"conflitos_nome_cecd_triagem_cvsc={len(conflict_rows)}\n")
        fp.write(f"triagem_final={dict(Counter(row['triagem_final'] for row in audit_rows))}\n")
        fp.write(f"orientacao_nome={dict(Counter(row['orientacao_nome'] for row in audit_rows))}\n")
        fp.write(f"conflitos_por_classe={dict(Counter(row['classe_nome'] for row in conflict_rows))}\n")
        fp.write(f"conflitos_por_banco={dict(Counter(row['banco'] for row in conflict_rows))}\n")

    make_contact_sheet(conflict_rows, output_dir / "prancha_conflitos_triagem.jpg")

    print(f"auditoria={audit_csv}")
    print(f"conflitos={conflicts_csv}")
    print(f"resumo={summary_path}")
    print(f"total={len(audit_rows)} conflitos={len(conflict_rows)}")


if __name__ == "__main__":
    main()
