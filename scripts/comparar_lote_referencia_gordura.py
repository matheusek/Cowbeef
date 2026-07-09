from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import random
import sys
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import scripts.testar_percentual_gordura as offline


DEFAULT_REFERENCE_CSV = Path("resultados/inspecao_20_random_cecd_2026-06-22/features_zonas_dinamicas.csv")
DEFAULT_REFERENCE_OVERLAY_DIR = Path("resultados/inspecao_20_random_cecd_2026-06-22/overlays")
DEFAULT_OUTPUT_DIR = Path("resultados/comparacao_lote_referencia_gordura")


@dataclass(frozen=True)
class ReferenceItem:
    arquivo: Path
    overlay_ref: Path
    gordura_pct_ref: float
    carcaca_px_ref: int
    gordura_px_ref: int
    triagem_sigla: str


def resolve_reference_overlay(reference_overlay_dir: Path, arquivo: Path) -> Path:
    candidates = [
        reference_overlay_dir / f"{arquivo.stem}_zonas_dinamicas_gordura.jpg",
        reference_overlay_dir / f"{arquivo.stem}_zonas_dinamicas_gordura.png",
        reference_overlay_dir / f"{arquivo.stem}__overlay_gordura.jpg",
        reference_overlay_dir / f"{arquivo.stem}__overlay_gordura.png",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compara um lote atual contra um baseline de referencia salvo em CSV.")
    parser.add_argument("--reference-csv", type=Path, default=DEFAULT_REFERENCE_CSV)
    parser.add_argument("--reference-overlay-dir", type=Path, default=DEFAULT_REFERENCE_OVERLAY_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=0, help="0 usa todo o lote de referencia")
    parser.add_argument("--seed", type=int, default=20260622)
    parser.add_argument(
        "--carcaca-metodo",
        choices=("heuristica", "grabcut", "grabcut_crop", "grabcut_crop_refino_leve", "grabcut_crop_area_min", "grabcut_crop_bottom_clamp", "grabcut_crop_mid_lateral_clamp", "grabcut_crop_strip_cut", "grabcut_crop_bgmodel_silhueta", "grabcut_crop_bgmodel_grabcut_fullres", "grabcut_crop_roi_join", "grabcut_crop_dualpass", "grabcut_crop_top_bottom_refino"),
        default="grabcut_crop",
    )
    parser.add_argument("--gordura-metodo", choices=("runtime", "relative_warm"), default="relative_warm")
    parser.add_argument("--top-diffs", type=int, default=8, help="Quantidade de comparativos lado a lado a salvar")
    return parser.parse_args()


def load_reference_items(reference_csv: Path, reference_overlay_dir: Path) -> list[ReferenceItem]:
    rows: list[ReferenceItem] = []
    with reference_csv.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            arquivo = Path(row["arquivo"])
            rows.append(
                ReferenceItem(
                    arquivo=arquivo,
                    overlay_ref=resolve_reference_overlay(reference_overlay_dir, arquivo),
                    gordura_pct_ref=float(row["gordura_pct"]),
                    carcaca_px_ref=int(float(row["carcaca_px"])),
                    gordura_px_ref=int(float(row["gordura_px"])),
                    triagem_sigla=str(row.get("triagem_sigla", "")),
                )
            )
    return rows


def sample_items(items: list[ReferenceItem], limit: int, seed: int) -> list[ReferenceItem]:
    if limit <= 0 or limit >= len(items):
        return items
    rng = random.Random(seed)
    return sorted(rng.sample(items, limit), key=lambda item: item.arquivo.name)


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def save_candidate_overlay(output_path: Path, result: dict) -> None:
    frame_bgr = result["frame_stream"]
    overlay = Image.fromarray(frame_bgr[..., ::-1].astype(np.uint8), mode="RGB")
    overlay.save(output_path, quality=95)


def make_pair_panel(reference_path: Path, candidate_path: Path, label_left: str, label_right: str, out_path: Path) -> None:
    left = Image.open(reference_path).convert("RGB")
    right = Image.open(candidate_path).convert("RGB")
    width = left.width + right.width
    height = max(left.height, right.height) + 34
    panel = Image.new("RGB", (width, height), (18, 18, 18))
    panel.paste(left, (0, 34))
    panel.paste(right, (left.width, 34))
    draw = ImageDraw.Draw(panel)
    draw.text((12, 10), label_left, fill=(240, 240, 240))
    draw.text((left.width + 12, 10), label_right, fill=(240, 240, 240))
    panel.save(out_path, quality=95)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    candidate_overlay_dir = output_dir / "candidate_overlays"
    pair_dir = output_dir / "pairs"
    candidate_overlay_dir.mkdir(parents=True, exist_ok=True)
    pair_dir.mkdir(parents=True, exist_ok=True)

    ref_items = load_reference_items(args.reference_csv, args.reference_overlay_dir)
    ref_items = sample_items(ref_items, args.limit, args.seed)

    rows: list[dict] = []
    diffs: list[dict] = []
    per_image_abs_delta: list[float] = []

    for item in ref_items:
        if not item.arquivo.exists():
            continue
        rgb = load_rgb(item.arquivo)
        rgb_f = rgb.astype(np.float32)
        ycbcr = np.asarray(Image.fromarray(rgb, mode="RGB").convert("YCbCr"), dtype=np.float32)
        y, cb, cr = [ycbcr[..., idx] for idx in range(3)]
        carcaca = offline.segmentar_carcaca(rgb_f, y, cb, cr)
        gordura = offline.segmentar_gordura(rgb_f, y, cb, cr, carcaca)
        center_x, valid_rows = offline.calcular_linha_central(carcaca)
        carcaca_esquerda, carcaca_direita = offline.dividir_lados(carcaca, center_x)
        orientacao = offline.calcular_orientacao_carcaca(carcaca, center_x, y, cb, cr)
        gordura_esquerda = gordura & carcaca_esquerda
        gordura_direita = gordura & carcaca_direita
        _, _, esquerda_pct, esquerda_int = offline.calcular_percentual_regiao(carcaca_esquerda, gordura_esquerda)
        _, _, direita_pct, direita_int = offline.calcular_percentual_regiao(carcaca_direita, gordura_direita)
        roi_resultados = offline.calcular_resultados_rois(
            carcaca,
            gordura,
            carcaca_esquerda,
            carcaca_direita,
            gordura_esquerda,
            gordura_direita,
        )
        gordura_total_int = offline.clamp_modbus_int((float(gordura.sum()) / float(max(int(carcaca.sum()), 1))) * 100.0)
        orientacao_sigla = offline.ORIENTACAO_DISPLAY_TO_SIGLA.get(orientacao.orientacao, "CV")
        orientacao_int = offline.ORIENTACAO_SIGLA_TO_INT.get(orientacao_sigla, 3)
        classificacao = offline.classificar_carcaca_por_percentuais(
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
        overlay = offline.montar_overlay(
            rgb_f,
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
        result = {
            "frame_stream": offline.pil_rgb_to_bgr_array(overlay),
        }

        cand_overlay = candidate_overlay_dir / f"{item.arquivo.stem}__overlay_gordura.png"
        save_candidate_overlay(cand_overlay, result)

        carcaca_px_cand = int(carcaca.sum())
        gordura_px_cand = int(gordura.sum())
        gordura_pct_cand = (float(gordura_px_cand) / float(max(carcaca_px_cand, 1))) * 100.0
        delta_gordura_pct = gordura_pct_cand - item.gordura_pct_ref
        delta_abs = abs(delta_gordura_pct)
        per_image_abs_delta.append(delta_abs)
        rows.append(
            {
                "arquivo": item.arquivo.as_posix(),
                "triagem_sigla_ref": item.triagem_sigla,
                "triagem_sigla_cand": orientacao_sigla,
                "carcaca_px_ref": item.carcaca_px_ref,
                "carcaca_px_cand": carcaca_px_cand,
                "gordura_px_ref": item.gordura_px_ref,
                "gordura_px_cand": gordura_px_cand,
                "gordura_pct_ref": f"{item.gordura_pct_ref:.4f}",
                "gordura_pct_cand": f"{gordura_pct_cand:.4f}",
                "delta_gordura_pct": f"{delta_gordura_pct:.4f}",
                "delta_abs_gordura_pct": f"{delta_abs:.4f}",
                "overlay_ref": item.overlay_ref.as_posix(),
                "overlay_cand": cand_overlay.as_posix(),
            }
        )
        diffs.append(rows[-1])

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "comparacao_por_imagem.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()) if rows else ["arquivo"])
        writer.writeheader()
        writer.writerows(rows)

    sorted_diffs = sorted(diffs, key=lambda row: float(row["delta_abs_gordura_pct"]), reverse=True)
    top_diffs = sorted_diffs[: max(1, args.top_diffs)]
    for idx, row in enumerate(top_diffs, start=1):
        make_pair_panel(
            Path(row["overlay_ref"]),
            Path(row["overlay_cand"]),
            f"REF {Path(row['overlay_ref']).name} | gordura={row['gordura_pct_ref']}%",
            f"CAND {Path(row['overlay_cand']).name} | gordura={row['gordura_pct_cand']}% | delta={row['delta_gordura_pct']}%",
            pair_dir / f"{idx:02d}_{Path(row['arquivo']).stem}__pair.png",
        )

    with (output_dir / "README.md").open("w", encoding="utf-8") as fp:
        fp.write("# Comparacao de lote de referencia\n\n")
        fp.write(f"- Referencia: `{args.reference_csv}`\n")
        fp.write(f"- Saida: `{output_dir}`\n")
        fp.write(f"- Imagens processadas: `{len(rows)}`\n")
        fp.write(f"- Media do delta absoluto de gordura_pct: `{mean(per_image_abs_delta) if per_image_abs_delta else 0.0:.4f}`\n")
        fp.write(f"- Maior delta absoluto: `{max(per_image_abs_delta) if per_image_abs_delta else 0.0:.4f}`\n")
        fp.write(f"- Carcaca: `{args.carcaca_metodo}`\n")
        fp.write(f"- Gordura: `{args.gordura_metodo}`\n")
        fp.write("\n## Arquivos gerados\n")
        fp.write("- `comparacao_por_imagem.csv`\n")
        fp.write("- `candidate_overlays/`\n")
        fp.write("- `pairs/`\n")


if __name__ == "__main__":
    main()
