from __future__ import annotations

import csv
import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = ROOT / "scripts" / "testar_percentual_gordura.py"
DEFAULT_INPUT_DIR = ROOT / "banco de dados" / "rotulacao_manual_orientacao_15_2026-03-17"
DEFAULT_OUTPUT_DIR = ROOT / "resultados_debug_carcaca_rotulacao_2026-03-25" / "auditoria_rotulos_orientacao_db"


def load_base_module():
    spec = importlib.util.spec_from_file_location("prima_auditoria_base", BASE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BASE = load_base_module()


def parse_manual_label(path: Path) -> str | None:
    name = path.name.upper()
    if name.endswith("_CE.JPG") or "(CE)" in name:
        return "CE"
    if name.endswith("_CD.JPG") or "(CD)" in name:
        return "CD"
    if name.endswith("_CV.JPG") or "CARCACA_VIRADA" in name:
        return "CV"
    return None


def score_side(features) -> float:
    return (
        (BASE.ORIENTACAO_SIDE_LOW_ASYM_WEIGHT * features.low_asym)
        - (BASE.ORIENTACAO_SIDE_TIP_SHIFT_WEIGHT * features.tip_shift)
        + (BASE.ORIENTACAO_SIDE_MEAN_ASYM_WEIGHT * features.mean_asym)
    )


def score_cv(features) -> tuple[bool, float]:
    width_margin = BASE.ORIENTACAO_CV_WIDTH_MAX - features.median_width_norm
    tex_margin = features.horiz_texture - BASE.ORIENTACAO_CV_TEXTURE_MIN
    white_margin = BASE.ORIENTACAO_CV_WHITE_BONE_MAX - features.white_bone_ratio
    passed = width_margin >= 0.0 and tex_margin >= 0.0 and white_margin >= 0.0
    return passed, min(width_margin, tex_margin, white_margin)


def orientacao_sigla(display_label: str) -> str:
    return BASE.ORIENTACAO_DISPLAY_TO_SIGLA.get(display_label, "CV")


def audit_image(path: Path) -> dict[str, object]:
    manual = parse_manual_label(path)
    if manual is None:
        raise ValueError(f"Rotulo manual nao identificado em {path.name}")

    rgb, ycbcr, _ = BASE.carregar_arrays(path)
    y, cb, cr = [ycbcr[..., idx] for idx in range(3)]
    carcaca = BASE.segmentar_carcaca_grabcut_crop(rgb, y, cb, cr)
    center_x, valid_rows = BASE.calcular_linha_central(carcaca)
    features, *_ = BASE.extrair_features_orientacao(carcaca, center_x, y, cb, cr)
    orientacao = BASE.calcular_orientacao_carcaca(carcaca, center_x, y, cb, cr)
    predicted = orientacao_sigla(orientacao.orientacao)
    cv_pass, cv_margin = score_cv(features)
    side_margin = abs(score_side(features))
    mismatched = predicted != manual

    severity = "ok"
    if mismatched:
        if manual == "CV" or predicted == "CV":
            severity = "alta"
        elif side_margin >= 0.45:
            severity = "alta"
        elif side_margin >= 0.20:
            severity = "media"
        else:
            severity = "baixa"

    return {
        "arquivo": path.name,
        "caminho": str(path.relative_to(ROOT)),
        "manual": manual,
        "previsto": predicted,
        "divergente": int(mismatched),
        "severidade": severity,
        "orientacao_label": orientacao.orientacao,
        "orientacao_score": float(orientacao.score),
        "side_margin": float(side_margin),
        "cv_pass": int(cv_pass),
        "cv_margin": float(cv_margin),
        "median_width_norm": float(features.median_width_norm),
        "horiz_texture": float(features.horiz_texture),
        "white_bone_ratio": float(features.white_bone_ratio),
        "low_asym": float(features.low_asym),
        "mean_asym": float(features.mean_asym),
        "tip_shift": float(features.tip_shift),
        "carcaca_mask": carcaca,
        "rgb": rgb,
        "center_x": center_x,
        "valid_rows": valid_rows,
        "y": y,
        "cb": cb,
        "cr": cr,
    }


def save_overlay(item: dict[str, object], out_dir: Path) -> None:
    rgb = item["rgb"]
    carcaca = item["carcaca_mask"]
    center_x = item["center_x"]
    valid_rows = item["valid_rows"]
    y = item["y"]
    cb = item["cb"]
    cr = item["cr"]

    gordura = BASE.segmentar_gordura(rgb, y, cb, cr, carcaca)
    carcaca_esquerda, carcaca_direita = BASE.dividir_lados(carcaca, center_x)
    gordura_esquerda = gordura & carcaca_esquerda
    gordura_direita = gordura & carcaca_direita
    _, _, esquerda_pct, esquerda_int = BASE.calcular_percentual_regiao(carcaca_esquerda, gordura_esquerda)
    _, _, direita_pct, direita_int = BASE.calcular_percentual_regiao(carcaca_direita, gordura_direita)
    roi_resultados = BASE.calcular_resultados_rois(
        carcaca,
        gordura,
        carcaca_esquerda,
        carcaca_direita,
        gordura_esquerda,
        gordura_direita,
    )
    orientacao = BASE.ResultadoOrientacao(
        orientacao=BASE.label_orientacao_para_painel(item["previsto"]),
        score=float(item["orientacao_score"]),
        esquerda_ref_px=0.0,
        direita_ref_px=0.0,
        esquerda_inf_px=0.0,
        direita_inf_px=0.0,
    )
    overlay = BASE.montar_overlay(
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
    stem = Path(str(item["arquivo"])).stem
    target = out_dir / f"{stem}__manual-{item['manual']}__prev-{item['previsto']}__{item['severidade']}.png"
    overlay.save(target, quality=95)


def main() -> None:
    output_dir = DEFAULT_OUTPUT_DIR
    review_dir = output_dir / "suspeitos_overlays"
    output_dir.mkdir(parents=True, exist_ok=True)
    review_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(DEFAULT_INPUT_DIR.rglob("*.jpg"))
    audited: list[dict[str, object]] = []
    summary = Counter()
    for path in image_paths:
        manual = parse_manual_label(path)
        if manual is None:
            continue
        item = audit_image(path)
        audited.append(item)
        summary[(item["manual"], item["previsto"])] += 1
        if item["divergente"]:
            save_overlay(item, review_dir)

    csv_path = output_dir / "auditoria.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "arquivo",
                "caminho",
                "manual",
                "previsto",
                "divergente",
                "severidade",
                "orientacao_label",
                "orientacao_score",
                "side_margin",
                "cv_pass",
                "cv_margin",
                "median_width_norm",
                "horiz_texture",
                "white_bone_ratio",
                "low_asym",
                "mean_asym",
                "tip_shift",
            ]
        )
        for item in sorted(audited, key=lambda row: (row["divergente"] == 0, row["severidade"], row["arquivo"])):
            writer.writerow(
                [
                    item["arquivo"],
                    item["caminho"],
                    item["manual"],
                    item["previsto"],
                    item["divergente"],
                    item["severidade"],
                    item["orientacao_label"],
                    f"{float(item['orientacao_score']):.6f}",
                    f"{float(item['side_margin']):.6f}",
                    item["cv_pass"],
                    f"{float(item['cv_margin']):.6f}",
                    f"{float(item['median_width_norm']):.6f}",
                    f"{float(item['horiz_texture']):.6f}",
                    f"{float(item['white_bone_ratio']):.6f}",
                    f"{float(item['low_asym']):.6f}",
                    f"{float(item['mean_asym']):.6f}",
                    f"{float(item['tip_shift']):.6f}",
                ]
            )

    readme_lines = [
        "Auditoria automatica dos rotulos de orientacao no banco de dados.",
        "",
        "Metodo:",
        "- segmentacao por `grabcut_crop` puro",
        "- orientacao prevista pelas heuristicas atuais de `CE/CD/CV`",
        "- divergencia entre rotulo manual e previsao marcada como suspeita, nao como erro confirmado",
        "",
        "Resumo de contagem:",
    ]
    for manual in ("CE", "CD", "CV"):
        parts = []
        for predicted in ("CE", "CD", "CV"):
            parts.append(f"{manual}->{predicted}:{summary[(manual, predicted)]}")
        readme_lines.append("- " + " | ".join(parts))
    readme_lines.extend(
        [
            "",
            "Arquivos:",
            "- `auditoria.csv`: lista completa com features e divergencias",
            "- `suspeitos_overlays/`: overlays apenas dos casos divergentes",
        ]
    )
    (output_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
