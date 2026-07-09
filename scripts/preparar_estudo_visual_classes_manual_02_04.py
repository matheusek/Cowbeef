from __future__ import annotations

import csv
import math
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path("/Users/matheusknop/Downloads/Prima Foods")
LOT_DIR = ROOT / "resultados" / "runtime_manual_02_04_alt_carcaca_fullres_100max"
FEATURES_CSV = ROOT / "resultados" / "classificador_manual_02_04_fullres_100max" / "features_ce_cd.csv"
OUTPUT_DIR = ROOT / "resultados" / "estudo_visual_classes_manual_02_04_fullres_2026-04-14"
SAMPLES_PER_CLASS = 25
THUMB_WIDTH = 280
GRID_COLS = 5


CLASS_LABELS = {
    1: "01_ausente",
    2: "02_escassa",
    3: "03_escassa_mais",
    4: "04_mediana",
    5: "05_uniforme",
}


@dataclass
class Sample:
    arquivo: str
    classe_manual_num: int
    classe_pred_regra_num: int
    triagem_sigla: str
    score_gordura: float
    desvio_roi: float
    assimetria_lateral: float
    gordura_total_int: float
    roi_1_norm: float
    roi_2_norm: float
    roi_3_norm: float
    roi_4_norm: float
    arquivo_audit: str
    caminho_original: str


def load_runtime_rows() -> dict[str, dict[str, str]]:
    path = LOT_DIR / "resultado_lote.csv"
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {row["arquivo"]: row for row in rows}


def index_audit_paths() -> dict[str, Path]:
    audit_dir = LOT_DIR / "audits_runtime"
    return {path.name: path for path in audit_dir.rglob("*.png")}


def load_samples(runtime_rows: dict[str, dict[str, str]]) -> dict[int, list[Sample]]:
    samples_by_class: dict[int, list[Sample]] = defaultdict(list)
    with FEATURES_CSV.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            classe = int(row["classe_manual_num"])
            runtime_row = runtime_rows.get(row["arquivo"])
            if runtime_row is None:
                continue
            samples_by_class[classe].append(
                Sample(
                    arquivo=row["arquivo"],
                    classe_manual_num=classe,
                    classe_pred_regra_num=int(row["classe_pred_regra_num"]),
                    triagem_sigla=row["triagem_sigla"],
                    score_gordura=float(row["score_gordura"]),
                    desvio_roi=float(row["desvio_roi"]),
                    assimetria_lateral=float(row["assimetria_lateral"]),
                    gordura_total_int=float(row["gordura_total_int"]),
                    roi_1_norm=float(row["roi_1_norm"]),
                    roi_2_norm=float(row["roi_2_norm"]),
                    roi_3_norm=float(row["roi_3_norm"]),
                    roi_4_norm=float(row["roi_4_norm"]),
                    arquivo_audit=runtime_row["arquivo_audit"],
                    caminho_original=runtime_row["caminho"],
                )
            )
    return samples_by_class


def evenly_spaced_indices(total: int, wanted: int) -> list[int]:
    if total <= wanted:
        return list(range(total))
    if wanted <= 1:
        return [total // 2]
    indices = []
    for i in range(wanted):
        idx = round(i * (total - 1) / (wanted - 1))
        if not indices or idx != indices[-1]:
            indices.append(idx)
    return indices


def select_samples(samples: list[Sample]) -> list[Sample]:
    ordered = sorted(
        samples,
        key=lambda s: (
            s.score_gordura,
            s.desvio_roi,
            s.assimetria_lateral,
            s.arquivo,
        ),
    )
    return [ordered[idx] for idx in evenly_spaced_indices(len(ordered), SAMPLES_PER_CLASS)]


def ensure_clean_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_contact_sheet(samples: list[Sample], class_dir: Path, audit_index: dict[str, Path]) -> None:
    thumbs: list[Image.Image] = []
    labels: list[str] = []
    for sample in samples:
        audit_path = audit_index[sample.arquivo_audit]
        with Image.open(audit_path) as img:
            img = img.convert("RGB")
            scale = THUMB_WIDTH / img.width
            resized = img.resize((THUMB_WIDTH, max(1, int(img.height * scale))), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (resized.width, resized.height + 48), (18, 18, 18))
        canvas.paste(resized, (0, 0))
        draw = ImageDraw.Draw(canvas)
        label1 = f"{sample.arquivo[:23]} {sample.triagem_sigla}"
        label2 = f"score={sample.score_gordura:.1f} desvio={sample.desvio_roi:.1f}"
        label3 = f"R12={sample.roi_1_norm + sample.roi_2_norm:.1f} R34={sample.roi_3_norm + sample.roi_4_norm:.1f}"
        draw.text((8, resized.height + 4), label1, fill=(240, 240, 240))
        draw.text((8, resized.height + 18), label2, fill=(200, 200, 200))
        draw.text((8, resized.height + 32), label3, fill=(200, 200, 200))
        thumbs.append(canvas)
        labels.append(sample.arquivo)
    rows = math.ceil(len(thumbs) / GRID_COLS)
    tile_w = max(img.width for img in thumbs)
    tile_h = max(img.height for img in thumbs)
    sheet = Image.new("RGB", (GRID_COLS * tile_w, rows * tile_h), (8, 8, 8))
    for idx, thumb in enumerate(thumbs):
        x = (idx % GRID_COLS) * tile_w
        y = (idx // GRID_COLS) * tile_h
        sheet.paste(thumb, (x, y))
    sheet.save(class_dir / "prancha_audits.png", quality=95)


def copy_audits(samples: list[Sample], class_dir: Path, audit_index: dict[str, Path]) -> None:
    audits_dir = class_dir / "audits_selecionados"
    ensure_clean_dir(audits_dir)
    for rank, sample in enumerate(samples, start=1):
        src = audit_index[sample.arquivo_audit]
        dst_name = (
            f"{rank:02d}__score_{sample.score_gordura:05.1f}"
            f"__desvio_{sample.desvio_roi:05.1f}"
            f"__assim_{sample.assimetria_lateral:05.1f}"
            f"__{sample.arquivo_audit}"
        )
        shutil.copy2(src, audits_dir / dst_name)


def save_class_csv(samples: list[Sample], class_dir: Path) -> None:
    path = class_dir / "amostras_selecionadas.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "arquivo",
                "classe_manual_num",
                "triagem_sigla",
                "classe_pred_regra_num",
                "gordura_total_int",
                "score_gordura",
                "desvio_roi",
                "assimetria_lateral",
                "roi_1_norm",
                "roi_2_norm",
                "roi_3_norm",
                "roi_4_norm",
                "arquivo_audit",
                "caminho_original",
            ]
        )
        for s in samples:
            writer.writerow(
                [
                    s.arquivo,
                    s.classe_manual_num,
                    s.triagem_sigla,
                    s.classe_pred_regra_num,
                    f"{s.gordura_total_int:.2f}",
                    f"{s.score_gordura:.2f}",
                    f"{s.desvio_roi:.2f}",
                    f"{s.assimetria_lateral:.2f}",
                    f"{s.roi_1_norm:.2f}",
                    f"{s.roi_2_norm:.2f}",
                    f"{s.roi_3_norm:.2f}",
                    f"{s.roi_4_norm:.2f}",
                    s.arquivo_audit,
                    s.caminho_original,
                ]
            )


def save_summary(samples_by_class: dict[int, list[Sample]]) -> None:
    path = OUTPUT_DIR / "resumo_classes.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "classe_manual_num",
                "classe_label",
                "count_total",
                "count_selecionado",
                "gordura_total_mean",
                "score_gordura_mean",
                "desvio_roi_mean",
                "assimetria_lateral_mean",
                "r12_share_mean",
                "r34_share_mean",
            ]
        )
        for classe in sorted(samples_by_class):
            rows = samples_by_class[classe]
            r12 = []
            r34 = []
            for s in rows:
                total = s.roi_1_norm + s.roi_2_norm + s.roi_3_norm + s.roi_4_norm
                total = total or 1.0
                r12.append((s.roi_1_norm + s.roi_2_norm) / total)
                r34.append((s.roi_3_norm + s.roi_4_norm) / total)
            writer.writerow(
                [
                    classe,
                    CLASS_LABELS.get(classe, str(classe)),
                    len(rows),
                    min(len(rows), SAMPLES_PER_CLASS),
                    f"{sum(s.gordura_total_int for s in rows) / len(rows):.2f}",
                    f"{sum(s.score_gordura for s in rows) / len(rows):.2f}",
                    f"{sum(s.desvio_roi for s in rows) / len(rows):.2f}",
                    f"{sum(s.assimetria_lateral for s in rows) / len(rows):.2f}",
                    f"{sum(r12) / len(r12):.4f}",
                    f"{sum(r34) / len(r34):.4f}",
                ]
            )


def save_readme() -> None:
    text = """Estudo visual por classe manual `01..05` usando o audit do sistema.

Origem:
- lote fullres: `resultados/runtime_manual_02_04_alt_carcaca_fullres_100max`
- features: `resultados/classificador_manual_02_04_fullres_100max/features_ce_cd.csv`

O que tem aqui:
- uma pasta por classe manual
- `prancha_audits.png` com 25 amostras espalhadas ao longo do score
- `audits_selecionados/` com os mesmos audits em tamanho original
- `amostras_selecionadas.csv` com score, desvio, assimetria e ROIs normalizadas
- `resumo_classes.csv` com médias por classe

Leitura sugerida:
1. abrir `01` e `05` para entender os extremos visuais
2. depois comparar `02`, `03` e `04`
3. observar menos o total bruto e mais:
   - cobertura em `ROI 1+2` versus `ROI 3+4`
   - uniformidade entre ROIs
   - presença de gordura mais espalhada ou mais concentrada
"""
    (OUTPUT_DIR / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    ensure_clean_dir(OUTPUT_DIR)
    runtime_rows = load_runtime_rows()
    audit_index = index_audit_paths()
    samples_by_class = load_samples(runtime_rows)
    save_summary(samples_by_class)
    save_readme()
    for classe, rows in sorted(samples_by_class.items()):
        class_dir = OUTPUT_DIR / f"{classe:02d}_{CLASS_LABELS.get(classe, 'classe')}"
        ensure_clean_dir(class_dir)
        selected = select_samples(rows)
        copy_audits(selected, class_dir, audit_index)
        save_class_csv(selected, class_dir)
        save_contact_sheet(selected, class_dir, audit_index)


if __name__ == "__main__":
    main()
