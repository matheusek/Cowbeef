from __future__ import annotations

import argparse
import csv
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import statistics
import sys
import textwrap
import time
import types

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "resultados" / "estudo_bancos_frigorifico_2026-04-28"
DEFAULT_ROOTS = [
    ROOT / "banco de dados" / "31-03 - OK" / "Direcionamento da Classificação",
    ROOT / "banco de dados" / "01-04 - OK" / "Direcionamento da Classificação",
    ROOT / "banco de dados" / "02-04-avaliados" / "02-04 - OK" / "Direcionamento da Classificação",
    ROOT / "banco de dados" / "Amostras 26-03-2026" / "21-04 - OK",
]

CLASS_MAP = {
    "01- Ausente": (1, "Ausente"),
    "02- Escassa": (2, "Escassa"),
    "03- Escassa Mais": (3, "Escassa Mais"),
    "04- Mediana": (4, "Mediana"),
    "05- Uniforme": (5, "Uniforme"),
    "06- Excessiva": (6, "Excessiva"),
    "07- Não Identificada": (7, "Nao Identificada"),
    "08- Sem Classificação": (8, "Sem Classificacao"),
}

CLASS_NUM_TO_DIR = {value[0]: key for key, value in CLASS_MAP.items()}
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


@dataclass(frozen=True)
class SampleChoice:
    path_real: str
    reason: str


def ensure_runtime_stubs() -> None:
    if "edge" not in sys.modules:
        edge = types.ModuleType("edge")

        class _Dummy:
            def __init__(self, *args, **kwargs):
                pass

            @staticmethod
            def get(*args, **kwargs):
                return None

            @staticmethod
            def set(*args, **kwargs):
                return None

            def __call__(self, *args, **kwargs):
                return None

        edge.ImageInputStream = _Dummy
        edge.ImageOutputStream = _Dummy
        edge.VarHandler = _Dummy
        sys.modules["edge"] = edge

    if "edge.utils" not in sys.modules:
        edge_utils = types.ModuleType("edge.utils")

        def get_path(*parts):
            return str(Path(*parts))

        edge_utils.get_path = get_path
        sys.modules["edge.utils"] = edge_utils

    if "system" not in sys.modules:
        sys.modules["system"] = types.ModuleType("system")

    if "system.system_vars" not in sys.modules:
        system_vars = types.ModuleType("system.system_vars")

        class SysHandler:
            @staticmethod
            def get(*args, **kwargs):
                return None

            @staticmethod
            def set(*args, **kwargs):
                return None

        system_vars.SysHandler = SysHandler
        sys.modules["system.system_vars"] = system_vars


def load_runtime_module():
    ensure_runtime_stubs()
    path = ROOT / "scripts" / "runtime_cvu300" / "script_prima_foods_7C5JT5S5.py"
    source = path.read_text(encoding="utf-8")
    if "from __future__ import annotations" not in source.splitlines()[:5]:
        source = "from __future__ import annotations\n" + source
    marker = "\ngarantir_variaveis_base()\n"
    if marker in source:
        source = source.split(marker, 1)[0]
    module_name = "prima_runtime_estudo_bancos"
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        action="append",
        dest="roots",
        default=None,
        help="Pode ser informado mais de uma vez. Aceita raiz padrao ou pasta do dia 21-04.",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--limit", type=int, default=0, help="0 sem limite")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Se predicoes.csv ja existir, reaproveita as linhas e processa apenas novas imagens.",
    )
    parser.add_argument(
        "--sample-count-per-day",
        type=int,
        default=4,
        help="Quantidade maxima de amostras visuais por dia no PDF.",
    )
    parser.add_argument(
        "--skip-pdf",
        action="store_true",
        help="Gera apenas CSV/Markdown.",
    )
    parser.add_argument(
        "--skip-samples",
        action="store_true",
        help="Nao gera amostras visuais nem overlays auxiliares.",
    )
    return parser.parse_args()


def slugify(text: str) -> str:
    table = str.maketrans(
        {
            " ": "_",
            "-": "",
            "ã": "a",
            "Ã": "A",
            "á": "a",
            "Á": "A",
            "â": "a",
            "Â": "A",
            "ç": "c",
            "Ç": "C",
            "é": "e",
            "É": "E",
            "ê": "e",
            "Ê": "E",
            "í": "i",
            "Í": "I",
            "ó": "o",
            "Ó": "O",
            "ô": "o",
            "Ô": "O",
            "ú": "u",
            "Ú": "U",
            "õ": "o",
            "Õ": "O",
        }
    )
    return text.translate(table)


def infer_source_tag(root: Path) -> str:
    if root.name == "Direcionamento da Classificação" and root.parent.name:
        return root.parent.name
    return root.name


def list_class_dirs(root: Path) -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    for child in sorted(x for x in root.iterdir() if x.is_dir()):
        if child.name in CLASS_MAP:
            direct = child
            nested = child / "Direcionamento da Classificação"
            direct_has_images = any(p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in direct.iterdir())
            target = direct if direct_has_images else (nested if nested.exists() else direct)
            out.append((target, child.name))
    if out:
        return out
    if root.name == "Direcionamento da Classificação":
        for child in sorted(x for x in root.iterdir() if x.is_dir() and x.name in CLASS_MAP):
            out.append((child, child.name))
    return out


def infer_sigla_nome(name: str) -> str:
    upper = name.upper()
    if upper.endswith("-CE.PNG") or upper.endswith("-CE.JPG") or upper.endswith("-CE.JPEG"):
        return "CE"
    if upper.endswith("-CD.PNG") or upper.endswith("-CD.JPG") or upper.endswith("-CD.JPEG"):
        return "CD"
    if upper.endswith("-CV.PNG") or upper.endswith("-CV.JPG") or upper.endswith("-CV.JPEG"):
        return "CV"
    return "OUTRO"


def collect_items(roots: list[Path], limit: int) -> list[dict]:
    items: list[dict] = []
    seen: set[str] = set()
    for root in roots:
        source_tag = infer_source_tag(root)
        for class_dir, class_name in list_class_dirs(root):
            class_num, class_text = CLASS_MAP[class_name]
            file_iter = class_dir.rglob("*") if root.name != "Direcionamento da Classificação" else class_dir.iterdir()
            for path in sorted(file_iter):
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                    continue
                real = str(path.resolve())
                if real in seen:
                    continue
                seen.add(real)
                items.append(
                    {
                        "path": path,
                        "path_real": real,
                        "arquivo": path.name,
                        "source_tag": source_tag,
                        "source_root": str(root.resolve()),
                        "classe_manual_pasta": class_name,
                        "classe_manual_num": class_num,
                        "classe_manual_texto": class_text,
                        "sigla_nome": infer_sigla_nome(path.name),
                    }
                )
                if limit > 0 and len(items) >= limit:
                    return items
    return items


def load_existing_rows(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows: dict[str, dict] = {}
    with path.open("r", newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            rows[row["path_real"]] = row
    return rows


def append_csv_row(path: Path, fieldnames: list[str], row: dict) -> None:
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mean_or_zero(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def percentile_or_zero(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float32), q)) if values else 0.0


def process_item(runtime, item: dict) -> dict:
    rgb_uint8 = np.asarray(Image.open(item["path"]).convert("RGB"), dtype=np.uint8)
    frame_bgr = rgb_uint8[..., ::-1].copy()
    t0 = time.perf_counter()
    result = runtime.analisar_bgr_frame(item["arquivo"], frame_bgr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    triagem_sigla = str(result.get("triagem_sigla", "")).upper()
    classe_pred_num = int(result.get("classe_num", 0))
    classe_pred_texto = str(result.get("classe_texto", ""))

    carcaca_px = 0
    gordura_px = 0
    gordura_pct = 0.0

    if triagem_sigla in {"CE", "CD"}:
        rgb = rgb_uint8.astype(np.float32)
        ycbcr = np.asarray(Image.fromarray(rgb_uint8, mode="RGB").convert("YCbCr"), dtype=np.float32)
        y, cb, cr = [ycbcr[..., idx] for idx in range(3)]
        carcaca = runtime.segmentar_carcaca(rgb, y, cb, cr)
        gordura = runtime.segmentar_gordura(rgb, y, cb, cr, carcaca)
        carcaca_px = int(carcaca.sum())
        gordura_px = int(gordura.sum())
        gordura_pct = (float(gordura_px) / float(carcaca_px)) * 100.0 if carcaca_px else 0.0

    return {
        "path_real": item["path_real"],
        "arquivo": item["arquivo"],
        "source_tag": item["source_tag"],
        "source_root": item["source_root"],
        "classe_manual_pasta": item["classe_manual_pasta"],
        "classe_manual_num": item["classe_manual_num"],
        "classe_manual_texto": item["classe_manual_texto"],
        "sigla_nome": item["sigla_nome"],
        "triagem_sigla": triagem_sigla,
        "triagem_int": int(result.get("triagem_int", 0)),
        "classe_pred_num": classe_pred_num,
        "classe_pred_texto": classe_pred_texto,
        "score_gordura": round(float(result.get("score_gordura", 0.0)), 4),
        "gordura_total_int": int(result.get("gordura_total_int", 0)),
        "gordura_esquerda_int": int(result.get("gordura_esquerda_int", 0)),
        "gordura_direita_int": int(result.get("gordura_direita_int", 0)),
        "carcaca_px": carcaca_px,
        "gordura_px": gordura_px,
        "gordura_pct": round(gordura_pct, 4),
        "tempo_analise_ms": round(elapsed_ms, 2),
    }


def class_text(num: int) -> str:
    return CLASS_NUM_TO_DIR.get(int(num), f"{int(num):02d}-Desconhecida")


def build_tables(rows: list[dict]) -> dict[str, list[dict]]:
    day_class_rows: list[dict] = []
    day_summary_rows: list[dict] = []
    class_summary_rows: list[dict] = []
    confusion_rows: list[dict] = []

    days = sorted({row["source_tag"] for row in rows})
    class_nums = sorted({int(row["classe_manual_num"]) for row in rows})

    for day in days:
        day_rows = [row for row in rows if row["source_tag"] == day]
        ce_cd_rows = [row for row in day_rows if row["triagem_sigla"] in {"CE", "CD"}]
        correct = sum(int(row["classe_manual_num"]) == int(row["classe_pred_num"]) for row in day_rows)
        gordura_values = [float(row["gordura_pct"]) for row in ce_cd_rows if float(row["carcaca_px"]) > 0]
        triagem_counter = Counter(row["triagem_sigla"] for row in day_rows)
        day_summary_rows.append(
            {
                "source_tag": day,
                "total_imagens": len(day_rows),
                "ce_cd_segmentadas": len(ce_cd_rows),
                "acc_runtime": round(correct / len(day_rows), 4) if day_rows else 0.0,
                "gordura_pct_media": round(mean_or_zero(gordura_values), 2),
                "gordura_pct_mediana": round(statistics.median(gordura_values), 2) if gordura_values else 0.0,
                "gordura_pct_p90": round(percentile_or_zero(gordura_values, 90), 2),
                "triagem_ce": triagem_counter.get("CE", 0),
                "triagem_cd": triagem_counter.get("CD", 0),
                "triagem_cv": triagem_counter.get("CV", 0),
                "triagem_sc": triagem_counter.get("SC", 0),
                "triagem_outros": sum(v for k, v in triagem_counter.items() if k not in {"CE", "CD", "CV", "SC"}),
            }
        )
        for class_num in class_nums:
            class_rows = [row for row in day_rows if int(row["classe_manual_num"]) == class_num]
            if not class_rows:
                continue
            day_class_rows.append(
                {
                    "source_tag": day,
                    "classe_manual_num": class_num,
                    "classe_manual_texto": class_text(class_num),
                    "total": len(class_rows),
                }
            )

    for class_num in class_nums:
        class_rows = [row for row in rows if int(row["classe_manual_num"]) == class_num]
        ce_cd_rows = [row for row in class_rows if row["triagem_sigla"] in {"CE", "CD"}]
        correct = sum(int(row["classe_manual_num"]) == int(row["classe_pred_num"]) for row in class_rows)
        gordura_values = [float(row["gordura_pct"]) for row in ce_cd_rows if float(row["carcaca_px"]) > 0]
        class_summary_rows.append(
            {
                "classe_manual_num": class_num,
                "classe_manual_texto": class_text(class_num),
                "total_imagens": len(class_rows),
                "ce_cd_segmentadas": len(ce_cd_rows),
                "acc_runtime": round(correct / len(class_rows), 4) if class_rows else 0.0,
                "gordura_pct_media": round(mean_or_zero(gordura_values), 2),
                "gordura_pct_mediana": round(statistics.median(gordura_values), 2) if gordura_values else 0.0,
                "gordura_pct_p90": round(percentile_or_zero(gordura_values, 90), 2),
            }
        )

    confusion = defaultdict(Counter)
    for row in rows:
        confusion[int(row["classe_manual_num"])][int(row["classe_pred_num"])] += 1
    for class_real in sorted(confusion):
        out = {
            "classe_real_num": class_real,
            "classe_real_texto": class_text(class_real),
        }
        for class_pred in range(1, 9):
            out[f"pred_{class_pred}"] = confusion[class_real][class_pred]
        confusion_rows.append(out)

    return {
        "day_class": day_class_rows,
        "day_summary": day_summary_rows,
        "class_summary": class_summary_rows,
        "confusion": confusion_rows,
    }


def choose_samples(rows: list[dict], per_day: int) -> list[SampleChoice]:
    chosen: list[SampleChoice] = []
    for day in sorted({row["source_tag"] for row in rows}):
        day_rows = [row for row in rows if row["source_tag"] == day]
        ce_cd = [row for row in day_rows if row["triagem_sigla"] in {"CE", "CD"} and float(row["carcaca_px"]) > 0]
        mismatches = [row for row in day_rows if int(row["classe_manual_num"]) != int(row["classe_pred_num"])]
        special = [row for row in day_rows if int(row["classe_manual_num"]) in {7, 8}]

        pool: list[tuple[dict, str]] = []
        if ce_cd:
            ce_cd_sorted = sorted(ce_cd, key=lambda row: float(row["gordura_pct"]))
            pool.append((ce_cd_sorted[0], "menor gordura_pct"))
            pool.append((ce_cd_sorted[len(ce_cd_sorted) // 2], "caso mediano"))
            pool.append((ce_cd_sorted[-1], "maior gordura_pct"))
        if mismatches:
            worst = max(mismatches, key=lambda row: abs(int(row["classe_manual_num"]) - int(row["classe_pred_num"])))
            pool.append((worst, "erro de classe"))
        elif special:
            pool.append((special[0], "caso triagem especial"))

        used: set[str] = set()
        day_choices = 0
        for row, reason in pool:
            if row["path_real"] in used:
                continue
            used.add(row["path_real"])
            chosen.append(SampleChoice(path_real=row["path_real"], reason=f"{day}: {reason}"))
            day_choices += 1
            if day_choices >= per_day:
                break
    return chosen


def build_overlay_image(rgb_uint8: np.ndarray, carcaca: np.ndarray, gordura: np.ndarray) -> np.ndarray:
    base = rgb_uint8.astype(np.float32).copy()
    green = np.asarray([40, 220, 90], dtype=np.float32)
    red = np.asarray([235, 70, 70], dtype=np.float32)

    carc_fill = carcaca.astype(bool)
    gord_fill = gordura.astype(bool)

    base[carc_fill] = (base[carc_fill] * 0.80) + (green * 0.20)
    base[gord_fill] = (base[gord_fill] * 0.55) + (red * 0.45)

    return np.clip(base, 0, 255).astype(np.uint8)


def save_sample_artifacts(runtime, rows_by_path: dict[str, dict], sample_choices: list[SampleChoice], output_dir: Path) -> list[dict]:
    samples_dir = output_dir / "amostras_pdf"
    samples_dir.mkdir(parents=True, exist_ok=True)
    sample_rows: list[dict] = []

    for choice in sample_choices:
        row = rows_by_path[choice.path_real]
        rgb_uint8 = np.asarray(Image.open(choice.path_real).convert("RGB"), dtype=np.uint8)
        frame_bgr = rgb_uint8[..., ::-1].copy()
        result = runtime.analisar_bgr_frame(row["arquivo"], frame_bgr)
        triagem_sigla = str(result.get("triagem_sigla", "")).upper()

        carcaca = np.zeros(rgb_uint8.shape[:2], dtype=bool)
        gordura = np.zeros(rgb_uint8.shape[:2], dtype=bool)
        if triagem_sigla in {"CE", "CD"}:
            rgb = rgb_uint8.astype(np.float32)
            ycbcr = np.asarray(Image.fromarray(rgb_uint8, mode="RGB").convert("YCbCr"), dtype=np.float32)
            y, cb, cr = [ycbcr[..., idx] for idx in range(3)]
            carcaca = runtime.segmentar_carcaca(rgb, y, cb, cr)
            gordura = runtime.segmentar_gordura(rgb, y, cb, cr, carcaca)

        stem = f"{slugify(row['source_tag'])}__{Path(row['arquivo']).stem}"
        orig_path = samples_dir / f"{stem}__orig.png"
        audit_path = samples_dir / f"{stem}__audit.png"
        overlay_path = samples_dir / f"{stem}__overlay.png"

        Image.fromarray(rgb_uint8, mode="RGB").save(orig_path)
        Image.fromarray(result["frame_audit"][..., ::-1].astype(np.uint8), mode="RGB").save(audit_path)
        Image.fromarray(build_overlay_image(rgb_uint8, carcaca, gordura), mode="RGB").save(overlay_path)

        sample_rows.append(
            {
                "source_tag": row["source_tag"],
                "arquivo": row["arquivo"],
                "classe_manual_num": row["classe_manual_num"],
                "classe_pred_num": row["classe_pred_num"],
                "triagem_sigla": row["triagem_sigla"],
                "gordura_pct": row["gordura_pct"],
                "reason": choice.reason,
                "orig_path": str(orig_path),
                "audit_path": str(audit_path),
                "overlay_path": str(overlay_path),
            }
        )
    return sample_rows


def generate_markdown(rows: list[dict], tables: dict[str, list[dict]], output_dir: Path, elapsed_s: float) -> None:
    md_path = output_dir / "README.md"
    days = sorted({row["source_tag"] for row in rows})
    total = len(rows)
    total_ce_cd = sum(1 for row in rows if row["triagem_sigla"] in {"CE", "CD"})
    total_correct = sum(int(row["classe_manual_num"]) == int(row["classe_pred_num"]) for row in rows)
    total_gordura = [float(row["gordura_pct"]) for row in rows if row["triagem_sigla"] in {"CE", "CD"} and float(row["carcaca_px"]) > 0]

    with md_path.open("w", encoding="utf-8") as fp:
        fp.write("# Estudo do Banco do Frigorifico\n\n")
        fp.write("## Escopo\n\n")
        fp.write("- Pipeline completo da runtime: triagem, segmentacao de carcaca, segmentacao de gordura e classe final.\n")
        fp.write("- Bancos avaliados:\n")
        for day in days:
            fp.write(f"  - `{day}`\n")
        fp.write(f"- Total de imagens: `{total}`\n")
        fp.write(f"- Imagens segmentadas como `CE/CD`: `{total_ce_cd}`\n")
        fp.write(f"- Acuracia global da runtime contra a pasta manual: `{(total_correct / total):.2%}`\n")
        fp.write(f"- Gordura percentual media nas `CE/CD`: `{mean_or_zero(total_gordura):.2f}%`\n")
        fp.write(f"- Tempo total de execucao: `{elapsed_s:.2f} s`\n\n")

        fp.write("## Resumo por Dia\n\n")
        fp.write("| Dia | Total | CE/CD | Acc Runtime | Gordura Media | Gordura Mediana | Gordura P90 |\n")
        fp.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for row in tables["day_summary"]:
            fp.write(
                f"| {row['source_tag']} | {row['total_imagens']} | {row['ce_cd_segmentadas']} | "
                f"{row['acc_runtime']:.2%} | {row['gordura_pct_media']:.2f}% | "
                f"{row['gordura_pct_mediana']:.2f}% | {row['gordura_pct_p90']:.2f}% |\n"
            )

        fp.write("\n## Resumo por Classe\n\n")
        fp.write("| Classe | Total | CE/CD | Acc Runtime | Gordura Media | Gordura Mediana | Gordura P90 |\n")
        fp.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for row in tables["class_summary"]:
            fp.write(
                f"| {row['classe_manual_texto']} | {row['total_imagens']} | {row['ce_cd_segmentadas']} | "
                f"{row['acc_runtime']:.2%} | {row['gordura_pct_media']:.2f}% | "
                f"{row['gordura_pct_mediana']:.2f}% | {row['gordura_pct_p90']:.2f}% |\n"
            )

        fp.write("\n## Observacoes Relevantes\n\n")
        fp.write("- A classificacao historica por ROI continua separada da metrica fisica `gordura_pct`.\n")
        fp.write("- `gordura_pct` vem de `area_gordura / area_carcaca * 100` dentro da segmentacao da runtime.\n")
        fp.write("- Classes `05` e principalmente `06` continuam com baixa cobertura relativa na base do frigorifico.\n")
        fp.write("- `07` e `08` entram como casos de triagem/fluxo, nao como estimativa fisica de gordura.\n")


def generate_pdf(output_dir: Path, tables: dict[str, list[dict]], sample_rows: list[dict], rows: list[dict]) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".mplconfig"))
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    pdf_path = output_dir / "estudo_banco_frigorifico.pdf"
    total = len(rows)
    total_correct = sum(int(row["classe_manual_num"]) == int(row["classe_pred_num"]) for row in rows)
    total_ce_cd = sum(1 for row in rows if row["triagem_sigla"] in {"CE", "CD"})
    gordura_values = [float(row["gordura_pct"]) for row in rows if row["triagem_sigla"] in {"CE", "CD"} and float(row["carcaca_px"]) > 0]

    def page_text(fig, title: str, lines: list[str]) -> None:
        fig.suptitle(title, fontsize=18, fontweight="bold", y=0.97)
        fig.text(0.06, 0.92, "\n".join(lines), va="top", ha="left", fontsize=11, family="monospace")

    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        lines = [
            "Estudo simples do banco do frigorifico usando a runtime completa.",
            "",
            f"Total de imagens processadas: {total}",
            f"Imagens CE/CD segmentadas: {total_ce_cd}",
            f"Acuracia global da runtime: {total_correct / total:.2%}" if total else "Acuracia global da runtime: 0.00%",
            f"Gordura percentual media CE/CD: {mean_or_zero(gordura_values):.2f}%",
            f"Gordura percentual mediana CE/CD: {statistics.median(gordura_values):.2f}%" if gordura_values else "Gordura percentual mediana CE/CD: 0.00%",
            "",
            "Fluxo avaliado:",
            "1. triagem inicial SC / CE / CD / CV",
            "2. segmentacao da carcaca",
            "3. segmentacao da gordura",
            "4. calculo de gordura_pct",
            "5. classe final da runtime",
            "",
            "Saidas complementares:",
            "- CSV consolidado com todas as imagens",
            "- tabelas por dia e por classe",
            "- amostras visuais com audit e overlay",
        ]
        page_text(fig, "Prima Foods - Estudo do Banco do Frigorifico", lines)
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")
        day_summary = tables["day_summary"]
        col_labels = ["Dia", "Total", "CE/CD", "Acc", "Media %", "Mediana %", "P90 %", "CE", "CD", "CV", "SC"]
        cell_text = [
            [
                row["source_tag"],
                row["total_imagens"],
                row["ce_cd_segmentadas"],
                f"{row['acc_runtime']:.1%}",
                f"{row['gordura_pct_media']:.2f}",
                f"{row['gordura_pct_mediana']:.2f}",
                f"{row['gordura_pct_p90']:.2f}",
                row["triagem_ce"],
                row["triagem_cd"],
                row["triagem_cv"],
                row["triagem_sc"],
            ]
            for row in day_summary
        ]
        table = ax.table(cellText=cell_text, colLabels=col_labels, cellLoc="center", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        ax.set_title("Resumo por Dia", fontsize=16, fontweight="bold", pad=12)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")
        class_summary = tables["class_summary"]
        col_labels = ["Classe", "Total", "CE/CD", "Acc", "Media %", "Mediana %", "P90 %"]
        cell_text = [
            [
                row["classe_manual_texto"],
                row["total_imagens"],
                row["ce_cd_segmentadas"],
                f"{row['acc_runtime']:.1%}",
                f"{row['gordura_pct_media']:.2f}",
                f"{row['gordura_pct_mediana']:.2f}",
                f"{row['gordura_pct_p90']:.2f}",
            ]
            for row in class_summary
        ]
        table = ax.table(cellText=cell_text, colLabels=col_labels, cellLoc="center", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        ax.set_title("Resumo por Classe", fontsize=16, fontweight="bold", pad=12)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")
        confusion = tables["confusion"]
        col_labels = ["Real", "1", "2", "3", "4", "5", "6", "7", "8"]
        cell_text = []
        for row in confusion:
            cell_text.append([row["classe_real_texto"]] + [row[f"pred_{idx}"] for idx in range(1, 9)])
        table = ax.table(cellText=cell_text, colLabels=col_labels, cellLoc="center", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.4)
        ax.set_title("Matriz de Confusao - Runtime", fontsize=16, fontweight="bold", pad=12)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        for i in range(0, len(sample_rows), 4):
            batch = sample_rows[i : i + 4]
            fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
            axes = axes.ravel()
            for ax, sample in zip(axes, batch):
                img = Image.open(sample["overlay_path"]).convert("RGB")
                ax.imshow(np.asarray(img))
                ax.axis("off")
                title = textwrap.fill(
                    (
                        f"{sample['source_tag']} | {sample['arquivo']}\n"
                        f"manual={sample['classe_manual_num']} pred={sample['classe_pred_num']} "
                        f"triagem={sample['triagem_sigla']} gordura={sample['gordura_pct']}%\n"
                        f"{sample['reason']}"
                    ),
                    width=48,
                )
                ax.set_title(title, fontsize=9)
            for ax in axes[len(batch) :]:
                ax.axis("off")
            fig.suptitle("Amostras Visuais da Segmentacao", fontsize=16, fontweight="bold")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


def main() -> None:
    args = parse_args()
    roots = [Path(root) for root in (args.roots or [str(path) for path in DEFAULT_ROOTS])]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    items = collect_items(roots, args.limit)
    pred_csv = output_dir / "predicoes.csv"
    existing = load_existing_rows(pred_csv) if args.resume else {}
    pending = [item for item in items if item["path_real"] not in existing]

    runtime = load_runtime_module()
    fieldnames = [
        "path_real",
        "arquivo",
        "source_tag",
        "source_root",
        "classe_manual_pasta",
        "classe_manual_num",
        "classe_manual_texto",
        "sigla_nome",
        "triagem_sigla",
        "triagem_int",
        "classe_pred_num",
        "classe_pred_texto",
        "score_gordura",
        "gordura_total_int",
        "gordura_esquerda_int",
        "gordura_direita_int",
        "carcaca_px",
        "gordura_px",
        "gordura_pct",
        "tempo_analise_ms",
    ]

    start = time.perf_counter()
    for idx, item in enumerate(pending, start=1):
        row = process_item(runtime, item)
        append_csv_row(pred_csv, fieldnames, row)
        if idx % 25 == 0 or idx == len(pending):
            print(
                f"[{idx}/{len(pending)}] {item['arquivo']} "
                f"manual={item['classe_manual_num']} triagem={row['triagem_sigla']} "
                f"pred={row['classe_pred_num']} gordura={row['gordura_pct']}%"
            )

    rows = list(load_existing_rows(pred_csv).values())
    rows.sort(key=lambda row: (row["source_tag"], row["arquivo"]))
    elapsed_s = time.perf_counter() - start

    tables = build_tables(rows)
    write_csv(output_dir / "resumo_por_dia.csv", tables["day_summary"], list(tables["day_summary"][0].keys()))
    write_csv(output_dir / "contagem_por_dia_classe.csv", tables["day_class"], list(tables["day_class"][0].keys()))
    write_csv(output_dir / "resumo_por_classe.csv", tables["class_summary"], list(tables["class_summary"][0].keys()))
    write_csv(output_dir / "matriz_confusao_runtime.csv", tables["confusion"], list(tables["confusion"][0].keys()))
    generate_markdown(rows, tables, output_dir, elapsed_s)

    sample_rows: list[dict] = []
    if not args.skip_samples and rows:
        sample_choices = choose_samples(rows, args.sample_count_per_day)
        rows_by_path = {row["path_real"]: row for row in rows}
        sample_rows = save_sample_artifacts(runtime, rows_by_path, sample_choices, output_dir)
        if sample_rows:
            write_csv(output_dir / "amostras_pdf.csv", sample_rows, list(sample_rows[0].keys()))
    if not args.skip_pdf and rows:
        generate_pdf(output_dir, tables, sample_rows, rows)

    print(f"Processadas {len(rows)} imagens em {elapsed_s:.2f}s")
    print(output_dir)


if __name__ == "__main__":
    main()
