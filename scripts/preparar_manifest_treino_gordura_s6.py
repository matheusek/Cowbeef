from __future__ import annotations

import argparse
import csv
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DB_ROOT = ROOT / "banco de dados"
DEFAULT_OUTPUT_DIR = ROOT / "resultados/preparacao_treino_gordura_s6_2026-06-23"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

DATASET_ROOTS = [
    "conferidos_abril_2026",
    "09-06 - OK",
    "11-06 - OK",
    "31-03 - OK",
    "01-04 - OK",
    "02-04-avaliados",
    "Imagens Amostra 3 - 26-03-2026",
    "Amostras 26-03-2026",
]

CLASS_BY_CODE = {
    "01": "01-Ausente",
    "02": "02-Escassa",
    "03": "03-Escassa Mais",
    "04": "04-Mediana",
    "05": "05-Uniforme",
    "06": "06-Excessiva",
    "07": "07-Nao Identificada",
    "08": "08-Sem Classificacao",
}

CLASS_NAME_TO_CODE = {value: key for key, value in CLASS_BY_CODE.items()}
GORDURA_CODES = {"01", "02", "03", "04", "05", "06"}
RARE_CODES = {"05", "06"}
ABUNDANT_CODES = {"01", "02", "03", "04"}
ORIENTACAO_RE = re.compile(r"-(CE|CD|CV|SC)(?:-|_|\\.|$)", re.IGNORECASE)


@dataclass(frozen=True)
class ManifestRow:
    arquivo: str
    banco: str
    dia: str
    classe_codigo: str
    classe_nome: str
    classe_pasta_original: str
    tem_direcionamento: int
    orientacao_nome: str
    usar_gordura_01_06: int
    usar_triagem_apoio: int
    stem: str
    duplicate_stem_count: int


def normalize_class_from_path(parts: tuple[str, ...]) -> tuple[str, str, str]:
    labels = [
        part
        for part in parts
        if len(part) >= 2 and part[:2].isdigit() and part[2:3] in {"-", " "}
    ]
    if not labels:
        return "", "SEM_LABEL", ""
    original = labels[-1]
    code = original[:2]
    return code, CLASS_BY_CODE.get(code, original), original


def infer_orientation_from_name(filename: str) -> str:
    match = ORIENTACAO_RE.search(filename)
    if not match:
        return ""
    return match.group(1).upper()


def discover_images() -> list[Path]:
    images: list[Path] = []
    for dataset in DATASET_ROOTS:
        root = DB_ROOT / dataset
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                images.append(path)
    return sorted(images)


def build_manifest() -> list[ManifestRow]:
    images = discover_images()
    stem_counts = Counter(path.stem for path in images)
    rows: list[ManifestRow] = []
    for path in images:
        rel_db = path.relative_to(DB_ROOT)
        banco = rel_db.parts[0]
        rel_bank = path.relative_to(DB_ROOT / banco)
        code, class_name, original_label = normalize_class_from_path(rel_bank.parts[:-1])
        dia = rel_bank.parts[0] if rel_bank.parts else ""
        tem_direcionamento = int("Direcionamento da Classificação" in rel_bank.parts)
        usar_gordura = int(code in GORDURA_CODES)
        usar_triagem = int(code in {"07", "08"} or infer_orientation_from_name(path.name) in {"CE", "CD", "CV", "SC"})
        rows.append(
            ManifestRow(
                arquivo=str(path),
                banco=banco,
                dia=dia,
                classe_codigo=code,
                classe_nome=class_name,
                classe_pasta_original=original_label,
                tem_direcionamento=tem_direcionamento,
                orientacao_nome=infer_orientation_from_name(path.name),
                usar_gordura_01_06=usar_gordura,
                usar_triagem_apoio=usar_triagem,
                stem=path.stem,
                duplicate_stem_count=stem_counts[path.stem],
            )
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def row_to_dict(row: ManifestRow) -> dict[str, object]:
    return {
        "arquivo": row.arquivo,
        "banco": row.banco,
        "dia": row.dia,
        "classe_codigo": row.classe_codigo,
        "classe_nome": row.classe_nome,
        "classe_pasta_original": row.classe_pasta_original,
        "tem_direcionamento": row.tem_direcionamento,
        "orientacao_nome": row.orientacao_nome,
        "usar_gordura_01_06": row.usar_gordura_01_06,
        "usar_triagem_apoio": row.usar_triagem_apoio,
        "stem": row.stem,
        "duplicate_stem_count": row.duplicate_stem_count,
    }


def select_balanced_sample(rows: list[ManifestRow], target_abundant: int, seed: int) -> list[ManifestRow]:
    rng = random.Random(seed)
    candidates = [row for row in rows if row.usar_gordura_01_06]
    grouped: dict[str, list[ManifestRow]] = defaultdict(list)
    for row in candidates:
        grouped[row.classe_codigo].append(row)

    selected: list[ManifestRow] = []
    for code in sorted(GORDURA_CODES):
        items = grouped.get(code, [])
        if code in RARE_CODES:
            selected.extend(items)
            continue
        # Keep only one obvious duplicate image by stem in abundant classes.
        items = [row for row in items if row.duplicate_stem_count == 1]
        by_bank: dict[str, list[ManifestRow]] = defaultdict(list)
        for row in items:
            by_bank[row.banco].append(row)
        bank_names = sorted(by_bank)
        quota_base = target_abundant // max(len(bank_names), 1)
        remainder = target_abundant % max(len(bank_names), 1)
        class_selected: list[ManifestRow] = []
        for idx, bank in enumerate(bank_names):
            bucket = by_bank[bank][:]
            rng.shuffle(bucket)
            quota = quota_base + (1 if idx < remainder else 0)
            class_selected.extend(bucket[: min(quota, len(bucket))])
        if len(class_selected) < target_abundant:
            selected_stems = {row.stem for row in class_selected}
            rest = [row for row in items if row.stem not in selected_stems]
            rng.shuffle(rest)
            class_selected.extend(rest[: target_abundant - len(class_selected)])
        selected.extend(class_selected[:target_abundant])

    return sorted(selected, key=lambda row: (row.classe_codigo, row.banco, row.arquivo))


def summarize(rows: list[ManifestRow]) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for row in rows:
        counts[(row.banco, row.classe_nome)] += 1
    return counts


def markdown_table_by_class(rows: list[ManifestRow]) -> str:
    class_names = [CLASS_BY_CODE[code] for code in ["01", "02", "03", "04", "05", "06", "07", "08"]] + ["SEM_LABEL"]
    banks = sorted({row.banco for row in rows})
    counts = summarize(rows)
    total_by_class = Counter()
    lines = []
    lines.append("| Banco | " + " | ".join(class_names) + " | Total |")
    lines.append("|---|" + "|".join(["---:"] * (len(class_names) + 1)) + "|")
    for bank in banks:
        vals = [counts.get((bank, cls), 0) for cls in class_names]
        for cls, val in zip(class_names, vals):
            total_by_class[cls] += val
        lines.append("| `" + bank + "` | " + " | ".join(str(v) for v in vals) + f" | {sum(vals)} |")
    total_vals = [total_by_class[cls] for cls in class_names]
    lines.append("| **TOTAL** | " + " | ".join(f"**{v}**" for v in total_vals) + f" | **{sum(total_vals)}** |")
    return "\n".join(lines)


def write_report(output_dir: Path, manifest_rows: list[ManifestRow], sample_rows: list[ManifestRow], target_abundant: int) -> Path:
    report_path = output_dir / "PLANO_PREPARACAO_TREINO_GORDURA_S6_2026-06-23.md"
    duplicate_rows = [row for row in manifest_rows if row.duplicate_stem_count > 1]
    gordura_rows = [row for row in manifest_rows if row.usar_gordura_01_06]
    rare_rows = [row for row in gordura_rows if row.classe_codigo in RARE_CODES]
    abundant_sample = [row for row in sample_rows if row.classe_codigo in ABUNDANT_CODES]
    with report_path.open("w", encoding="utf-8") as fp:
        fp.write("# Plano de preparacao do treino de gordura S6\n\n")
        fp.write("Gerado em 2026-06-23.\n\n")
        fp.write("## Escopo\n\n")
        fp.write("- Manifest completo dos bancos classificados por pasta.\n")
        fp.write("- Manifest filtrado para gordura `01..06`.\n")
        fp.write("- Amostra planejada para extracao de features S6 sem ainda rodar segmentacao pesada.\n\n")
        fp.write("## Bancos considerados\n\n")
        for dataset in DATASET_ROOTS:
            fp.write(f"- `banco de dados/{dataset}`\n")
        fp.write("\n## Contagem completa\n\n")
        fp.write(markdown_table_by_class(manifest_rows))
        fp.write("\n\n")
        fp.write("## Plano de amostragem inicial\n\n")
        fp.write(f"- Usar todas as imagens de `05-Uniforme` e `06-Excessiva` encontradas no manifest.\n")
        fp.write(f"- Amostrar ate `{target_abundant}` imagens por classe para `01..04`, distribuindo por banco.\n")
        fp.write("- Excluir duplicatas obvias por `stem` apenas nas classes abundantes `01..04`.\n")
        fp.write("- Manter todas as linhas `05/06`, mesmo quando houver repeticao de `stem`, para nao perder classe rara.\n")
        fp.write("- Manter `07` e `08` fora do treino de gordura; usar para triagem/analise separada.\n\n")
        fp.write("## Tamanho dos conjuntos\n\n")
        fp.write(f"- Manifest completo: `{len(manifest_rows)}` imagens.\n")
        fp.write(f"- Candidatas gordura `01..06`: `{len(gordura_rows)}` imagens.\n")
        fp.write(f"- Raras `05/06` no manifest de gordura: `{len(rare_rows)}` imagens antes de remover duplicatas.\n")
        fp.write(f"- Amostra planejada S6: `{len(sample_rows)}` imagens.\n")
        fp.write(f"- Parte amostrada de `01..04`: `{len(abundant_sample)}` imagens.\n")
        fp.write(f"- Duplicatas obvias por nome/stem no manifest completo: `{len(duplicate_rows)}` linhas.\n\n")
        fp.write("## Arquivos gerados\n\n")
        fp.write("- `manifest_completo.csv`\n")
        fp.write("- `manifest_gordura_01_06.csv`\n")
        fp.write("- `manifest_amostra_treino_gordura_s6_v1.csv`\n")
        fp.write("- `resumo_amostra_treino_gordura_s6_v1.csv`\n\n")
        fp.write("## Proximo passo\n\n")
        fp.write("Rodar a extracao de features S6 usando `manifest_amostra_treino_gordura_s6_v1.csv`, ")
        fp.write("com checkpoint incremental e sem salvar overlay para todas as imagens.\n")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-abundant", type=int, default=900)
    parser.add_argument("--seed", type=int, default=20260623)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_manifest()
    fieldnames = list(row_to_dict(manifest[0]).keys()) if manifest else []
    write_csv(output_dir / "manifest_completo.csv", [row_to_dict(row) for row in manifest], fieldnames)

    gordura = [row for row in manifest if row.usar_gordura_01_06]
    write_csv(output_dir / "manifest_gordura_01_06.csv", [row_to_dict(row) for row in gordura], fieldnames)

    sample = select_balanced_sample(manifest, target_abundant=args.target_abundant, seed=args.seed)
    sample_dicts: list[dict[str, object]] = []
    for idx, row in enumerate(sample, start=1):
        item = row_to_dict(row)
        item["sample_idx"] = idx
        item["sample_policy"] = "all_rare_05_06_unique_stem" if row.classe_codigo in RARE_CODES else f"sampled_01_04_target_{args.target_abundant}"
        sample_dicts.append(item)
    write_csv(
        output_dir / "manifest_amostra_treino_gordura_s6_v1.csv",
        sample_dicts,
        ["sample_idx", *fieldnames, "sample_policy"],
    )

    summary_rows: list[dict[str, object]] = []
    summary_counts = Counter((row.classe_nome, row.banco) for row in sample)
    for (classe_nome, banco), count in sorted(summary_counts.items()):
        summary_rows.append({"classe_nome": classe_nome, "banco": banco, "imagens": count})
    write_csv(output_dir / "resumo_amostra_treino_gordura_s6_v1.csv", summary_rows, ["classe_nome", "banco", "imagens"])

    report_path = write_report(output_dir, manifest, sample, args.target_abundant)
    print(f"manifest_completo={output_dir / 'manifest_completo.csv'}")
    print(f"manifest_gordura={output_dir / 'manifest_gordura_01_06.csv'}")
    print(f"manifest_amostra={output_dir / 'manifest_amostra_treino_gordura_s6_v1.csv'}")
    print(f"resumo={output_dir / 'resumo_amostra_treino_gordura_s6_v1.csv'}")
    print(f"relatorio={report_path}")
    print(f"n_manifest={len(manifest)} n_gordura={len(gordura)} n_amostra={len(sample)}")


if __name__ == "__main__":
    main()
