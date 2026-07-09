from __future__ import annotations

import argparse
import csv
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path


ORIENTACOES = ("CE", "CD", "CV", "SC")
ROTULO_RE = re.compile(r"^(?P<base>.+?)(?:-|_)?(?P<rotulo>CE|CD|CV|SC)\.png$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rotulacao-dir",
        default="resultados/rotulacao_manual_orientacao_runtime_2026-04-14",
    )
    parser.add_argument(
        "--lote-csv",
        default="resultados/runtime_base_manual_02_04_lote_100max/resultado_lote.csv",
    )
    parser.add_argument(
        "--predicoes-csv",
        default="resultados/classificador_manual_02_04_100max/predicoes_cv5.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/rotulacao_manual_orientacao_runtime_2026-04-14/analise_parcial_runtime",
    )
    return parser.parse_args()


def save_csv(path: Path, rows: list[dict], headers: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def parse_rotulo_manual(name: str) -> tuple[str, str] | None:
    match = ROTULO_RE.match(name)
    if not match:
        return None
    base = f"{match.group('base')}.png"
    rotulo = match.group("rotulo").upper()
    return base, rotulo


def export_pair_assets(rows: list[dict], output_dir: Path) -> None:
    for row in rows:
        pair_dir = output_dir / f"manual_{row['orientacao_manual']}_runtime_{row['triagem_runtime']}"
        orig_dir = pair_dir / "originais"
        audit_dir = pair_dir / "audits"
        orig_dir.mkdir(parents=True, exist_ok=True)
        audit_dir.mkdir(parents=True, exist_ok=True)

        prefix = f"{int(row['rank']):03d}__{Path(row['arquivo_original']).stem}"
        src_orig = Path(row["caminho_original"])
        src_audit = Path(row["caminho_audit"])
        if src_orig.exists():
            shutil.copy2(src_orig, orig_dir / f"{prefix}.png")
        if src_audit.exists():
            shutil.copy2(src_audit, audit_dir / f"{prefix}__audit.png")


def main() -> None:
    args = parse_args()
    rotulacao_dir = Path(args.rotulacao_dir)
    images_dir = rotulacao_dir / "imagens_para_rotular"
    manifest_path = rotulacao_dir / "manifest.csv"
    lote_rows = list(csv.DictReader(Path(args.lote_csv).open(encoding="utf-8")))
    pred_rows = list(csv.DictReader(Path(args.predicoes_csv).open(encoding="utf-8")))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = list(csv.DictReader(manifest_path.open(encoding="utf-8")))
    manifest_by_export = {row["arquivo_exportado"]: row for row in manifest_rows}
    lote_by_arquivo = {row["arquivo"]: row for row in lote_rows}
    pred_by_arquivo = {row["arquivo"]: row for row in pred_rows}

    detected_rows: list[dict] = []
    confusion: defaultdict[str, Counter[str]] = defaultdict(Counter)
    mismatches: list[dict] = []
    counts_manual = Counter()
    counts_runtime = Counter()

    files = sorted(p for p in images_dir.iterdir() if p.is_file())
    rank = 0
    for path in files:
        parsed = parse_rotulo_manual(path.name)
        if parsed is None:
            continue
        base_name, orientacao_manual = parsed
        manifest = manifest_by_export.get(base_name)
        if manifest is None:
            continue
        lote = lote_by_arquivo[manifest["arquivo_original"]]
        pred = pred_by_arquivo.get(manifest["arquivo_original"])
        rank += 1

        row = {
            "rank": rank,
            "arquivo_rotulado": path.name,
            "arquivo_exportado": base_name,
            "arquivo_original": manifest["arquivo_original"],
            "orientacao_manual": orientacao_manual,
            "triagem_runtime": lote["triagem_sigla"],
            "classe_manual_num": lote["classe_manual_num"],
            "classe_manual_texto": lote["classe_manual_texto"],
            "classe_pred_runtime_num": lote["classe_pred_num"],
            "classe_pred_runtime_texto": lote["classe_pred_texto"],
            "caminho_original": manifest["caminho_original"],
            "caminho_audit": str(
                Path(args.lote_csv).parent
                / "audits_runtime"
                / (
                    lote["classe_manual_pasta"]
                    .replace(" ", "_")
                    .replace("-", "")
                    .replace("ã", "a")
                    .replace("Ã", "A")
                    .replace("ç", "c")
                    .replace("Ç", "C")
                    .replace("é", "e")
                    .replace("É", "E")
                    .replace("í", "i")
                    .replace("Í", "I")
                    .replace("ó", "o")
                    .replace("Ó", "O")
                )
                / lote["arquivo_audit"]
            ),
            "classe_pred_regra_num": pred["classe_pred_regra_num"] if pred else "",
            "classe_pred_logreg_num": pred["classe_pred_logreg_num"] if pred else "",
        }
        detected_rows.append(row)
        counts_manual[orientacao_manual] += 1
        counts_runtime[lote["triagem_sigla"]] += 1
        confusion[orientacao_manual][lote["triagem_sigla"]] += 1
        if orientacao_manual != lote["triagem_sigla"]:
            mismatches.append(row)

    save_csv(
        output_dir / "rotulos_detectados.csv",
        detected_rows,
        [
            "rank",
            "arquivo_rotulado",
            "arquivo_exportado",
            "arquivo_original",
            "orientacao_manual",
            "triagem_runtime",
            "classe_manual_num",
            "classe_manual_texto",
            "classe_pred_runtime_num",
            "classe_pred_runtime_texto",
            "classe_pred_regra_num",
            "classe_pred_logreg_num",
            "caminho_original",
            "caminho_audit",
        ],
    )

    matriz_rows: list[dict] = []
    total = len(detected_rows)
    acertos = sum(confusion[o][o] for o in ORIENTACOES)
    for manual in ORIENTACOES:
        row = {"orientacao_manual": manual}
        row.update({f"runtime_{runtime}": confusion[manual][runtime] for runtime in ORIENTACOES})
        row["total_manual"] = sum(confusion[manual].values())
        matriz_rows.append(row)
    save_csv(
        output_dir / "matriz_confusao_orientacao.csv",
        matriz_rows,
        ["orientacao_manual", "runtime_CE", "runtime_CD", "runtime_CV", "runtime_SC", "total_manual"],
    )

    save_csv(
        output_dir / "erros_orientacao.csv",
        mismatches,
        [
            "rank",
            "arquivo_rotulado",
            "arquivo_exportado",
            "arquivo_original",
            "orientacao_manual",
            "triagem_runtime",
            "classe_manual_num",
            "classe_manual_texto",
            "classe_pred_runtime_num",
            "classe_pred_runtime_texto",
            "classe_pred_regra_num",
            "classe_pred_logreg_num",
            "caminho_original",
            "caminho_audit",
        ],
    )

    resumo_rows = [
        {"metrica": "rotulados_total", "valor": str(total)},
        {"metrica": "triagem_acc", "valor": f"{(100.0 * acertos / total) if total else 0.0:.2f}"},
        {"metrica": "erros_orientacao", "valor": str(len(mismatches))},
    ]
    for orientacao in ORIENTACOES:
        resumo_rows.append({"metrica": f"manual_{orientacao}", "valor": str(counts_manual[orientacao])})
    for orientacao in ORIENTACOES:
        resumo_rows.append({"metrica": f"runtime_{orientacao}", "valor": str(counts_runtime[orientacao])})
    save_csv(output_dir / "resumo_geral.csv", resumo_rows, ["metrica", "valor"])

    export_pair_assets(mismatches, output_dir / "erros_visuais_orientacao")

    impacto_rows: list[dict] = []
    subset = [row for row in detected_rows if row["classe_pred_logreg_num"]]
    grupos = {
        "todos_com_predicao_01_05": subset,
        "orientacao_runtime_correta": [row for row in subset if row["orientacao_manual"] == row["triagem_runtime"]],
        "orientacao_runtime_errada": [row for row in subset if row["orientacao_manual"] != row["triagem_runtime"]],
    }
    for nome, rows in grupos.items():
        total_grupo = len(rows)
        if total_grupo == 0:
            impacto_rows.append(
                {
                    "grupo": nome,
                    "total": 0,
                    "acc_regra": "",
                    "acc_logreg": "",
                }
            )
            continue
        acc_regra = sum(int(row["classe_manual_num"]) == int(row["classe_pred_regra_num"]) for row in rows) / total_grupo
        acc_logreg = sum(int(row["classe_manual_num"]) == int(row["classe_pred_logreg_num"]) for row in rows) / total_grupo
        impacto_rows.append(
            {
                "grupo": nome,
                "total": total_grupo,
                "acc_regra": f"{acc_regra * 100.0:.2f}",
                "acc_logreg": f"{acc_logreg * 100.0:.2f}",
            }
        )
    save_csv(output_dir / "impacto_orientacao_01_05.csv", impacto_rows, ["grupo", "total", "acc_regra", "acc_logreg"])

    pares_rows = []
    pair_counts: defaultdict[tuple[str, str], int] = defaultdict(int)
    for row in mismatches:
        pair_counts[(row["orientacao_manual"], row["triagem_runtime"])] += 1
    for (manual, runtime), qtd in sorted(pair_counts.items()):
        pares_rows.append(
            {
                "orientacao_manual": manual,
                "triagem_runtime": runtime,
                "qtd": qtd,
                "path": str(output_dir / "erros_visuais_orientacao" / f"manual_{manual}_runtime_{runtime}"),
            }
        )
    save_csv(output_dir / "resumo_pares_erro_orientacao.csv", pares_rows, ["orientacao_manual", "triagem_runtime", "qtd", "path"])


if __name__ == "__main__":
    main()
