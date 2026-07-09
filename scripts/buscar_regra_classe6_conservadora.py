from __future__ import annotations

import argparse
import csv
import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np


META_COLUMNS = {
    "source_tag",
    "source_root",
    "arquivo",
    "caminho",
    "classe_manual_pasta",
    "classe_manual_num",
    "classe_manual_texto",
    "triagem_sigla",
    "classe_pred_regra_num",
}


@dataclass(frozen=True)
class Condition:
    feature: str
    op: str
    threshold: float

    def to_text(self) -> str:
        return f"{self.feature} {self.op} {self.threshold:.4f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features-csv",
        default="resultados/inferencia_multidia_31-03_01-04_current_relative_warm_100ppd/features_extraidas.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/regra_classe6_conservadora_2026-04-20",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open("r", newline="", encoding="utf-8")))


def value(row: dict, feature: str) -> float:
    return float(row.get(feature, 0.0) or 0.0)


def match_condition(row: dict, cond: Condition) -> bool:
    v = value(row, cond.feature)
    if cond.op == ">=":
        return v >= cond.threshold
    if cond.op == "<=":
        return v <= cond.threshold
    raise ValueError(cond.op)


def match_rule(row: dict, conditions: tuple[Condition, ...]) -> bool:
    return all(match_condition(row, cond) for cond in conditions)


def write_csv(path: Path, rows: list[dict], headers: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    rows = load_rows(Path(args.features_csv))
    rows = [row for row in rows if int(row["classe_manual_num"]) in {4, 5, 6}]
    pos = [row for row in rows if int(row["classe_manual_num"]) == 6]
    neg = [row for row in rows if int(row["classe_manual_num"]) in {4, 5}]
    if len(pos) != 2:
        raise SystemExit(f"Esperado 2 positivos de classe 6, encontrei {len(pos)}")

    feature_names = [
        "gordura_pct",
        "score_final",
        "score_gordura",
        "roi_1_norm",
        "roi_2_norm",
        "roi_3_norm",
        "roi_4_norm",
        "fat_component_count",
        "fat_largest_component_share",
    ]

    candidate_conditions: list[Condition] = []
    for feature in feature_names:
        pos_values = sorted({value(row, feature) for row in pos})
        for thr in pos_values:
            candidate_conditions.append(Condition(feature, ">=", thr))
            candidate_conditions.append(Condition(feature, "<=", thr))

    result_rows: list[dict] = []
    seen_rules: set[tuple[str, ...]] = set()
    for rule_len in [1, 2, 3]:
        for conds in itertools.combinations(candidate_conditions, rule_len):
            key = tuple(sorted(cond.to_text() for cond in conds))
            if key in seen_rules:
                continue
            seen_rules.add(key)
            tp_rows = [row for row in pos if match_rule(row, conds)]
            fp_rows = [row for row in neg if match_rule(row, conds)]
            recall = len(tp_rows) / len(pos)
            precision = len(tp_rows) / max(len(tp_rows) + len(fp_rows), 1)
            fp_4 = sum(1 for row in fp_rows if int(row["classe_manual_num"]) == 4)
            fp_5 = sum(1 for row in fp_rows if int(row["classe_manual_num"]) == 5)
            score = (10.0 * recall) + (3.0 * precision) - (0.10 * len(fp_rows)) - (0.20 * fp_5)
            result_rows.append(
                {
                    "rule_len": rule_len,
                    "rule_text": " AND ".join(cond.to_text() for cond in conds),
                    "tp": len(tp_rows),
                    "fp_total": len(fp_rows),
                    "fp_c4": fp_4,
                    "fp_c5": fp_5,
                    "recall_c6": round(recall, 6),
                    "precision_c6": round(precision, 6),
                    "score": round(score, 6),
                }
            )

    result_rows.sort(
        key=lambda row: (
            row["tp"],
            -row["fp_c5"],
            -row["fp_total"],
            row["precision_c6"],
            row["score"],
        ),
        reverse=True,
    )

    top_rows = result_rows[:60]
    write_csv(output_dir / "ranking_regras.csv", top_rows, list(top_rows[0].keys()))

    best = top_rows[0]
    best_conds = tuple(
        Condition(
            feature=part.split()[0],
            op=part.split()[1],
            threshold=float(part.split()[2]),
        )
        for part in best["rule_text"].split(" AND ")
    )

    audit_rows: list[dict] = []
    for row in rows:
        matched = match_rule(row, best_conds)
        audit_rows.append(
            {
                "source_tag": row["source_tag"],
                "arquivo": row["arquivo"],
                "caminho": row.get("caminho", ""),
                "classe_manual_num": int(row["classe_manual_num"]),
                "matched_best_rule": int(matched),
                "gordura_pct": value(row, "gordura_pct"),
                "score_final": value(row, "score_final"),
                "score_gordura": value(row, "score_gordura"),
                "roi_1_norm": value(row, "roi_1_norm"),
                "roi_2_norm": value(row, "roi_2_norm"),
                "roi_3_norm": value(row, "roi_3_norm"),
                "roi_4_norm": value(row, "roi_4_norm"),
                "fat_component_count": value(row, "fat_component_count"),
                "fat_largest_component_share": value(row, "fat_largest_component_share"),
            }
        )

    write_csv(output_dir / "audit_best_rule.csv", audit_rows, list(audit_rows[0].keys()))

    with (output_dir / "README.md").open("w", encoding="utf-8") as fp:
        fp.write("# Busca de regra conservadora para classe 6\n\n")
        fp.write(f"- features: `{args.features_csv}`\n")
        fp.write("- universo: classes 04, 05 e 06\n")
        fp.write("- objetivo: encontrar regra simples que capture classe 06 com o menor vazamento possivel em 04/05\n\n")
        fp.write("Melhor regra encontrada:\n")
        fp.write(f"- `{best['rule_text']}`\n")
        fp.write(f"- tp={best['tp']} fp_total={best['fp_total']} fp_c4={best['fp_c4']} fp_c5={best['fp_c5']}\n")
        fp.write(f"- recall_c6={best['recall_c6']} precision_c6={best['precision_c6']}\n")


if __name__ == "__main__":
    main()
