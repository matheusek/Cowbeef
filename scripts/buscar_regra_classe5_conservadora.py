from __future__ import annotations

import argparse
import csv
import itertools
from dataclasses import dataclass
from pathlib import Path


FEATURES = [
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
        "--predicoes-csv",
        default="resultados/inferencia_multidia_31-03_01-04_current_relative_warm_100ppd/predicoes.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/regra_classe5_conservadora_2026-04-20",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open("r", newline="", encoding="utf-8")))


def value(row: dict, feature: str) -> float:
    return float(row.get(feature, 0.0) or 0.0)


def match_condition(row: dict, cond: Condition) -> bool:
    val = value(row, cond.feature)
    if cond.op == ">=":
        return val >= cond.threshold
    if cond.op == "<=":
        return val <= cond.threshold
    raise ValueError(cond.op)


def match_rule(row: dict, conds: tuple[Condition, ...]) -> bool:
    return all(match_condition(row, cond) for cond in conds)


def write_csv(path: Path, rows: list[dict], headers: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    feat_rows = {row["caminho"]: row for row in load_csv(Path(args.features_csv))}
    pred_rows = load_csv(Path(args.predicoes_csv))

    rows: list[dict] = []
    for pred in pred_rows:
        row = dict(pred)
        row.update(feat_rows.get(pred["caminho"], {}))
        cls = int(row["classe_manual_num"])
        if cls not in {4, 5}:
            continue
        rows.append(row)

    pos = [row for row in rows if int(row["classe_manual_num"]) == 5]
    neg = [row for row in rows if int(row["classe_manual_num"]) == 4]

    candidate_conditions: list[Condition] = []
    for feature in FEATURES:
        pos_values = sorted({value(row, feature) for row in pos})
        for thr in pos_values:
            candidate_conditions.append(Condition(feature, ">=", thr))
            candidate_conditions.append(Condition(feature, "<=", thr))

    ranking_rows: list[dict] = []
    seen: set[tuple[str, ...]] = set()
    for rule_len in [1, 2, 3]:
        for conds in itertools.combinations(candidate_conditions, rule_len):
            key = tuple(sorted(cond.to_text() for cond in conds))
            if key in seen:
                continue
            seen.add(key)
            tp_rows = [row for row in pos if match_rule(row, conds)]
            fp_rows = [row for row in neg if match_rule(row, conds)]
            recall = len(tp_rows) / len(pos)
            precision = len(tp_rows) / max(len(tp_rows) + len(fp_rows), 1)
            score = (8.0 * recall) + (4.0 * precision) - (0.06 * len(fp_rows))
            ranking_rows.append(
                {
                    "rule_len": rule_len,
                    "rule_text": " AND ".join(cond.to_text() for cond in conds),
                    "tp": len(tp_rows),
                    "fp_total": len(fp_rows),
                    "recall_c5": round(recall, 6),
                    "precision_c5": round(precision, 6),
                    "score": round(score, 6),
                }
            )

    ranking_rows.sort(
        key=lambda row: (
            row["tp"],
            -row["fp_total"],
            row["precision_c5"],
            row["score"],
        ),
        reverse=True,
    )
    top_rows = ranking_rows[:60]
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
        audit_rows.append(
            {
                "source_tag": row["source_tag"],
                "arquivo": row["arquivo"],
                "caminho": row["caminho"],
                "classe_manual_num": int(row["classe_manual_num"]),
                "pred_base_svc": int(row["classe_pred_base_svc_num"]),
                "pred_hybrid": int(row["classe_pred_hybrid_num"]),
                "pred_ordinal": int(row["classe_pred_ordinal_logreg_num"]),
                "matched_best_rule": int(match_rule(row, best_conds)),
                **{feature: value(row, feature) for feature in FEATURES},
            }
        )
    write_csv(output_dir / "audit_best_rule.csv", audit_rows, list(audit_rows[0].keys()))

    with (output_dir / "README.md").open("w", encoding="utf-8") as fp:
        fp.write("# Busca de regra conservadora para classe 5\n\n")
        fp.write(f"- features: `{args.features_csv}`\n")
        fp.write(f"- predicoes: `{args.predicoes_csv}`\n")
        fp.write("- universo: classes 04 e 05\n")
        fp.write("- objetivo: promover alguns 04 para 05 com o menor vazamento possivel\n\n")
        fp.write("Melhor regra encontrada:\n")
        fp.write(f"- `{best['rule_text']}`\n")
        fp.write(f"- tp={best['tp']} fp_total={best['fp_total']}\n")
        fp.write(f"- recall_c5={best['recall_c5']} precision_c5={best['precision_c5']}\n")


if __name__ == "__main__":
    main()
