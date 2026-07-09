from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predicoes-csv",
        default="resultados/inferencia_multidia_31-03_01-04_current_relative_warm_100ppd/predicoes.csv",
    )
    parser.add_argument(
        "--features-csv",
        default="resultados/inferencia_multidia_31-03_01-04_current_relative_warm_100ppd/features_extraidas.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/pipeline_especializado_45_6_2026-04-20",
    )
    parser.add_argument("--thr-p5", type=float, default=0.75)
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: list[dict], headers: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def per_class_rows(df: pd.DataFrame, pred_col: str, group_name: str) -> list[dict]:
    rows: list[dict] = []
    for cls in sorted(df["classe_manual_num"].unique()):
        sub = df[df["classe_manual_num"] == cls]
        rows.append(
            {
                "grupo": group_name,
                "classe": int(cls),
                "n": len(sub),
                "acc": round(float((sub[pred_col] == cls).mean()), 6),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    pred = pd.read_csv(args.predicoes_csv)
    feat = pd.read_csv(args.features_csv)
    feature_cols = [c for c in feat.columns if c not in META_COLUMNS]
    missing_from_pred = [c for c in feature_cols if c not in pred.columns]
    df = pred.merge(feat[["caminho"] + missing_from_pred], on="caminho", how="left")

    df["pred_final"] = df["classe_pred_base_svc_num"]
    df["p5_specialist"] = np.nan
    df["promoted_5"] = 0
    df["promoted_6"] = 0

    for holdout in sorted(df["source_tag"].dropna().unique()):
        train_45 = df[(df["source_tag"] != holdout) & (df["classe_manual_num"].isin([4, 5]))].copy()
        test_idx = df.index[df["source_tag"] == holdout]
        test = df.loc[test_idx].copy()

        x_train = train_45[feature_cols].fillna(0.0).to_numpy(dtype=np.float32)
        y_train = train_45["classe_manual_num"].astype(int).to_numpy()
        x_test = test[feature_cols].fillna(0.0).to_numpy(dtype=np.float32)

        specialist_45 = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "logreg",
                    LogisticRegression(
                        max_iter=5000,
                        class_weight={4: 1.0, 5: 10.0},
                        random_state=42,
                    ),
                ),
            ]
        )
        specialist_45.fit(x_train, y_train)
        classes_45 = specialist_45.named_steps["logreg"].classes_.astype(int)
        probs_45 = specialist_45.predict_proba(x_test)
        p5 = probs_45[:, int(np.where(classes_45 == 5)[0][0])]

        df.loc[test_idx, "p5_specialist"] = p5

        # Only allow 4->5 promotion when the ordinal head is already in the upper band.
        promote_5 = (
            test["classe_pred_base_svc_num"].isin([4, 5])
            & test["classe_pred_ordinal_logreg_num"].isin([4, 5])
            & (p5 >= float(args.thr_p5))
        )
        promote_6 = (
            (test["classe_pred_ordinal_logreg_num"] == 5)
            & (test["roi_1_norm"] >= 90.6)
            & (test["roi_4_norm"] >= 50.5)
            & (test["roi_4_norm"] <= 53.5)
        )

        df.loc[test_idx[promote_5], "pred_final"] = 5
        df.loc[test_idx[promote_5], "promoted_5"] = 1
        df.loc[test_idx[promote_6], "pred_final"] = 6
        df.loc[test_idx[promote_6], "promoted_6"] = 1

    summary_rows: list[dict] = []
    class_rows: list[dict] = []
    for group_name in ["TOTAL"] + sorted(df["source_tag"].dropna().unique().tolist()):
        sub = df if group_name == "TOTAL" else df[df["source_tag"] == group_name]
        summary_rows.append(
            {
                "grupo": group_name,
                "modelo": "base_svc_raw",
                "total": len(sub),
                "acc": round(float(accuracy_score(sub["classe_manual_num"], sub["classe_pred_base_svc_num"])), 6),
            }
        )
        summary_rows.append(
            {
                "grupo": group_name,
                "modelo": "base_svc_specialized_45_6",
                "total": len(sub),
                "acc": round(float(accuracy_score(sub["classe_manual_num"], sub["pred_final"])), 6),
            }
        )
        class_rows.extend(per_class_rows(sub, "classe_pred_base_svc_num", f"{group_name}__base_svc_raw"))
        class_rows.extend(per_class_rows(sub, "pred_final", f"{group_name}__base_svc_specialized_45_6"))

    promoted_rows = df[(df["promoted_5"] == 1) | (df["promoted_6"] == 1)].copy()
    promoted_rows = promoted_rows[
        [
            "source_tag",
            "arquivo",
            "caminho",
            "classe_manual_num",
            "classe_pred_base_svc_num",
            "classe_pred_ordinal_logreg_num",
            "pred_final",
            "p5_specialist",
            "promoted_5",
            "promoted_6",
            "score_gordura",
            "roi_1_norm",
            "roi_4_norm",
        ]
    ]

    write_csv(output_dir / "resumo_acc.csv", summary_rows, list(summary_rows[0].keys()))
    write_csv(output_dir / "resumo_por_classe.csv", class_rows, list(class_rows[0].keys()))
    if not promoted_rows.empty:
        write_csv(output_dir / "promocoes.csv", promoted_rows.to_dict(orient="records"), list(promoted_rows.columns))

    with (output_dir / "README.md").open("w", encoding="utf-8") as fp:
        fp.write("# Pipeline especializado 4/5/6\n\n")
        fp.write(f"- predicoes base: `{args.predicoes_csv}`\n")
        fp.write(f"- features: `{args.features_csv}`\n")
        fp.write(f"- limiar p5 specialist: `{args.thr_p5}`\n\n")
        fp.write("Logica:\n")
        fp.write("- parte da base `base_svc_raw`\n")
        fp.write("- treina uma cabeca 4 vs 5 por holdout-source para promover `4/5 -> 5`\n")
        fp.write("- aplica a regra conservadora de `5 -> 6`\n")


if __name__ == "__main__":
    main()
