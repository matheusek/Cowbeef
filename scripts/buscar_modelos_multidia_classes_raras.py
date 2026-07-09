from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


BASE_SOURCE_TAG = "02-04 - OK"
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
VALID_CLASSES = {1, 2, 3, 4, 5, 6}


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    model_kind: str
    class_weight: str | dict[int, float]
    oversample_targets: dict[int, int]
    boost_5: float = 1.0
    boost_6: float = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-train-csv",
        default="resultados/classificador_raw_anatomico_fullres_2026-04-15/features_raw_anatomico.csv",
    )
    parser.add_argument(
        "--extra-features-csv",
        default="resultados/inferencia_multidia_31-03_01-04_current_relative_warm_100ppd/features_extraidas.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/busca_modelos_multidia_current_relative_warm_rare_2026-04-20",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open("r", newline="", encoding="utf-8")))


def normalize_base_rows(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for row in rows:
        classe = int(row["classe_manual_num"])
        if classe not in {1, 2, 3, 4, 5}:
            continue
        row2 = dict(row)
        row2["source_tag"] = BASE_SOURCE_TAG
        row2["source_root"] = "resultados/classificador_raw_anatomico_fullres_2026-04-15/features_raw_anatomico.csv"
        row2.setdefault("classe_manual_texto", "")
        row2.setdefault("caminho", "")
        row2.setdefault("classe_manual_pasta", "")
        out.append(row2)
    return out


def normalize_extra_rows(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for row in rows:
        classe = int(row["classe_manual_num"])
        if classe not in VALID_CLASSES:
            continue
        out.append(dict(row))
    return out


def feature_names_from_rows(*row_groups: list[dict]) -> list[str]:
    keys: set[str] = set()
    for rows in row_groups:
        for row in rows:
            keys.update(row.keys())
    return sorted(key for key in keys if key not in META_COLUMNS)


def build_matrix(rows: list[dict], feature_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(
        [[float(row.get(name, 0.0) or 0.0) for name in feature_names] for row in rows],
        dtype=np.float32,
    )
    y = np.asarray([int(row["classe_manual_num"]) for row in rows], dtype=np.int32)
    return x, y


def oversample_rows(rows: list[dict], targets: dict[int, int], seed: int = 20260420) -> list[dict]:
    if not targets:
        return [dict(row) for row in rows]
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_class[int(row["classe_manual_num"])].append(row)
    out: list[dict] = []
    for class_value, bucket in sorted(by_class.items()):
        out.extend(dict(row) for row in bucket)
        target = int(targets.get(class_value, len(bucket)))
        if not bucket or len(bucket) >= target:
            continue
        picks = rng.integers(0, len(bucket), size=target - len(bucket))
        out.extend(dict(bucket[int(idx)]) for idx in picks)
    return out


def build_model(spec: CandidateSpec) -> Pipeline:
    if spec.model_kind == "svc":
        model = SVC(
            C=2.0,
            gamma="scale",
            kernel="rbf",
            probability=True,
            class_weight=spec.class_weight,
            random_state=42,
        )
    elif spec.model_kind == "svc_c4":
        model = SVC(
            C=4.0,
            gamma="scale",
            kernel="rbf",
            probability=True,
            class_weight=spec.class_weight,
            random_state=42,
        )
    elif spec.model_kind == "logreg":
        model = LogisticRegression(
            max_iter=5000,
            class_weight=spec.class_weight,
            multi_class="multinomial",
            random_state=42,
        )
    else:
        raise ValueError(f"model_kind invalido: {spec.model_kind}")
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def predict_with_boost(model: Pipeline, x_test: np.ndarray, boost_5: float, boost_6: float) -> np.ndarray:
    probs = model.predict_proba(x_test)
    classes = model.named_steps["model"].classes_.astype(int)
    probs_adj = probs.copy()
    if 5 in classes and boost_5 != 1.0:
        probs_adj[:, int(np.where(classes == 5)[0][0])] *= float(boost_5)
    if 6 in classes and boost_6 != 1.0:
        probs_adj[:, int(np.where(classes == 6)[0][0])] *= float(boost_6)
    probs_adj /= np.clip(probs_adj.sum(axis=1, keepdims=True), 1e-9, None)
    return classes[np.argmax(probs_adj, axis=1)]


def per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> dict[int, float]:
    out: dict[int, float] = {}
    for class_value in sorted(set(y_true.tolist())):
        mask = y_true == class_value
        out[class_value] = float(np.mean(y_pred[mask] == class_value))
    return out


def score_candidate(acc: float, per_class: dict[int, float]) -> tuple[float, float, float]:
    macro_234 = float(np.mean([per_class.get(cls, 0.0) for cls in [2, 3, 4] if cls in per_class]))
    high_values = [per_class.get(cls, 0.0) for cls in [5, 6] if cls in per_class]
    macro_56 = float(np.mean(high_values)) if high_values else 0.0
    score_rare = acc + (2.0 * macro_234) + (4.0 * macro_56)
    return round(score_rare, 6), round(macro_234, 6), round(macro_56, 6)


def write_csv(path: Path, rows: list[dict], headers: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def candidate_specs() -> list[CandidateSpec]:
    rare_weights = {1: 1.0, 2: 1.2, 3: 1.2, 4: 1.2, 5: 8.0, 6: 12.0}
    rare_weights_strong = {1: 1.0, 2: 1.2, 3: 1.2, 4: 1.2, 5: 10.0, 6: 14.0}
    return [
        CandidateSpec("svc_bal", "svc", "balanced", {}),
        CandidateSpec("svc_wrare", "svc", rare_weights, {}),
        CandidateSpec("svc_wrare_c4", "svc_c4", rare_weights_strong, {}),
        CandidateSpec("log_bal", "logreg", "balanced", {}),
        CandidateSpec("log_wrare", "logreg", rare_weights, {}),
        CandidateSpec("svc_bal_aug80", "svc", "balanced", {5: 80, 6: 40}),
        CandidateSpec("svc_wrare_aug80", "svc", rare_weights, {5: 80, 6: 40}),
        CandidateSpec("svc_wrare_aug120", "svc", rare_weights, {5: 120, 6: 60}),
        CandidateSpec("log_bal_aug80", "logreg", "balanced", {5: 80, 6: 40}),
        CandidateSpec("log_wrare_aug80", "logreg", rare_weights, {5: 80, 6: 40}),
    ]


def evaluate_holdouts(
    base_rows: list[dict],
    extra_rows: list[dict],
    feature_names: list[str],
    output_dir: Path,
) -> tuple[list[dict], list[dict]]:
    holdout_rows: list[dict] = []
    ranking_rows: list[dict] = []
    by_candidate: dict[str, list[dict]] = defaultdict(list)

    for holdout_source in sorted({row["source_tag"] for row in extra_rows}):
        train_extra = [row for row in extra_rows if row["source_tag"] != holdout_source]
        test_rows = [row for row in extra_rows if row["source_tag"] == holdout_source]
        x_test, y_test = build_matrix(test_rows, feature_names)

        for spec in candidate_specs():
            train_rows = base_rows + oversample_rows(train_extra, spec.oversample_targets)
            x_train, y_train = build_matrix(train_rows, feature_names)
            model = build_model(spec)
            model.fit(x_train, y_train)
            y_pred = predict_with_boost(model, x_test, spec.boost_5, spec.boost_6)
            acc = float(accuracy_score(y_test, y_pred))
            macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
            per_class = per_class_accuracy(y_test, y_pred)
            score_rare, macro_234, macro_56 = score_candidate(acc, per_class)
            row = {
                "holdout_source": holdout_source,
                "candidate": spec.name,
                "total": len(test_rows),
                "acc": round(acc, 6),
                "macro_f1": round(macro_f1, 6),
                "score_rare": score_rare,
                "macro_234": macro_234,
                "macro_56": macro_56,
                "acc_c1": round(per_class.get(1, 0.0), 6),
                "acc_c2": round(per_class.get(2, 0.0), 6),
                "acc_c3": round(per_class.get(3, 0.0), 6),
                "acc_c4": round(per_class.get(4, 0.0), 6),
                "acc_c5": round(per_class.get(5, 0.0), 6),
                "acc_c6": round(per_class.get(6, 0.0), 6),
            }
            holdout_rows.append(row)
            by_candidate[spec.name].append(row)

    for candidate, rows in sorted(by_candidate.items()):
        ranking_rows.append(
            {
                "candidate": candidate,
                "mean_acc": round(float(np.mean([row["acc"] for row in rows])), 6),
                "mean_macro_f1": round(float(np.mean([row["macro_f1"] for row in rows])), 6),
                "mean_score_rare": round(float(np.mean([row["score_rare"] for row in rows])), 6),
                "mean_macro_234": round(float(np.mean([row["macro_234"] for row in rows])), 6),
                "mean_macro_56": round(float(np.mean([row["macro_56"] for row in rows])), 6),
                "mean_acc_c1": round(float(np.mean([row["acc_c1"] for row in rows])), 6),
                "mean_acc_c2": round(float(np.mean([row["acc_c2"] for row in rows])), 6),
                "mean_acc_c3": round(float(np.mean([row["acc_c3"] for row in rows])), 6),
                "mean_acc_c4": round(float(np.mean([row["acc_c4"] for row in rows])), 6),
                "mean_acc_c5": round(float(np.mean([row["acc_c5"] for row in rows])), 6),
                "mean_acc_c6": round(float(np.mean([row["acc_c6"] for row in rows])), 6),
            }
        )

    write_csv(output_dir / "resumo_holdouts.csv", holdout_rows, list(holdout_rows[0].keys()))
    write_csv(output_dir / "ranking_candidatos.csv", ranking_rows, list(ranking_rows[0].keys()))
    return holdout_rows, ranking_rows


def train_and_score_all_sources(
    base_rows: list[dict],
    extra_rows: list[dict],
    feature_names: list[str],
    spec: CandidateSpec,
) -> tuple[list[dict], dict]:
    train_rows = base_rows + oversample_rows(extra_rows, spec.oversample_targets)
    x_train, y_train = build_matrix(train_rows, feature_names)
    x_eval, y_eval = build_matrix(extra_rows, feature_names)
    model = build_model(spec)
    model.fit(x_train, y_train)
    y_pred = predict_with_boost(model, x_eval, spec.boost_5, spec.boost_6)
    probs = model.predict_proba(x_eval)
    classes = model.named_steps["model"].classes_.astype(int)

    pred_rows: list[dict] = []
    for row, pred, prob_row in zip(extra_rows, y_pred.tolist(), probs.tolist()):
        top_idx = int(np.argmax(prob_row))
        pred_rows.append(
            {
                "source_tag": row["source_tag"],
                "arquivo": row["arquivo"],
                "caminho": row.get("caminho", ""),
                "classe_manual_num": int(row["classe_manual_num"]),
                "pred_num": int(pred),
                "pred_model_top_num": int(classes[top_idx]),
                "pred_model_top_prob": round(float(prob_row[top_idx]), 6),
            }
        )

    acc = float(accuracy_score(y_eval, y_pred))
    macro_f1 = float(f1_score(y_eval, y_pred, average="macro"))
    per_class = per_class_accuracy(y_eval, y_pred)
    score_rare, macro_234, macro_56 = score_candidate(acc, per_class)
    summary = {
        "candidate": spec.name,
        "total": len(extra_rows),
        "acc_in_sample": round(acc, 6),
        "macro_f1_in_sample": round(macro_f1, 6),
        "score_rare_in_sample": score_rare,
        "macro_234_in_sample": macro_234,
        "macro_56_in_sample": macro_56,
        "acc_c1": round(per_class.get(1, 0.0), 6),
        "acc_c2": round(per_class.get(2, 0.0), 6),
        "acc_c3": round(per_class.get(3, 0.0), 6),
        "acc_c4": round(per_class.get(4, 0.0), 6),
        "acc_c5": round(per_class.get(5, 0.0), 6),
        "acc_c6": round(per_class.get(6, 0.0), 6),
    }
    return pred_rows, summary


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    base_rows = normalize_base_rows(load_rows(Path(args.base_train_csv)))
    extra_rows = normalize_extra_rows(load_rows(Path(args.extra_features_csv)))
    feature_names = feature_names_from_rows(base_rows, extra_rows)

    _, ranking_rows = evaluate_holdouts(base_rows, extra_rows, feature_names, output_dir)
    by_name = {spec.name: spec for spec in candidate_specs()}
    best_overall = max(ranking_rows, key=lambda row: (row["mean_acc"], row["mean_macro_f1"], row["mean_score_rare"]))
    best_rare = max(ranking_rows, key=lambda row: (row["mean_score_rare"], row["mean_macro_56"], row["mean_acc"]))

    final_rows: list[dict] = []
    for label, picked in [("best_overall", best_overall), ("best_rare", best_rare)]:
        spec = by_name[picked["candidate"]]
        pred_rows, summary = train_and_score_all_sources(base_rows, extra_rows, feature_names, spec)
        write_csv(output_dir / f"predicoes_{label}.csv", pred_rows, list(pred_rows[0].keys()))
        summary_row = dict(summary)
        summary_row["selection_label"] = label
        final_rows.append(summary_row)

    write_csv(output_dir / "resumo_finais.csv", final_rows, list(final_rows[0].keys()))

    with (output_dir / "README.md").open("w", encoding="utf-8") as fp:
        fp.write("# Busca de modelos multidia com foco em classes raras\n\n")
        fp.write("Entradas:\n")
        fp.write(f"- base treino: `{args.base_train_csv}`\n")
        fp.write(f"- features extras: `{args.extra_features_csv}`\n\n")
        fp.write("Saidas:\n")
        fp.write("- `resumo_holdouts.csv`: resultado de cada candidato por dia holdout\n")
        fp.write("- `ranking_candidatos.csv`: medias por candidato\n")
        fp.write("- `predicoes_best_overall.csv`: treino em todas as fontes do melhor por acuracia media\n")
        fp.write("- `predicoes_best_rare.csv`: treino em todas as fontes do melhor por score raro\n")
        fp.write("- `resumo_finais.csv`: metricas in-sample dos dois vencedores\n")


if __name__ == "__main__":
    main()
