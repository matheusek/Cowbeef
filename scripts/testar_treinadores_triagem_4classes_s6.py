from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.svm import LinearSVC

import estudar_melhorias_triagem_4classes_s6 as estudo


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "resultados/teste_treinadores_triagem_4classes_s6_2026-06-25"
CLASS_ORDER = estudo.CLASS_ORDER
SEEDS = (3, 7, 11, 17, 23, 31, 42, 53, 67, 79)


@dataclass(frozen=True)
class LinearBundle:
    classes: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray


def make_model(trainer: str, seed: int):
    if trainer == "sgd_log_loss":
        return SGDClassifier(
            loss="log_loss",
            alpha=1e-4,
            class_weight="balanced",
            max_iter=4000,
            tol=1e-3,
            random_state=seed,
        )
    if trainer == "logreg_lbfgs_c1":
        return LogisticRegression(
            C=1.0,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=3000,
            random_state=seed,
        )
    if trainer == "logreg_lbfgs_c03":
        return LogisticRegression(
            C=0.3,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=3000,
            random_state=seed,
        )
    if trainer == "logreg_lbfgs_c3":
        return LogisticRegression(
            C=3.0,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=3000,
            random_state=seed,
        )
    if trainer == "linear_svc_c1":
        return LinearSVC(C=1.0, class_weight="balanced", max_iter=12000, random_state=seed)
    if trainer == "ridge":
        return RidgeClassifier(alpha=1.0, class_weight="balanced")
    raise ValueError(trainer)


def ordered_bundle(model) -> LinearBundle:
    classes = np.asarray(model.classes_).astype("<U2")
    coef = np.asarray(model.coef_, dtype=np.float32)
    intercept = np.asarray(model.intercept_, dtype=np.float32)
    if coef.shape[0] == 1 and len(classes) == 2:
        coef = np.concatenate([-coef, coef], axis=0)
        intercept = np.concatenate([-intercept, intercept], axis=0)
    order_idx = [int(np.where(classes == label)[0][0]) for label in CLASS_ORDER]
    return LinearBundle(
        classes=np.asarray(CLASS_ORDER, dtype="<U2"),
        coef=coef[order_idx].astype(np.float32),
        intercept=intercept[order_idx].astype(np.float32),
    )


def predict_scores(bundle: LinearBundle, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = (X @ bundle.coef.T) + bundle.intercept
    pred_idx = np.argmax(scores, axis=1)
    pred = bundle.classes[pred_idx].astype("<U2")
    return pred, scores.astype(np.float32)


def fit_bundle(X: np.ndarray, y: np.ndarray, trainer: str, seed: int) -> LinearBundle:
    model = make_model(trainer, seed)
    model.fit(X, y)
    return ordered_bundle(model)


def margins(scores: np.ndarray) -> np.ndarray:
    ordered = np.sort(scores, axis=1)
    return (ordered[:, -1] - ordered[:, -2]).astype(np.float32)


def metric_row(
    variant: str,
    trainer: str,
    seed: int,
    y_true: np.ndarray,
    pred: np.ndarray,
    score: np.ndarray,
    train_n: int,
    test_n: int,
) -> dict[str, object]:
    crit = estudo.critical_counts(y_true, pred)
    margin_values = margins(score)
    return {
        "variant": variant,
        "trainer": trainer,
        "seed": seed,
        "train_n": train_n,
        "test_n": test_n,
        "acc": float(np.mean(y_true == pred)),
        "macro_f1": estudo.macro_f1(y_true, pred),
        **crit,
        "margin_median": float(np.median(margin_values)),
        "margin_p10": float(np.percentile(margin_values, 10)),
    }


def evaluate_split(items, variant: str, trainer: str, seed: int) -> dict[str, object]:
    train_items, test_items = estudo.split_items(items, seed)
    X_train, y_train = estudo.extract_matrix(train_items, variant)
    X_test, y_test = estudo.extract_matrix(test_items, variant)
    X_train_n, mean, scale = estudo.normalize_fit(X_train)
    X_test_n = estudo.normalize_apply(X_test, mean, scale)
    bundle = fit_bundle(X_train_n, y_train, trainer, seed)
    pred, score = predict_scores(bundle, X_test_n)
    return metric_row(variant, trainer, seed, y_test, pred, score, len(train_items), len(test_items))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_eval(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["variant"], row["trainer"])].append(row)
    metrics = [
        "acc",
        "macro_f1",
        "cecd_para_cv",
        "cecd_para_sc",
        "cv_para_cecd",
        "sc_para_carcaca",
        "margin_median",
        "margin_p10",
    ]
    out: list[dict[str, object]] = []
    for (variant, trainer), group in sorted(grouped.items()):
        rec: dict[str, object] = {"variant": variant, "trainer": trainer, "n_splits": len(group)}
        for metric in metrics:
            vals = np.asarray([float(row[metric]) for row in group], dtype=np.float32)
            rec[f"{metric}_mean"] = f"{float(vals.mean()):.6f}"
            rec[f"{metric}_max"] = f"{float(vals.max()):.6f}"
        out.append(rec)
    return out


def predict_hard(items, variant: str, trainer: str, seed: int, hard_paths: list[Path]) -> list[dict[str, object]]:
    X, y = estudo.extract_matrix(items, variant)
    Xn, mean, scale = estudo.normalize_fit(X)
    bundle = fit_bundle(Xn, y, trainer, seed)
    Xh = np.stack([estudo.feature(path, variant) for path in hard_paths]).astype(np.float32)
    Xh_n = estudo.normalize_apply(Xh, mean, scale)
    pred, score = predict_scores(bundle, Xh_n)
    margin_values = margins(score)
    rows = []
    for idx, path in enumerate(hard_paths, start=1):
        score_map = {f"score_{label.lower()}": float(score[idx - 1, label_idx]) for label_idx, label in enumerate(CLASS_ORDER)}
        rows.append(
            {
                "idx": idx,
                "arquivo": str(path),
                "variant": variant,
                "trainer": trainer,
                "seed": seed,
                "pred": str(pred[idx - 1]),
                "margin": float(margin_values[idx - 1]),
                **score_map,
            }
        )
    return rows


def summarize_hard(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["variant"], row["trainer"], row["seed"])].append(row)
    out: list[dict[str, object]] = []
    for (variant, trainer, seed), group in sorted(grouped.items()):
        counter = Counter(str(row["pred"]) for row in group)
        margins_arr = np.asarray([float(row["margin"]) for row in group], dtype=np.float32)
        out.append(
            {
                "variant": variant,
                "trainer": trainer,
                "seed": seed,
                **{f"pred_{label}": counter.get(label, 0) for label in CLASS_ORDER},
                "margin_median": f"{float(np.median(margins_arr)):.6f}",
                "margin_p10": f"{float(np.percentile(margins_arr, 10)):.6f}",
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    items = estudo.load_items()
    hard_paths = sorted(estudo.HARD_DIR.glob("*.png"))
    variants = ["baseline", "baseline_norm_shape"]
    trainers = [
        "sgd_log_loss",
        "logreg_lbfgs_c1",
        "logreg_lbfgs_c03",
        "logreg_lbfgs_c3",
        "linear_svc_c1",
        "ridge",
    ]

    eval_rows: list[dict[str, object]] = []
    for variant in variants:
        for trainer in trainers:
            for seed in SEEDS:
                print(f"[EVAL] {variant} {trainer} seed={seed}", flush=True)
                eval_rows.append(evaluate_split(items, variant, trainer, seed))
    eval_fields = [
        "variant",
        "trainer",
        "seed",
        "train_n",
        "test_n",
        "acc",
        "macro_f1",
        "cecd_para_cv",
        "cecd_para_sc",
        "cv_para_cecd",
        "sc_para_carcaca",
        "margin_median",
        "margin_p10",
    ]
    write_csv(args.output_dir / "avaliacao_treinadores_repeated_group_split.csv", eval_rows, eval_fields)
    summary = summarize_eval(eval_rows)
    write_csv(args.output_dir / "resumo_avaliacao_treinadores.csv", summary, list(summary[0].keys()))

    hard_rows: list[dict[str, object]] = []
    for variant in variants:
        for trainer in trainers:
            for seed in (42, 999):
                print(f"[HARD] {variant} {trainer} seed={seed}", flush=True)
                hard_rows.extend(predict_hard(items, variant, trainer, seed, hard_paths))
    hard_fields = [
        "idx",
        "arquivo",
        "variant",
        "trainer",
        "seed",
        "pred",
        "margin",
        "score_sc",
        "score_ce",
        "score_cd",
        "score_cv",
    ]
    write_csv(args.output_dir / "predicoes_79_conflitos_treinadores.csv", hard_rows, hard_fields)
    hard_summary = summarize_hard(hard_rows)
    write_csv(args.output_dir / "resumo_predicoes_79_conflitos_treinadores.csv", hard_summary, list(hard_summary[0].keys()))

    with (args.output_dir / "README.txt").open("w", encoding="utf-8") as fp:
        fp.write("Teste de treinadores lineares exportaveis para runtime numpy.\n")
        fp.write("Nao altera models/ nem runtime.\n")
        fp.write("Treino offline usa sklearn; inferencia candidata pode ser coef/intercept em npz.\n")
        fp.write("Sem espelhamento geometrico.\n")
    print(args.output_dir)


if __name__ == "__main__":
    main()
