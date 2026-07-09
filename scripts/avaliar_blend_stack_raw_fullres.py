from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path("/Users/matheusknop/Downloads/Prima Foods")
FEATURES_CSV = ROOT / "resultados" / "classificador_raw_anatomico_fullres_2026-04-15" / "features_raw_anatomico.csv"
OUTPUT_DIR = ROOT / "resultados" / "classificador_blend_stack_raw_fullres_2026-04-15"
PAIR_LIST = [(1, 2), (2, 3), (3, 4), (4, 5)]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def multiclass_svc_oof(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs = np.zeros((len(y), 5), dtype=np.float32)
    for train_idx, test_idx in cv.split(X, y):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svc", SVC(C=2.0, gamma="scale", kernel="rbf", probability=True, random_state=42)),
            ]
        )
        pipe.fit(X[train_idx], y[train_idx])
        fold_probs = pipe.predict_proba(X[test_idx])
        fold_classes = pipe.named_steps["svc"].classes_.astype(int)
        for j, class_value in enumerate(fold_classes):
            probs[test_idx, class_value - 1] = fold_probs[:, j]
    pred = np.argmax(probs, axis=1) + 1
    return pred.astype(np.int32), probs


def ordinal_oof(X: np.ndarray, y: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs_gt = np.zeros((len(y), 4), dtype=np.float32)
    for train_idx, test_idx in cv.split(X, y):
        for j, thr in enumerate([1, 2, 3, 4]):
            yy = (y[train_idx] > thr).astype(int)
            if kind == "logreg":
                pipe = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "clf",
                            LogisticRegression(
                                solver="lbfgs",
                                class_weight="balanced",
                                max_iter=4000,
                                random_state=42,
                            ),
                        ),
                    ]
                )
            elif kind == "svc":
                pipe = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "svc",
                            SVC(
                                C=2.0,
                                gamma="scale",
                                kernel="rbf",
                                probability=True,
                                random_state=42,
                            ),
                        ),
                    ]
                )
            else:
                raise ValueError(kind)
            pipe.fit(X[train_idx], yy)
            probs_gt[test_idx, j] = pipe.predict_proba(X[test_idx])[:, 1]

    for i in range(len(y)):
        for j in range(1, 4):
            if probs_gt[i, j] > probs_gt[i, j - 1]:
                probs_gt[i, j] = probs_gt[i, j - 1]

    class_probs = np.zeros((len(y), 5), dtype=np.float32)
    class_probs[:, 0] = 1.0 - probs_gt[:, 0]
    class_probs[:, 1] = probs_gt[:, 0] - probs_gt[:, 1]
    class_probs[:, 2] = probs_gt[:, 1] - probs_gt[:, 2]
    class_probs[:, 3] = probs_gt[:, 2] - probs_gt[:, 3]
    class_probs[:, 4] = probs_gt[:, 3]
    class_probs = np.clip(class_probs, 0.0, 1.0)
    class_probs /= np.maximum(class_probs.sum(axis=1, keepdims=True), 1e-6)
    pred = np.argmax(class_probs, axis=1) + 1
    return pred.astype(np.int32), class_probs


def pair_oof(X: np.ndarray, y: np.ndarray, pair: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs = np.zeros((len(y), 2), dtype=np.float32)
    mask_pair = np.isin(y, pair)
    y_pair = y[mask_pair]
    X_pair = X[mask_pair]
    idx_pair = np.where(mask_pair)[0]
    for train_local_idx, test_local_idx in cv.split(X_pair, y_pair):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svc",
                    SVC(
                        C=2.0,
                        gamma="scale",
                        kernel="rbf",
                        probability=True,
                        random_state=42,
                    ),
                ),
            ]
        )
        pipe.fit(X_pair[train_local_idx], y_pair[train_local_idx])
        fold_probs = pipe.predict_proba(X_pair[test_local_idx])
        fold_classes = pipe.named_steps["svc"].classes_.astype(int)
        global_test_idx = idx_pair[test_local_idx]
        for j, class_value in enumerate(pair):
            class_pos = int(np.where(fold_classes == class_value)[0][0])
            probs[global_test_idx, j] = fold_probs[:, class_pos]
    pred = np.zeros(len(y), dtype=np.int32)
    pred_pair = np.where(probs[:, 0] >= probs[:, 1], pair[0], pair[1])
    pred[mask_pair] = pred_pair[mask_pair]
    return pred, probs


def five_rest_oof(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs = np.zeros(len(y), dtype=np.float32)
    yy_all = (y == 5).astype(np.int32)
    for train_idx, test_idx in cv.split(X, yy_all):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svc",
                    SVC(
                        C=2.0,
                        gamma="scale",
                        kernel="rbf",
                        probability=True,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )
        pipe.fit(X[train_idx], yy_all[train_idx])
        probs[test_idx] = pipe.predict_proba(X[test_idx])[:, 1]
    return probs


def evaluate(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, dict[int, float], np.ndarray]:
    acc = float(accuracy_score(y, pred))
    macro_f1 = float(f1_score(y, pred, average="macro"))
    per_class = {}
    for class_value in [1, 2, 3, 4, 5]:
        mask = y == class_value
        per_class[class_value] = float(np.mean(pred[mask] == y[mask])) if np.any(mask) else 0.0
    conf = confusion_matrix(y, pred, labels=[1, 2, 3, 4, 5])
    return acc, macro_f1, per_class, conf


def save_conf(path: Path, conf: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["classe_real", "pred_1", "pred_2", "pred_3", "pred_4", "pred_5"])
        for idx, class_value in enumerate([1, 2, 3, 4, 5]):
            writer.writerow([class_value, *conf[idx].tolist()])


def main() -> None:
    ensure_dir(OUTPUT_DIR)
    rows = list(csv.DictReader(FEATURES_CSV.open(newline="", encoding="utf-8")))
    feature_names = [k for k in rows[0].keys() if k not in {"arquivo", "classe_manual_num", "triagem_sigla", "classe_pred_regra_num"}]
    X = np.asarray([[float(r[k]) for k in feature_names] for r in rows], dtype=np.float32)
    y = np.asarray([int(r["classe_manual_num"]) for r in rows], dtype=np.int32)

    base_pred, base_probs = multiclass_svc_oof(X, y)
    ord_log_pred, ord_log_probs = ordinal_oof(X, y, "logreg")
    ord_svc_pred, ord_svc_probs = ordinal_oof(X, y, "svc")
    pair_features = []
    for pair in PAIR_LIST:
        _, pair_probs = pair_oof(X, y, pair)
        pair_features.append(pair_probs)
    five_rest = five_rest_oof(X, y).reshape(-1, 1)

    meta_X = np.hstack(
        [
            base_probs,
            ord_log_probs,
            ord_svc_probs,
            *pair_features,
            five_rest,
        ]
    ).astype(np.float32)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    meta_logreg = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    solver="lbfgs",
                    class_weight="balanced",
                    max_iter=4000,
                    random_state=42,
                ),
            ),
        ]
    )
    meta_rf = RandomForestClassifier(
        n_estimators=600,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    pred_meta_logreg = cross_val_predict(meta_logreg, meta_X, y, cv=cv, method="predict")
    pred_meta_rf = cross_val_predict(meta_rf, meta_X, y, cv=cv, method="predict")

    results = []
    for name, pred in [
        ("base_svc_raw", base_pred),
        ("meta_logreg_stack", pred_meta_logreg),
        ("meta_rf_stack", pred_meta_rf),
    ]:
        acc, macro_f1, per_class, conf = evaluate(y, pred)
        results.append((name, pred, acc, macro_f1, per_class, conf))

    with (OUTPUT_DIR / "resumo.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["modelo", "acc", "macro_f1", "acc_c1", "acc_c2", "acc_c3", "acc_c4", "acc_c5"])
        for name, _, acc, macro_f1, per_class, _ in results:
            writer.writerow(
                [
                    name,
                    f"{acc:.4f}",
                    f"{macro_f1:.4f}",
                    f"{per_class[1]:.4f}",
                    f"{per_class[2]:.4f}",
                    f"{per_class[3]:.4f}",
                    f"{per_class[4]:.4f}",
                    f"{per_class[5]:.4f}",
                ]
            )
    for name, _, _, _, _, conf in results:
        save_conf(OUTPUT_DIR / f"matriz_{name}.csv", conf)

    with (OUTPUT_DIR / "README.md").open("w", encoding="utf-8") as fp:
        fp.write(
            "Blend stack sobre o melhor conjunto de features cruas.\n\n"
            "Entradas do meta-modelo:\n"
            "- probabilidades OOF do multiclasses `SVC`\n"
            "- probabilidades OOF do ordinal `logreg`\n"
            "- probabilidades OOF do ordinal `SVC`\n"
            "- especialistas binários `1/2`, `2/3`, `3/4`, `4/5`\n"
            "- detector `5 vs resto`\n\n"
            "Saídas avaliadas:\n"
            "- `base_svc_raw`\n"
            "- `meta_logreg_stack`\n"
            "- `meta_rf_stack`\n"
        )


if __name__ == "__main__":
    main()
