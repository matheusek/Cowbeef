from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path("/Users/matheusknop/Downloads/Prima Foods")
FEATURES_CSV = ROOT / "resultados" / "classificador_raw_anatomico_fullres_2026-04-15" / "features_raw_anatomico.csv"
OUTPUT_DIR = ROOT / "resultados" / "classificador_blend_stack_raw_fullres_nested_2026-04-15"
PAIR_LIST = [(1, 2), (2, 3), (3, 4), (4, 5)]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def make_svc(probability: bool = True) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(
                    C=2.0,
                    gamma="scale",
                    kernel="rbf",
                    probability=probability,
                    random_state=42,
                ),
            ),
        ]
    )


def make_logreg() -> Pipeline:
    return Pipeline(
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


def multiclass_svc_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    cv_inner: StratifiedKFold,
) -> tuple[np.ndarray, np.ndarray]:
    meta_train = np.zeros((len(X_train), 5), dtype=np.float32)
    for inner_train_idx, inner_val_idx in cv_inner.split(X_train, y_train):
        model = make_svc(probability=True)
        model.fit(X_train[inner_train_idx], y_train[inner_train_idx])
        fold_probs = model.predict_proba(X_train[inner_val_idx])
        fold_classes = model.named_steps["svc"].classes_.astype(int)
        for j, class_value in enumerate(fold_classes):
            meta_train[inner_val_idx, class_value - 1] = fold_probs[:, j]
    final_model = make_svc(probability=True)
    final_model.fit(X_train, y_train)
    test_probs = np.zeros((len(X_test), 5), dtype=np.float32)
    fold_probs = final_model.predict_proba(X_test)
    fold_classes = final_model.named_steps["svc"].classes_.astype(int)
    for j, class_value in enumerate(fold_classes):
        test_probs[:, class_value - 1] = fold_probs[:, j]
    return meta_train, test_probs


def ordinal_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    cv_inner: StratifiedKFold,
    kind: str,
) -> tuple[np.ndarray, np.ndarray]:
    meta_train_gt = np.zeros((len(X_train), 4), dtype=np.float32)
    test_gt = np.zeros((len(X_test), 4), dtype=np.float32)
    for j, thr in enumerate([1, 2, 3, 4]):
        y_bin = (y_train > thr).astype(int)
        for inner_train_idx, inner_val_idx in cv_inner.split(X_train, y_bin):
            model = make_logreg() if kind == "logreg" else make_svc(probability=True)
            model.fit(X_train[inner_train_idx], y_bin[inner_train_idx])
            meta_train_gt[inner_val_idx, j] = model.predict_proba(X_train[inner_val_idx])[:, 1]
        model = make_logreg() if kind == "logreg" else make_svc(probability=True)
        model.fit(X_train, y_bin)
        test_gt[:, j] = model.predict_proba(X_test)[:, 1]

    def gt_to_class(gt_probs: np.ndarray) -> np.ndarray:
        out = gt_probs.copy()
        for i in range(len(out)):
            for k in range(1, 4):
                if out[i, k] > out[i, k - 1]:
                    out[i, k] = out[i, k - 1]
        class_probs = np.zeros((len(out), 5), dtype=np.float32)
        class_probs[:, 0] = 1.0 - out[:, 0]
        class_probs[:, 1] = out[:, 0] - out[:, 1]
        class_probs[:, 2] = out[:, 1] - out[:, 2]
        class_probs[:, 3] = out[:, 2] - out[:, 3]
        class_probs[:, 4] = out[:, 3]
        class_probs = np.clip(class_probs, 0.0, 1.0)
        class_probs /= np.maximum(class_probs.sum(axis=1, keepdims=True), 1e-6)
        return class_probs

    return gt_to_class(meta_train_gt), gt_to_class(test_gt)


def pair_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    cv_inner: StratifiedKFold,
    pair: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    meta_train = np.zeros((len(X_train), 2), dtype=np.float32)
    train_mask = np.isin(y_train, pair)
    X_pair = X_train[train_mask]
    y_pair = y_train[train_mask]
    idx_pair = np.where(train_mask)[0]
    if len(np.unique(y_pair)) < 2:
        return meta_train, np.zeros((len(X_test), 2), dtype=np.float32)
    pair_counts = np.bincount(y_pair, minlength=max(pair) + 1)
    pair_cv = StratifiedKFold(n_splits=min(5, int(min(pair_counts[pair[0]], pair_counts[pair[1]]))), shuffle=True, random_state=42)
    for inner_train_idx, inner_val_idx in pair_cv.split(X_pair, y_pair):
        model = make_svc(probability=True)
        model.fit(X_pair[inner_train_idx], y_pair[inner_train_idx])
        fold_probs = model.predict_proba(X_pair[inner_val_idx])
        fold_classes = model.named_steps["svc"].classes_.astype(int)
        for j, class_value in enumerate(pair):
            class_pos = int(np.where(fold_classes == class_value)[0][0])
            meta_train[idx_pair[inner_val_idx], j] = fold_probs[:, class_pos]
    model = make_svc(probability=True)
    model.fit(X_pair, y_pair)
    test_probs = model.predict_proba(X_test)
    fold_classes = model.named_steps["svc"].classes_.astype(int)
    out_test = np.zeros((len(X_test), 2), dtype=np.float32)
    for j, class_value in enumerate(pair):
        class_pos = int(np.where(fold_classes == class_value)[0][0])
        out_test[:, j] = test_probs[:, class_pos]
    return meta_train, out_test


def five_rest_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    cv_inner: StratifiedKFold,
) -> tuple[np.ndarray, np.ndarray]:
    y_bin = (y_train == 5).astype(int)
    meta_train = np.zeros((len(X_train), 1), dtype=np.float32)
    for inner_train_idx, inner_val_idx in cv_inner.split(X_train, y_bin):
        model = make_svc(probability=True)
        model.fit(X_train[inner_train_idx], y_bin[inner_train_idx])
        meta_train[inner_val_idx, 0] = model.predict_proba(X_train[inner_val_idx])[:, 1]
    model = make_svc(probability=True)
    model.fit(X_train, y_bin)
    test_probs = model.predict_proba(X_test)[:, 1:2]
    return meta_train, test_probs.astype(np.float32)


def build_meta_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    cv_inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    train_parts = []
    test_parts = []

    a, b = multiclass_svc_features(X_train, y_train, X_test, cv_inner)
    train_parts.append(a)
    test_parts.append(b)

    a, b = ordinal_features(X_train, y_train, X_test, cv_inner, "logreg")
    train_parts.append(a)
    test_parts.append(b)

    a, b = ordinal_features(X_train, y_train, X_test, cv_inner, "svc")
    train_parts.append(a)
    test_parts.append(b)

    for pair in PAIR_LIST:
        a, b = pair_features(X_train, y_train, X_test, cv_inner, pair)
        train_parts.append(a)
        test_parts.append(b)

    a, b = five_rest_features(X_train, y_train, X_test, cv_inner)
    train_parts.append(a)
    test_parts.append(b)

    return np.hstack(train_parts).astype(np.float32), np.hstack(test_parts).astype(np.float32)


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

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pred_meta = np.zeros(len(y), dtype=np.int32)
    pred_base = np.zeros(len(y), dtype=np.int32)

    for train_idx, test_idx in outer_cv.split(X, y):
        meta_train_X, meta_test_X = build_meta_features(X[train_idx], y[train_idx], X[test_idx])
        meta_model = Pipeline(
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
        meta_model.fit(meta_train_X, y[train_idx])
        pred_meta[test_idx] = meta_model.predict(meta_test_X)

        # base comparable no vazamento: multiclass svc treinado só no outer train
        base_model = make_svc(probability=True)
        base_model.fit(X[train_idx], y[train_idx])
        pred_base[test_idx] = base_model.predict(X[test_idx])

    results = []
    for name, pred in [("base_svc_outer", pred_base), ("nested_meta_logreg_stack", pred_meta)]:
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

    (OUTPUT_DIR / "README.md").write_text(
        "Stacking aninhado sem vazamento.\n\n"
        "Outer CV:\n"
        "- avalia `base_svc_outer`\n"
        "- avalia `nested_meta_logreg_stack`\n\n"
        "Inner CV dentro de cada outer fold para gerar meta-features:\n"
        "- multiclass `SVC`\n"
        "- ordinal `logreg`\n"
        "- ordinal `SVC`\n"
        "- especialistas `1/2`, `2/3`, `3/4`, `4/5`\n"
        "- detector `5 vs resto`\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
