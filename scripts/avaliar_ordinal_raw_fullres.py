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
OUTPUT_DIR = ROOT / "resultados" / "classificador_ordinal_raw_fullres_2026-04-15"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def fit_ordinal_oof(X: np.ndarray, y: np.ndarray, model_kind: str) -> tuple[np.ndarray, np.ndarray]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs = np.zeros((len(y), 4), dtype=np.float32)
    for train_idx, test_idx in cv.split(X, y):
        for j, thr in enumerate([1, 2, 3, 4]):
            yy = (y[train_idx] > thr).astype(int)
            if model_kind == "logreg":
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
            elif model_kind == "svc":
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
                raise ValueError(model_kind)
            pipe.fit(X[train_idx], yy)
            probs[test_idx, j] = pipe.predict_proba(X[test_idx])[:, 1]

    for i in range(len(y)):
        p = probs[i]
        for j in range(1, 4):
            if p[j] > p[j - 1]:
                p[j] = p[j - 1]
        probs[i] = p

    class_probs = np.zeros((len(y), 5), dtype=np.float32)
    class_probs[:, 0] = 1.0 - probs[:, 0]
    class_probs[:, 1] = probs[:, 0] - probs[:, 1]
    class_probs[:, 2] = probs[:, 1] - probs[:, 2]
    class_probs[:, 3] = probs[:, 2] - probs[:, 3]
    class_probs[:, 4] = probs[:, 3]
    class_probs = np.clip(class_probs, 0.0, 1.0)
    class_probs /= np.maximum(class_probs.sum(axis=1, keepdims=True), 1e-6)
    pred = np.argmax(class_probs, axis=1) + 1
    return pred.astype(np.int32), class_probs


def evaluate(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, dict[int, float], np.ndarray]:
    acc = float(accuracy_score(y, pred))
    macro_f1 = float(f1_score(y, pred, average="macro"))
    per_class = {}
    for class_value in [1, 2, 3, 4, 5]:
        mask = y == class_value
        per_class[class_value] = float(np.mean(pred[mask] == y[mask])) if np.any(mask) else 0.0
    conf = confusion_matrix(y, pred, labels=[1, 2, 3, 4, 5])
    return acc, macro_f1, per_class, conf


def save_confusion(path: Path, conf: np.ndarray) -> None:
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

    outputs = []
    for model_kind in ["logreg", "svc"]:
        pred, class_probs = fit_ordinal_oof(X, y, model_kind)
        acc, macro_f1, per_class, conf = evaluate(y, pred)
        outputs.append((model_kind, pred, class_probs, acc, macro_f1, per_class, conf))

    with (OUTPUT_DIR / "resumo.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["modelo", "acc", "macro_f1", "acc_c1", "acc_c2", "acc_c3", "acc_c4", "acc_c5"])
        for model_kind, _, _, acc, macro_f1, per_class, _ in outputs:
            writer.writerow(
                [
                    f"ordinal_{model_kind}",
                    f"{acc:.4f}",
                    f"{macro_f1:.4f}",
                    f"{per_class[1]:.4f}",
                    f"{per_class[2]:.4f}",
                    f"{per_class[3]:.4f}",
                    f"{per_class[4]:.4f}",
                    f"{per_class[5]:.4f}",
                ]
            )

    for model_kind, pred, class_probs, _, _, _, conf in outputs:
        save_confusion(OUTPUT_DIR / f"matriz_ordinal_{model_kind}.csv", conf)
        with (OUTPUT_DIR / f"predicoes_ordinal_{model_kind}.csv").open("w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(
                [
                    "arquivo",
                    "classe_manual_num",
                    "classe_pred_num",
                    "proba_1",
                    "proba_2",
                    "proba_3",
                    "proba_4",
                    "proba_5",
                ]
            )
            for idx, row in enumerate(rows):
                writer.writerow(
                    [
                        row["arquivo"],
                        int(row["classe_manual_num"]),
                        int(pred[idx]),
                        f"{float(class_probs[idx, 0]):.6f}",
                        f"{float(class_probs[idx, 1]):.6f}",
                        f"{float(class_probs[idx, 2]):.6f}",
                        f"{float(class_probs[idx, 3]):.6f}",
                        f"{float(class_probs[idx, 4]):.6f}",
                    ]
                )

    (OUTPUT_DIR / "README.md").write_text(
        "Modelos ordinais cumulativos sobre as features cruas + anatômicas.\n\n"
        "Cada modelo treina 4 classificadores OOF:\n"
        "- `classe > 1`\n"
        "- `classe > 2`\n"
        "- `classe > 3`\n"
        "- `classe > 4`\n\n"
        "Depois reconstrói as probabilidades das classes `1..5`.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
