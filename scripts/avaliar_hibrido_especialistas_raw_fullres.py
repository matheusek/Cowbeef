from __future__ import annotations

import csv
import itertools
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path("/Users/matheusknop/Downloads/Prima Foods")
FEATURES_CSV = ROOT / "resultados" / "classificador_raw_anatomico_fullres_2026-04-15" / "features_raw_anatomico.csv"
OUTPUT_DIR = ROOT / "resultados" / "classificador_hibrido_especialistas_raw_fullres_2026-04-15"
PAIRS = [(1, 2), (2, 3), (3, 4), (4, 5)]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def fit_pair_model(X_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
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
    pipe.fit(X_train, y_train)
    return pipe


def evaluate_pred(y_true: np.ndarray, pred: np.ndarray) -> tuple[float, float, dict[int, float], np.ndarray]:
    acc = float(accuracy_score(y_true, pred))
    macro_f1 = float(f1_score(y_true, pred, average="macro"))
    per_class = {}
    for class_value in [1, 2, 3, 4, 5]:
        mask = y_true == class_value
        per_class[class_value] = float(np.mean(pred[mask] == y_true[mask])) if np.any(mask) else 0.0
    conf = confusion_matrix(y_true, pred, labels=[1, 2, 3, 4, 5])
    return acc, macro_f1, per_class, conf


def apply_hybrid(
    base_pred: np.ndarray,
    base_proba: np.ndarray,
    pair_prob_map: dict[tuple[int, int], np.ndarray],
    thresholds: dict[tuple[int, int], float],
) -> tuple[np.ndarray, list[str]]:
    pred = base_pred.copy()
    used = [""] * len(pred)

    # Order matters: first salvage 05 from 04, then clean local borders.
    for pair in [(4, 5), (3, 4), (2, 3), (1, 2)]:
        probs = pair_prob_map[pair]
        class_a, class_b = pair
        thr = thresholds[pair]
        for i in range(len(pred)):
            # Only refine when the current prediction sits on this local border.
            if pred[i] not in pair:
                continue
            pair_top = class_a if probs[i, 0] >= probs[i, 1] else class_b
            pair_conf = max(float(probs[i, 0]), float(probs[i, 1]))
            if pair_conf >= thr:
                pred[i] = pair_top
                used[i] = f"{class_a}_{class_b}"
    return pred, used


def main() -> None:
    ensure_dir(OUTPUT_DIR)
    rows = list(csv.DictReader(FEATURES_CSV.open(newline="", encoding="utf-8")))
    feature_names = [k for k in rows[0].keys() if k not in {"arquivo", "classe_manual_num", "triagem_sigla", "classe_pred_regra_num"}]
    X = np.asarray([[float(r[k]) for k in feature_names] for r in rows], dtype=np.float32)
    y = np.asarray([int(r["classe_manual_num"]) for r in rows], dtype=np.int32)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    base_pred = np.zeros(len(y), dtype=np.int32)
    base_proba = np.zeros((len(y), 5), dtype=np.float32)
    pair_prob_map = {pair: np.zeros((len(y), 2), dtype=np.float32) for pair in PAIRS}

    for train_idx, test_idx in cv.split(X, y):
        base_model = fit_pair_model(X[train_idx], y[train_idx])
        base_fold_proba = base_model.predict_proba(X[test_idx])
        base_classes = base_model.classes_.astype(int)
        base_fold_pred = np.asarray([base_classes[idx] for idx in np.argmax(base_fold_proba, axis=1)], dtype=np.int32)
        base_pred[test_idx] = base_fold_pred
        for local_i, global_i in enumerate(test_idx):
            for class_value in [1, 2, 3, 4, 5]:
                if class_value in base_classes:
                    class_pos = int(np.where(base_classes == class_value)[0][0])
                    base_proba[global_i, class_value - 1] = float(base_fold_proba[local_i, class_pos])

        for pair in PAIRS:
            mask = np.isin(y[train_idx], pair)
            pair_model = fit_pair_model(X[train_idx][mask], y[train_idx][mask])
            pair_fold_proba = pair_model.predict_proba(X[test_idx])
            pair_classes = pair_model.classes_.astype(int)
            # store in pair order [a,b]
            for j, class_value in enumerate(pair):
                class_pos = int(np.where(pair_classes == class_value)[0][0])
                pair_prob_map[pair][test_idx, j] = pair_fold_proba[:, class_pos]

    base_acc, base_macro, base_per_class, base_conf = evaluate_pred(y, base_pred)

    threshold_grid = {
        (1, 2): [0.55, 0.60, 0.65, 0.70, 0.75],
        (2, 3): [0.55, 0.60, 0.65, 0.70, 0.75],
        (3, 4): [0.55, 0.60, 0.65, 0.70, 0.75],
        (4, 5): [0.55, 0.60, 0.65, 0.70, 0.75, 0.80],
    }

    best = None
    best_pred = None
    best_used = None
    for values in itertools.product(
        threshold_grid[(1, 2)],
        threshold_grid[(2, 3)],
        threshold_grid[(3, 4)],
        threshold_grid[(4, 5)],
    ):
        thresholds = {
            (1, 2): values[0],
            (2, 3): values[1],
            (3, 4): values[2],
            (4, 5): values[3],
        }
        pred, used = apply_hybrid(base_pred, base_proba, pair_prob_map, thresholds)
        acc, macro_f1, per_class, conf = evaluate_pred(y, pred)
        score_tuple = (
            round(min(per_class.values()), 6),
            round(per_class[5], 6),
            round(per_class[2], 6),
            round(macro_f1, 6),
            round(acc, 6),
        )
        if best is None or score_tuple > best[0]:
            best = (score_tuple, thresholds, acc, macro_f1, per_class, conf)
            best_pred = pred.copy()
            best_used = used[:]

    assert best is not None and best_pred is not None and best_used is not None
    _, best_thresholds, best_acc, best_macro, best_per_class, best_conf = best

    with (OUTPUT_DIR / "README.md").open("w", encoding="utf-8") as fp:
        fp.write(
            "Híbrido com features cruas e especialistas locais.\n\n"
            "Base:\n"
            "- `SVC` multiclasses nas features cruas + anatômicas\n"
            "Especialistas:\n"
            "- `1/2`, `2/3`, `3/4`, `4/5` com `SVC` binário\n"
            "Escolha de thresholds:\n"
            "- busca no próprio conjunto OOF priorizando o pior acerto por classe\n\n"
            f"Base multiclasses:\n- acc = {base_acc * 100:.2f}%\n- macro_f1 = {base_macro * 100:.2f}%\n"
            f"Híbrido:\n- acc = {best_acc * 100:.2f}%\n- macro_f1 = {best_macro * 100:.2f}%\n"
            f"- thresholds = {best_thresholds}\n"
        )

    with (OUTPUT_DIR / "resumo.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["modelo", "acc", "macro_f1", "acc_c1", "acc_c2", "acc_c3", "acc_c4", "acc_c5"])
        writer.writerow(
            [
                "base_svc_raw",
                f"{base_acc:.4f}",
                f"{base_macro:.4f}",
                f"{base_per_class[1]:.4f}",
                f"{base_per_class[2]:.4f}",
                f"{base_per_class[3]:.4f}",
                f"{base_per_class[4]:.4f}",
                f"{base_per_class[5]:.4f}",
            ]
        )
        writer.writerow(
            [
                "hybrid_specialists_raw",
                f"{best_acc:.4f}",
                f"{best_macro:.4f}",
                f"{best_per_class[1]:.4f}",
                f"{best_per_class[2]:.4f}",
                f"{best_per_class[3]:.4f}",
                f"{best_per_class[4]:.4f}",
                f"{best_per_class[5]:.4f}",
            ]
        )

    for name, conf in [("base_svc_raw", base_conf), ("hybrid_specialists_raw", best_conf)]:
        with (OUTPUT_DIR / f"matriz_{name}.csv").open("w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(["classe_real", "pred_1", "pred_2", "pred_3", "pred_4", "pred_5"])
            for idx, class_value in enumerate([1, 2, 3, 4, 5]):
                writer.writerow([class_value, *conf[idx].tolist()])

    with (OUTPUT_DIR / "predicoes_hybrid.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "arquivo",
                "classe_manual_num",
                "classe_pred_base",
                "classe_pred_hybrid",
                "proba_base_1",
                "proba_base_2",
                "proba_base_3",
                "proba_base_4",
                "proba_base_5",
                "specialist_used",
            ]
        )
        for idx, row in enumerate(rows):
            writer.writerow(
                [
                    row["arquivo"],
                    int(row["classe_manual_num"]),
                    int(base_pred[idx]),
                    int(best_pred[idx]),
                    f"{float(base_proba[idx, 0]):.6f}",
                    f"{float(base_proba[idx, 1]):.6f}",
                    f"{float(base_proba[idx, 2]):.6f}",
                    f"{float(base_proba[idx, 3]):.6f}",
                    f"{float(base_proba[idx, 4]):.6f}",
                    best_used[idx],
                ]
            )

    with (OUTPUT_DIR / "specialist_usage.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["specialist", "count"])
        usage = Counter([u for u in best_used if u])
        for name, count in sorted(usage.items()):
            writer.writerow([name, count])


if __name__ == "__main__":
    main()
