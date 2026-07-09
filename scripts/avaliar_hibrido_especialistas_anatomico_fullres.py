from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path("/Users/matheusknop/Downloads/Prima Foods")
FEATURES_CSV = ROOT / "resultados" / "classificador_hierarquico_anatomico_fullres_2026-04-15" / "features_hierarquico.csv"
OUTPUT_DIR = ROOT / "resultados" / "classificador_hibrido_especialistas_anatomico_fullres_2026-04-15"

BASE_FEATURES = [
    "desvio_roi",
    "roi_34_minus_12",
    "roi_12_share",
    "roi_34_share",
    "fat_mean_width_share",
    "roi_3_mean_width_share",
    "roi_4_mean_width_share",
    "roi_2_mean_fill_share",
    "fat_edge_touch_rows_share",
    "fat_mean_fill_share",
    "fat_component_count",
    "fat_y_q75_norm",
    "roi_2_norm",
    "roi_3_norm",
    "roi_4_norm",
    "assimetria_lateral",
]

# Especialistas locais para pares adjacentes.
PAIR_FEATURES = {
    (1, 2): BASE_FEATURES,
    (2, 3): BASE_FEATURES,
    (3, 4): BASE_FEATURES,
}

# Ajuste simples e interpretável:
# - usa o multiclasses direto como preditor base
# - só chama especialista quando a disputa local parece provável
# - a borda 1/2 recebe tratamento mais agressivo porque foi onde apareceu sinal real
GAP_12 = 0.22
GAP_23 = 0.18
GAP_34 = 0.16


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def fit_multiclass_model(X_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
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
    pipe.fit(X_train, y_train)
    return pipe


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


def should_use_pair(top_classes: tuple[int, int], top_gap: float, pair: tuple[int, int]) -> bool:
    return top_classes == pair and top_gap <= {
        (1, 2): GAP_12,
        (2, 3): GAP_23,
        (3, 4): GAP_34,
    }[pair]


def main() -> None:
    ensure_dir(OUTPUT_DIR)
    rows = list(csv.DictReader(FEATURES_CSV.open(newline="", encoding="utf-8")))
    y = np.asarray([int(r["classe_manual_num"]) for r in rows], dtype=np.int32)
    X_base = np.asarray([[float(r[k]) for k in BASE_FEATURES] for r in rows], dtype=np.float32)
    X_pair = {
        pair: np.asarray([[float(r[k]) for k in features] for r in rows], dtype=np.float32)
        for pair, features in PAIR_FEATURES.items()
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pred = np.zeros_like(y)
    proba_out = np.zeros((len(y), 5), dtype=np.float32)
    specialist_used = []

    for train_idx, test_idx in cv.split(X_base, y):
        X_train = X_base[train_idx]
        y_train = y[train_idx]
        X_test = X_base[test_idx]

        base_model = fit_multiclass_model(X_train, y_train)
        base_proba = base_model.predict_proba(X_test)
        base_classes = base_model.classes_.astype(int)

        pair_models = {}
        for pair, X_all in X_pair.items():
            mask = np.isin(y_train, pair)
            pair_models[pair] = fit_pair_model(X_all[train_idx][mask], y_train[mask])

        for local_i, global_i in enumerate(test_idx):
            class_to_proba = {int(c): float(base_proba[local_i, idx]) for idx, c in enumerate(base_classes)}
            for c in [1, 2, 3, 4, 5]:
                proba_out[global_i, c - 1] = class_to_proba.get(c, 0.0)

            ordered = sorted(class_to_proba.items(), key=lambda item: item[1], reverse=True)
            top1_class, top1_proba = ordered[0]
            top2_class, top2_proba = ordered[1]
            top_gap = float(top1_proba - top2_proba)
            top_pair = tuple(sorted((int(top1_class), int(top2_class))))
            chosen = int(top1_class)
            used = ""

            if top_pair in pair_models and should_use_pair(top_pair, top_gap, top_pair):
                pair_proba = pair_models[top_pair].predict_proba(X_pair[top_pair][global_i:global_i + 1])[0]
                pair_classes = pair_models[top_pair].classes_.astype(int)
                chosen = int(pair_classes[int(np.argmax(pair_proba))])
                used = f"{top_pair[0]}_{top_pair[1]}"

            pred[global_i] = chosen
            specialist_used.append((rows[global_i]["arquivo"], used))

    acc = float(accuracy_score(y, pred))
    macro_f1 = float(f1_score(y, pred, average="macro"))
    conf = confusion_matrix(y, pred, labels=[1, 2, 3, 4, 5])
    per_class = {c: float(np.mean(pred[y == c] == y[y == c])) for c in [1, 2, 3, 4, 5]}

    with (OUTPUT_DIR / "README.md").open("w", encoding="utf-8") as fp:
        fp.write(
            "Modelo híbrido: multiclasses direto + especialistas adjacentes.\n\n"
            "Base:\n"
            "- logística multiclasses nas features anatômicas novas\n"
            "Especialistas:\n"
            "- SVC `1/2`, `2/3`, `3/4`\n"
            "Ativação:\n"
            "- só quando as duas classes mais prováveis do modelo base são adjacentes e a margem é pequena\n\n"
            f"Resultados:\n- acc = {acc * 100:.2f}%\n- macro_f1 = {macro_f1 * 100:.2f}%\n"
        )

    with (OUTPUT_DIR / "resumo.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["acc", "macro_f1", "acc_c1", "acc_c2", "acc_c3", "acc_c4", "acc_c5"])
        writer.writerow(
            [
                f"{acc:.4f}",
                f"{macro_f1:.4f}",
                f"{per_class[1]:.4f}",
                f"{per_class[2]:.4f}",
                f"{per_class[3]:.4f}",
                f"{per_class[4]:.4f}",
                f"{per_class[5]:.4f}",
            ]
        )

    with (OUTPUT_DIR / "matriz_confusao.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["classe_real", "pred_1", "pred_2", "pred_3", "pred_4", "pred_5"])
        for idx, class_value in enumerate([1, 2, 3, 4, 5]):
            writer.writerow([class_value, *conf[idx].tolist()])

    with (OUTPUT_DIR / "predicoes.csv").open("w", newline="", encoding="utf-8") as fp:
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
                "specialist_used",
            ]
        )
        specialist_map = dict(specialist_used)
        for idx, row in enumerate(rows):
            writer.writerow(
                [
                    row["arquivo"],
                    int(row["classe_manual_num"]),
                    int(pred[idx]),
                    f"{float(proba_out[idx, 0]):.6f}",
                    f"{float(proba_out[idx, 1]):.6f}",
                    f"{float(proba_out[idx, 2]):.6f}",
                    f"{float(proba_out[idx, 3]):.6f}",
                    f"{float(proba_out[idx, 4]):.6f}",
                    specialist_map.get(row["arquivo"], ""),
                ]
            )


if __name__ == "__main__":
    main()
