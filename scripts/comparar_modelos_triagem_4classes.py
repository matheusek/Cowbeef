from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import SGDClassifier


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "banco de dados" / "Separação de Carcaças - CE_CD_CV_SC"
EXTRA_CV_DIR = ROOT / "banco de dados" / "Fotos CV"
REPORT_DIR = ROOT / "resultados" / "comparacao_modelos_triagem_4classes_2026-04-08"

CLASS_DIRS = {
    "SC": DATASET_DIR / "Carcaça SC",
    "CE": DATASET_DIR / "Carcaça CE",
    "CD": DATASET_DIR / "Carcaça CD",
    "CV": DATASET_DIR / "Carcaça CV",
}
CLASS_ORDER = ("SC", "CE", "CD", "CV")
RESIZE_W = 28
RESIZE_H = 64
HIST_BINS = 12
RANDOM_SEED = 42


@dataclass(frozen=True)
class Item:
    path: Path
    label: str
    group: str


def source_group(path: Path) -> str:
    stem = path.stem
    if "_AUG_SC_" in stem:
        stem = stem.split("_AUG_SC_", 1)[0]
    return stem


def load_items(include_extra_cv: bool) -> list[Item]:
    items: list[Item] = []
    for label, class_dir in CLASS_DIRS.items():
        for path in sorted(class_dir.glob("*.png")):
            items.append(Item(path=path, label=label, group=source_group(path)))
    if include_extra_cv:
        for path in sorted(EXTRA_CV_DIR.glob("*.png")):
            items.append(Item(path=path, label="CV", group=source_group(path)))
    return items


def split_items(items: list[Item]) -> tuple[list[Item], list[Item]]:
    rng = np.random.default_rng(RANDOM_SEED)
    train: list[Item] = []
    test: list[Item] = []
    for label in CLASS_ORDER:
        class_items = [item for item in items if item.label == label]
        groups = sorted({item.group for item in class_items})
        groups_arr = np.asarray(groups, dtype=object)
        rng.shuffle(groups_arr)
        groups = groups_arr.tolist()
        n_test = max(1, int(round(len(groups) * 0.20)))
        test_groups = set(groups[:n_test])
        for item in class_items:
            if item.group in test_groups:
                test.append(item)
            else:
                train.append(item)
    return train, test


def extract_feature(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((RESIZE_W, RESIZE_H))
        rgb_arr = np.asarray(rgb, dtype=np.float32) / 255.0
        gray = np.asarray(rgb.convert("L"), dtype=np.float32) / 255.0
    grad_x = np.abs(np.gradient(gray, axis=1)).astype(np.float32)
    grad_y = np.abs(np.gradient(gray, axis=0)).astype(np.float32)
    row_mean = gray.mean(axis=1).astype(np.float32)
    col_mean = gray.mean(axis=0).astype(np.float32)
    top_band = gray[: max(1, RESIZE_H // 4), :].mean(axis=0).astype(np.float32)
    bottom_band = gray[-max(1, RESIZE_H // 4):, :].mean(axis=0).astype(np.float32)
    left_band = gray[:, : max(1, RESIZE_W // 4)].mean(axis=1).astype(np.float32)
    right_band = gray[:, -max(1, RESIZE_W // 4):].mean(axis=1).astype(np.float32)
    hist_parts: list[np.ndarray] = []
    for ch in range(3):
        hist, _ = np.histogram(rgb_arr[..., ch], bins=HIST_BINS, range=(0.0, 1.0), density=False)
        hist = hist.astype(np.float32)
        hist /= max(1.0, float(hist.sum()))
        hist_parts.append(hist)
    return np.concatenate(
        [
            gray.reshape(-1),
            grad_x.reshape(-1),
            grad_y.reshape(-1),
            row_mean,
            col_mean,
            top_band,
            bottom_band,
            left_band,
            right_band,
            *hist_parts,
        ]
    ).astype(np.float32)


def extract_matrix(items: list[Item], label: str) -> tuple[np.ndarray, np.ndarray]:
    feats: list[np.ndarray] = []
    labels: list[str] = []
    total = len(items)
    for idx, item in enumerate(items, start=1):
        feats.append(extract_feature(item.path))
        labels.append(item.label)
        if idx == 1 or idx == total or idx % 100 == 0:
            print(f"[FEATURES] {label} {idx}/{total}", flush=True)
    return np.stack(feats).astype(np.float32), np.asarray(labels, dtype="<U2")


def normalize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0).astype(np.float32)
    scale = X.std(axis=0).astype(np.float32)
    scale[scale == 0.0] = 1.0
    return ((X - mean) / scale).astype(np.float32), mean, scale


def normalize_apply(X: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((X - mean) / scale).astype(np.float32)


def fit_sgd_classifier(X: np.ndarray, y: np.ndarray) -> SGDClassifier:
    clf = SGDClassifier(
        loss="log_loss",
        alpha=1e-4,
        class_weight="balanced",
        max_iter=4000,
        tol=1e-3,
        random_state=RANDOM_SEED,
    )
    clf.fit(X, y)
    return clf


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    label_to_idx = {label: idx for idx, label in enumerate(CLASS_ORDER)}
    mat = np.zeros((len(CLASS_ORDER), len(CLASS_ORDER)), dtype=np.int32)
    for yt, yp in zip(y_true.tolist(), y_pred.tolist()):
        mat[label_to_idx[yt], label_to_idx[yp]] += 1
    return mat


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mat = confusion(y_true, y_pred)
    f1s: list[float] = []
    for idx in range(len(CLASS_ORDER)):
        tp = float(mat[idx, idx])
        fp = float(mat[:, idx].sum() - tp)
        fn = float(mat[idx, :].sum() - tp)
        precision = tp / max(1.0, tp + fp)
        recall = tp / max(1.0, tp + fn)
        if precision + recall == 0.0:
            f1s.append(0.0)
        else:
            f1s.append((2.0 * precision * recall) / (precision + recall))
    return float(np.mean(f1s))


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def count_critical(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    counts = {
        "ce_para_cv": 0,
        "cd_para_cv": 0,
        "ce_para_sc": 0,
        "cd_para_sc": 0,
        "cv_para_ce_cd": 0,
        "cv_para_sc": 0,
    }
    for gt, pred in zip(y_true.tolist(), y_pred.tolist()):
        if gt == "CE" and pred == "CV":
            counts["ce_para_cv"] += 1
        if gt == "CD" and pred == "CV":
            counts["cd_para_cv"] += 1
        if gt == "CE" and pred == "SC":
            counts["ce_para_sc"] += 1
        if gt == "CD" and pred == "SC":
            counts["cd_para_sc"] += 1
        if gt == "CV" and pred in ("CE", "CD"):
            counts["cv_para_ce_cd"] += 1
        if gt == "CV" and pred == "SC":
            counts["cv_para_sc"] += 1
    return counts


def predict_hierarchical(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
) -> np.ndarray:
    y_sc_train = np.where(y_train == "SC", "SC", "CARCACA")
    sc_model = fit_sgd_classifier(X_train, y_sc_train)

    y_cv_train = np.where(y_train == "CV", "CV", "LATERAL")
    cv_model = fit_sgd_classifier(X_train[y_train != "SC"], y_cv_train[y_train != "SC"])

    mask_side = np.isin(y_train, ["CE", "CD"])
    ce_cd_model = fit_sgd_classifier(X_train[mask_side], y_train[mask_side])

    out: list[str] = []
    for x in X_test:
        x_row = x.reshape(1, -1)
        pred_sc = str(sc_model.predict(x_row)[0])
        if pred_sc == "SC":
            out.append("SC")
            continue
        pred_cv = str(cv_model.predict(x_row)[0])
        if pred_cv == "CV":
            out.append("CV")
            continue
        out.append(str(ce_cd_model.predict(x_row)[0]))
    return np.asarray(out, dtype="<U2")


def predict_flat(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
) -> np.ndarray:
    flat_model = fit_sgd_classifier(X_train, y_train)
    return flat_model.predict(X_test).astype("<U2")


def run_experiment(name: str, include_extra_cv: bool) -> dict[str, object]:
    items = load_items(include_extra_cv=include_extra_cv)
    train_items, test_items = split_items(items)
    print(f"[DATASET] {name} total={len(items)} train={len(train_items)} test={len(test_items)}", flush=True)
    X_train, y_train = extract_matrix(train_items, f"{name}_train")
    X_test, y_test = extract_matrix(test_items, f"{name}_test")
    X_train_n, mean, scale = normalize_fit(X_train)
    X_test_n = normalize_apply(X_test, mean, scale)

    pred_flat = predict_flat(X_train_n, y_train, X_test_n)
    pred_hier = predict_hierarchical(X_train_n, y_train, X_test_n)

    return {
        "name": name,
        "include_extra_cv": include_extra_cv,
        "n_total": len(items),
        "n_train": len(train_items),
        "n_test": len(test_items),
        "y_test": y_test,
        "flat_pred": pred_flat,
        "hier_pred": pred_hier,
        "flat_acc": accuracy(y_test, pred_flat),
        "hier_acc": accuracy(y_test, pred_hier),
        "flat_macro_f1": macro_f1(y_test, pred_flat),
        "hier_macro_f1": macro_f1(y_test, pred_hier),
        "flat_crit": count_critical(y_test, pred_flat),
        "hier_crit": count_critical(y_test, pred_hier),
        "flat_conf": confusion(y_test, pred_flat),
        "hier_conf": confusion(y_test, pred_hier),
    }


def save_results(results: list[dict[str, object]]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with (REPORT_DIR / "resumo.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "experimento",
                "include_extra_cv",
                "modelo",
                "n_total",
                "n_train",
                "n_test",
                "acc",
                "macro_f1",
                "ce_para_cv",
                "cd_para_cv",
                "ce_para_sc",
                "cd_para_sc",
                "cv_para_ce_cd",
                "cv_para_sc",
            ]
        )
        for result in results:
            for model_key in ("flat", "hier"):
                crit = result[f"{model_key}_crit"]
                writer.writerow(
                    [
                        result["name"],
                        int(bool(result["include_extra_cv"])),
                        model_key,
                        result["n_total"],
                        result["n_train"],
                        result["n_test"],
                        f"{result[f'{model_key}_acc']:.6f}",
                        f"{result[f'{model_key}_macro_f1']:.6f}",
                        crit["ce_para_cv"],
                        crit["cd_para_cv"],
                        crit["ce_para_sc"],
                        crit["cd_para_sc"],
                        crit["cv_para_ce_cd"],
                        crit["cv_para_sc"],
                    ]
                )
    for result in results:
        for model_key in ("flat", "hier"):
            with (REPORT_DIR / f"matriz_{result['name']}_{model_key}.csv").open("w", encoding="utf-8", newline="") as fp:
                writer = csv.writer(fp)
                writer.writerow(["gt/pred", *CLASS_ORDER])
                for label, row in zip(CLASS_ORDER, result[f"{model_key}_conf"].tolist()):
                    writer.writerow([label, *row])


def main() -> None:
    results = [
        run_experiment("base", include_extra_cv=False),
        run_experiment("com_fotos_cv", include_extra_cv=True),
    ]
    save_results(results)
    for result in results:
        print(
            f"[RESULT] {result['name']} flat acc={result['flat_acc']:.4f} macro_f1={result['flat_macro_f1']:.4f} crit={result['flat_crit']}",
            flush=True,
        )
        print(
            f"[RESULT] {result['name']} hier acc={result['hier_acc']:.4f} macro_f1={result['hier_macro_f1']:.4f} crit={result['hier_crit']}",
            flush=True,
        )
    print(f"[REPORT] {REPORT_DIR}", flush=True)


if __name__ == "__main__":
    main()
