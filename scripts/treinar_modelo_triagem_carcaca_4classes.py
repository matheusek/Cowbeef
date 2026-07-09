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
MODEL_PATH = ROOT / "models" / "prima_triagem_carcaca_4classes_sgd_runtime.npz"
REPORT_DIR = ROOT / "resultados" / "triagem_carcaca_4classes_modelo_final_2026-04-08"
TEST_DIR = REPORT_DIR / "lote_teste"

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


def load_items() -> list[Item]:
    items: list[Item] = []
    for label, class_dir in CLASS_DIRS.items():
        for path in sorted(class_dir.glob("*.png")):
            items.append(Item(path=path, label=label, group=source_group(path)))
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


def extract_matrix(items: list[Item], title: str) -> tuple[np.ndarray, np.ndarray]:
    feats: list[np.ndarray] = []
    labels: list[str] = []
    total = len(items)
    for idx, item in enumerate(items, start=1):
        feats.append(extract_feature(item.path))
        labels.append(item.label)
        if idx == 1 or idx == total or idx % 100 == 0:
            print(f"[FEATURES] {title} {idx}/{total}", flush=True)
    return np.stack(feats).astype(np.float32), np.asarray(labels, dtype="<U2")


def normalize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0).astype(np.float32)
    scale = X.std(axis=0).astype(np.float32)
    scale[scale == 0.0] = 1.0
    return ((X - mean) / scale).astype(np.float32), mean, scale


def normalize_apply(X: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((X - mean) / scale).astype(np.float32)


def fit_model(X: np.ndarray, y: np.ndarray) -> SGDClassifier:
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


def save_test_artifacts(test_items: list[Item], y_test: np.ndarray, pred_test: np.ndarray, decision: np.ndarray) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    with (REPORT_DIR / "predicoes_teste.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["arquivo", "classe_real", "classe_predita", "score_sc", "score_ce", "score_cd", "score_cv", "divergente"])
        for item, gt, pred, scores in zip(test_items, y_test.tolist(), pred_test.tolist(), decision.tolist()):
            writer.writerow([item.path.name, gt, pred, *[f"{score:.6f}" for score in scores], int(gt != pred)])

    for item, gt, pred in zip(test_items, y_test.tolist(), pred_test.tolist()):
        out_name = f"GT_{gt}__PRED_{pred}__{item.path.name}"
        TEST_DIR.joinpath(out_name).write_bytes(item.path.read_bytes())


def main() -> None:
    items = load_items()
    train_items, test_items = split_items(items)
    print(f"[DATASET] total={len(items)} train={len(train_items)} test={len(test_items)}", flush=True)
    X_train, y_train = extract_matrix(train_items, "train")
    X_test, y_test = extract_matrix(test_items, "test")

    X_train_n, mean, scale = normalize_fit(X_train)
    X_test_n = normalize_apply(X_test, mean, scale)

    test_model = fit_model(X_train_n, y_train)
    pred_test = test_model.predict(X_test_n).astype("<U2")
    decision_test = test_model.decision_function(X_test_n).astype(np.float32)
    classes_test = test_model.classes_.astype("<U2")
    class_to_idx = {label: idx for idx, label in enumerate(classes_test.tolist())}
    ordered_decision = np.stack(
        [decision_test[:, class_to_idx[label]] for label in CLASS_ORDER],
        axis=1,
    ).astype(np.float32)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with (REPORT_DIR / "split_resumo.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["split", "classe", "quantidade"])
        for split_name, split_items_ref in (("train", train_items), ("test", test_items)):
            for label in CLASS_ORDER:
                writer.writerow([split_name, label, sum(1 for item in split_items_ref if item.label == label)])

    with (REPORT_DIR / "matriz_confusao_test.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["gt/pred", *CLASS_ORDER])
        for label, row in zip(CLASS_ORDER, confusion(y_test, pred_test).tolist()):
            writer.writerow([label, *row])

    critical = count_critical(y_test, pred_test)
    with (REPORT_DIR / "metricas.txt").open("w", encoding="utf-8") as fp:
        fp.write(f"dataset_dir={DATASET_DIR}\n")
        fp.write(f"extra_cv_dir={EXTRA_CV_DIR}\n")
        fp.write("rotulo_extra_cv=pasta_fotos_cv_inteira_rotulada_como_CV\n")
        fp.write("rotulo_arquivos_ignorado_em_fotos_cv=1\n")
        fp.write(f"feature_resize={RESIZE_W}x{RESIZE_H}\n")
        fp.write(f"hist_bins={HIST_BINS}\n")
        fp.write("model=sgd_log_loss_balanced_flat\n")
        fp.write(f"train_n={len(train_items)}\n")
        fp.write(f"test_n={len(test_items)}\n")
        fp.write(f"test_acc={accuracy(y_test, pred_test):.6f}\n")
        fp.write(f"test_macro_f1={macro_f1(y_test, pred_test):.6f}\n")
        for key, value in critical.items():
            fp.write(f"{key}={value}\n")
        fp.write(f"model_path={MODEL_PATH}\n")

    save_test_artifacts(test_items, y_test, pred_test, ordered_decision)

    X_all, y_all = extract_matrix(items, "all")
    X_all_n, mean_all, scale_all = normalize_fit(X_all)
    final_model = fit_model(X_all_n, y_all)
    classes_all = final_model.classes_.astype("<U2")
    coef_ordered = np.stack(
        [final_model.coef_[int(np.where(classes_all == label)[0][0])] for label in CLASS_ORDER],
        axis=0,
    ).astype(np.float32)
    intercept_ordered = np.asarray(
        [final_model.intercept_[int(np.where(classes_all == label)[0][0])] for label in CLASS_ORDER],
        dtype=np.float32,
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        MODEL_PATH,
        classes=np.asarray(CLASS_ORDER, dtype="<U2"),
        mean=mean_all.astype(np.float32),
        scale=scale_all.astype(np.float32),
        coef=coef_ordered,
        intercept=intercept_ordered,
        resize_wh=np.asarray([RESIZE_W, RESIZE_H], dtype=np.int32),
        hist_bins=np.asarray([HIST_BINS], dtype=np.int32),
    )

    print(f"[TEST] acc={accuracy(y_test, pred_test):.4f} macro_f1={macro_f1(y_test, pred_test):.4f}", flush=True)
    print(f"[TEST] critical={critical}", flush=True)
    print(f"[MODEL] salvo em {MODEL_PATH}", flush=True)
    print(f"[REPORT] {REPORT_DIR}", flush=True)


if __name__ == "__main__":
    main()
