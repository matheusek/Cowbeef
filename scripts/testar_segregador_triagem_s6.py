from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

import estudar_melhorias_triagem_4classes_s6 as featmod


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "banco de dados/Separação de Carcaças - CE_CD_CV_SC_2"
HARD_DIR = ROOT / "resultados/revisao_manual_conflitos_triagem_s6_2026-06-24/imagens_separadas_para_avaliar/originais"
OUTPUT_DIR = ROOT / "resultados/teste_segregador_triagem_s6_2026-06-26"

CLASS_ORDER = ("SC", "CE", "CD", "CV")
STAGE1_ORDER = ("SC", "CE_CD", "CV")
SIDE_ORDER = ("CE", "CD")
SEEDS = (3, 7, 11, 17, 23, 31, 42, 53, 67, 79)


@dataclass(frozen=True)
class Item:
    path: Path
    label: str
    group: str


def source_group(path: Path) -> str:
    stem = path.stem
    if stem.startswith("AUG_SC_") and "__" in stem:
        return stem.split("__", 1)[1]
    if "_AUG_SC_" in stem:
        return stem.split("_AUG_SC_", 1)[0]
    return stem


def load_items() -> list[Item]:
    dirs = {
        "SC": DATASET_DIR / "Carcaça SC",
        "CE": DATASET_DIR / "Carcaça CE",
        "CD": DATASET_DIR / "Carcaça CD",
        "CV": DATASET_DIR / "Carcaça CV",
    }
    items: list[Item] = []
    for label, folder in dirs.items():
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                items.append(Item(path=path, label=label, group=source_group(path)))
    return items


def split_items(items: list[Item], seed: int) -> tuple[list[Item], list[Item]]:
    rng = np.random.default_rng(seed)
    train: list[Item] = []
    test: list[Item] = []
    for label in CLASS_ORDER:
        class_items = [item for item in items if item.label == label]
        groups = np.asarray(sorted({item.group for item in class_items}), dtype=object)
        rng.shuffle(groups)
        n_test = max(1, int(round(len(groups) * 0.20)))
        test_groups = set(groups[:n_test].tolist())
        for item in class_items:
            if item.group in test_groups:
                test.append(item)
            else:
                train.append(item)
    return train, test


def extract_matrix(items: list[Item], variant: str) -> tuple[np.ndarray, np.ndarray]:
    X = [featmod.feature(item.path, variant) for item in items]
    y = [item.label for item in items]
    return np.stack(X).astype(np.float32), np.asarray(y, dtype="<U5")


def normalize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0).astype(np.float32)
    scale = X.std(axis=0).astype(np.float32)
    scale[scale == 0.0] = 1.0
    return ((X - mean) / scale).astype(np.float32), mean, scale


def normalize_apply(X: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((X - mean) / scale).astype(np.float32)


def fit_logreg(X: np.ndarray, y: np.ndarray, c_value: float = 1.0) -> LogisticRegression:
    clf = LogisticRegression(
        C=c_value,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=3000,
    )
    clf.fit(X, y)
    return clf


def ordered_scores(model: LogisticRegression, X: np.ndarray, order: tuple[str, ...]) -> np.ndarray:
    scores = model.decision_function(X)
    if scores.ndim == 1:
        scores = np.stack([-scores, scores], axis=1)
    classes = np.asarray(model.classes_).astype(str)
    idx = [int(np.where(classes == label)[0][0]) for label in order]
    return np.asarray(scores[:, idx], dtype=np.float32)


def predict_direct(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, c_value: float) -> tuple[np.ndarray, np.ndarray]:
    model = fit_logreg(X_train, y_train, c_value)
    scores = ordered_scores(model, X_test, CLASS_ORDER)
    pred = np.asarray(CLASS_ORDER, dtype="<U5")[np.argmax(scores, axis=1)]
    return pred.astype("<U5"), scores


def predict_segregador(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, c_value: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_stage1 = np.where(np.isin(y_train, ["CE", "CD"]), "CE_CD", y_train)
    stage1 = fit_logreg(X_train, y_stage1.astype("<U5"), c_value)

    side_mask = np.isin(y_train, ["CE", "CD"])
    side = fit_logreg(X_train[side_mask], y_train[side_mask].astype("<U2"), c_value)

    stage_scores = ordered_scores(stage1, X_test, STAGE1_ORDER)
    stage_pred = np.asarray(STAGE1_ORDER, dtype="<U5")[np.argmax(stage_scores, axis=1)]
    side_scores = ordered_scores(side, X_test, SIDE_ORDER)
    side_pred = np.asarray(SIDE_ORDER, dtype="<U2")[np.argmax(side_scores, axis=1)]

    final = []
    for stg, side_label in zip(stage_pred.tolist(), side_pred.tolist()):
        final.append(side_label if stg == "CE_CD" else stg)
    return np.asarray(final, dtype="<U5"), stage_scores, side_scores


def confusion(y_true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    idx = {label: i for i, label in enumerate(CLASS_ORDER)}
    mat = np.zeros((4, 4), dtype=np.int32)
    for gt, pr in zip(y_true.tolist(), pred.tolist()):
        mat[idx[gt], idx[pr]] += 1
    return mat


def macro_f1(y_true: np.ndarray, pred: np.ndarray) -> float:
    mat = confusion(y_true, pred)
    vals = []
    for i in range(4):
        tp = float(mat[i, i])
        fp = float(mat[:, i].sum() - tp)
        fn = float(mat[i, :].sum() - tp)
        prec = tp / max(1.0, tp + fp)
        rec = tp / max(1.0, tp + fn)
        vals.append(0.0 if prec + rec == 0.0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(vals))


def critical(y_true: np.ndarray, pred: np.ndarray) -> dict[str, int]:
    c = Counter()
    for gt, pr in zip(y_true.tolist(), pred.tolist()):
        if gt in {"CE", "CD"} and pr == "CV":
            c["cecd_para_cv"] += 1
        if gt in {"CE", "CD"} and pr == "SC":
            c["cecd_para_sc"] += 1
        if gt == "CV" and pr in {"CE", "CD"}:
            c["cv_para_cecd"] += 1
        if gt == "SC" and pr != "SC":
            c["sc_para_carcaca"] += 1
        if gt == "CE" and pr == "CD":
            c["ce_para_cd"] += 1
        if gt == "CD" and pr == "CE":
            c["cd_para_ce"] += 1
    return {k: int(c[k]) for k in ["cecd_para_cv", "cecd_para_sc", "cv_para_cecd", "sc_para_carcaca", "ce_para_cd", "cd_para_ce"]}


def eval_once(items: list[Item], variant: str, mode: str, seed: int, c_value: float) -> dict[str, object]:
    train_items, test_items = split_items(items, seed)
    X_train, y_train = extract_matrix(train_items, variant)
    X_test, y_test = extract_matrix(test_items, variant)
    X_train_n, mean, scale = normalize_fit(X_train)
    X_test_n = normalize_apply(X_test, mean, scale)
    if mode == "direct4":
        pred, _ = predict_direct(X_train_n, y_train, X_test_n, c_value)
    elif mode == "segregador":
        pred, _, _ = predict_segregador(X_train_n, y_train, X_test_n, c_value)
    else:
        raise ValueError(mode)
    return {
        "variant": variant,
        "mode": mode,
        "seed": seed,
        "c_value": c_value,
        "train_n": len(train_items),
        "test_n": len(test_items),
        "acc": float(np.mean(y_test == pred)),
        "macro_f1": macro_f1(y_test, pred),
        **critical(y_test, pred),
    }


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["variant"], row["mode"], row["c_value"])].append(row)
    metrics = ["acc", "macro_f1", "cecd_para_cv", "cecd_para_sc", "cv_para_cecd", "sc_para_carcaca", "ce_para_cd", "cd_para_ce"]
    out = []
    for (variant, mode, c_value), group in sorted(grouped.items()):
        rec: dict[str, object] = {"variant": variant, "mode": mode, "c_value": c_value, "n_splits": len(group)}
        for metric in metrics:
            vals = np.asarray([float(row[metric]) for row in group], dtype=np.float32)
            rec[f"{metric}_mean"] = f"{float(vals.mean()):.6f}"
            rec[f"{metric}_max"] = f"{float(vals.max()):.6f}"
        out.append(rec)
    return out


def predict_hard(items: list[Item], variant: str, mode: str, c_value: float, hard_paths: list[Path]) -> list[dict[str, object]]:
    X, y = extract_matrix(items, variant)
    Xn, mean, scale = normalize_fit(X)
    Xh = np.stack([featmod.feature(path, variant) for path in hard_paths]).astype(np.float32)
    Xh_n = normalize_apply(Xh, mean, scale)
    if mode == "direct4":
        pred, scores = predict_direct(Xn, y, Xh_n, c_value)
        stage_pred = [""] * len(pred)
    else:
        pred, stage_scores, _side_scores = predict_segregador(Xn, y, Xh_n, c_value)
        stage_pred = np.asarray(STAGE1_ORDER, dtype="<U5")[np.argmax(stage_scores, axis=1)].tolist()
        scores = stage_scores
    rows = []
    for idx, path in enumerate(hard_paths, start=1):
        rows.append(
            {
                "idx": idx,
                "arquivo": str(path),
                "variant": variant,
                "mode": mode,
                "c_value": c_value,
                "pred": str(pred[idx - 1]),
                "stage1_pred": stage_pred[idx - 1],
            }
        )
    return rows


def summarize_hard(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped = defaultdict(Counter)
    for row in rows:
        grouped[(row["variant"], row["mode"], row["c_value"])][row["pred"]] += 1
    out = []
    for (variant, mode, c_value), c in sorted(grouped.items()):
        out.append({"variant": variant, "mode": mode, "c_value": c_value, **{f"pred_{label}": c.get(label, 0) for label in CLASS_ORDER}})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    items = load_items()
    dataset_rows = []
    for label in CLASS_ORDER:
        class_items = [item for item in items if item.label == label]
        dataset_rows.append({"classe": label, "arquivos": len(class_items), "grupos": len({item.group for item in class_items})})
    write_csv(args.output_dir / "dataset_resumo.csv", dataset_rows, ["classe", "arquivos", "grupos"])

    variants = ["baseline", "baseline_norm_shape"]
    modes = ["direct4", "segregador"]
    c_values = [0.3, 1.0, 3.0]
    rows: list[dict[str, object]] = []
    for variant in variants:
        for mode in modes:
            for c_value in c_values:
                for seed in SEEDS:
                    print(f"[EVAL] {variant} {mode} C={c_value} seed={seed}", flush=True)
                    rows.append(eval_once(items, variant, mode, seed, c_value))
    fields = ["variant", "mode", "seed", "c_value", "train_n", "test_n", "acc", "macro_f1", "cecd_para_cv", "cecd_para_sc", "cv_para_cecd", "sc_para_carcaca", "ce_para_cd", "cd_para_ce"]
    write_csv(args.output_dir / "avaliacao_segregador_repeated_group_split.csv", rows, fields)
    summary = summarize(rows)
    write_csv(args.output_dir / "resumo_avaliacao_segregador.csv", summary, list(summary[0].keys()))

    hard_paths = sorted(HARD_DIR.glob("*.png"))
    hard_rows: list[dict[str, object]] = []
    for variant in variants:
        for mode in modes:
            for c_value in c_values:
                print(f"[HARD] {variant} {mode} C={c_value}", flush=True)
                hard_rows.extend(predict_hard(items, variant, mode, c_value, hard_paths))
    hard_fields = ["idx", "arquivo", "variant", "mode", "c_value", "pred", "stage1_pred"]
    write_csv(args.output_dir / "predicoes_79_segregador.csv", hard_rows, hard_fields)
    hard_summary = summarize_hard(hard_rows)
    write_csv(args.output_dir / "resumo_predicoes_79_segregador.csv", hard_summary, list(hard_summary[0].keys()))

    with (args.output_dir / "README.txt").open("w", encoding="utf-8") as fp:
        fp.write("Teste segregador: etapa 1 SC/CV/CE_CD, etapa 2 CE/CD.\n")
        fp.write("Dataset: Separacao de Carcacas - CE_CD_CV_SC_2.\n")
        fp.write("Rotulo por pasta; nome ignorado.\n")
        fp.write("Nao altera runtime nem modelo atual.\n")
    print(args.output_dir)


if __name__ == "__main__":
    main()
