from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import SGDClassifier


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "banco de dados" / "Separação de Carcaças - CE_CD_CV_SC"
HARD_DIR = ROOT / "resultados/revisao_manual_conflitos_triagem_s6_2026-06-24/imagens_separadas_para_avaliar/originais"
OUTPUT_DIR = ROOT / "resultados/estudo_melhorias_triagem_4classes_s6_2026-06-25"

CLASS_DIRS = {
    "SC": DATASET_DIR / "Carcaça SC",
    "CE": DATASET_DIR / "Carcaça CE",
    "CD": DATASET_DIR / "Carcaça CD",
    "CV": DATASET_DIR / "Carcaça CV",
}
CLASS_ORDER = ("SC", "CE", "CD", "CV")
SEEDS = (3, 7, 11, 17, 23, 31, 42, 53, 67, 79)
FEATURE_CACHE: dict[tuple[str, str], np.ndarray] = {}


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
    items: list[Item] = []
    for label, class_dir in CLASS_DIRS.items():
        for path in sorted(class_dir.glob("*.png")):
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


def percentile_normalize(rgb: np.ndarray) -> np.ndarray:
    arr = rgb.astype(np.float32)
    out = np.empty_like(arr)
    for ch in range(3):
        channel = arr[..., ch]
        lo, hi = np.percentile(channel, [2.0, 98.0])
        if hi <= lo:
            out[..., ch] = channel
        else:
            out[..., ch] = np.clip((channel - lo) * 255.0 / (hi - lo), 0.0, 255.0)
    return out.astype(np.uint8)


def resize_rgb(path: Path, size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize(size), dtype=np.uint8)


def base_feature_from_rgb(rgb_uint8: np.ndarray, hist_bins: int = 12) -> np.ndarray:
    rgb_arr = rgb_uint8.astype(np.float32) / 255.0
    gray = np.asarray(Image.fromarray(rgb_uint8, mode="RGB").convert("L"), dtype=np.float32) / 255.0
    grad_x = np.abs(np.gradient(gray, axis=1)).astype(np.float32)
    grad_y = np.abs(np.gradient(gray, axis=0)).astype(np.float32)
    row_mean = gray.mean(axis=1).astype(np.float32)
    col_mean = gray.mean(axis=0).astype(np.float32)
    h, w = gray.shape
    top_band = gray[: max(1, h // 4), :].mean(axis=0).astype(np.float32)
    bottom_band = gray[-max(1, h // 4):, :].mean(axis=0).astype(np.float32)
    left_band = gray[:, : max(1, w // 4)].mean(axis=1).astype(np.float32)
    right_band = gray[:, -max(1, w // 4):].mean(axis=1).astype(np.float32)
    hist_parts: list[np.ndarray] = []
    for ch in range(3):
        hist, _ = np.histogram(rgb_arr[..., ch], bins=hist_bins, range=(0.0, 1.0), density=False)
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


def visual_mask(rgb_uint8: np.ndarray) -> np.ndarray:
    arr = rgb_uint8.astype(np.float32) / 255.0
    gray = np.asarray(Image.fromarray(rgb_uint8, mode="RGB").convert("L"), dtype=np.float32) / 255.0
    mx = arr.max(axis=2)
    mn = arr.min(axis=2)
    sat = mx - mn
    border = np.concatenate([arr[:3].reshape(-1, 3), arr[-3:].reshape(-1, 3), arr[:, :3].reshape(-1, 3), arr[:, -3:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    dist = np.sqrt(np.sum((arr - bg) ** 2, axis=2))
    thr_dist = max(0.06, float(np.percentile(dist, 72)))
    thr_gray = max(0.18, float(np.percentile(gray, 20) + 0.08))
    mask = (dist > thr_dist) | ((gray > thr_gray) & (sat > 0.035))
    return mask


def shape_feature_from_rgb(rgb_uint8: np.ndarray) -> np.ndarray:
    mask = visual_mask(rgb_uint8)
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros(80, dtype=np.float32)

    x = xs.astype(np.float32) / max(1.0, float(w - 1))
    y = ys.astype(np.float32) / max(1.0, float(h - 1))
    area = float(mask.mean())
    cx = float(x.mean())
    cy = float(y.mean())
    sx = float(x.std())
    sy = float(y.std())
    cov = np.cov(np.stack([x, y], axis=0)) if len(x) > 2 else np.eye(2, dtype=np.float32)
    vals, vecs = np.linalg.eigh(cov)
    major = vecs[:, int(np.argmax(vals))]
    angle = float(math.atan2(float(major[1]), float(major[0])) / math.pi)

    row_bins = 24
    band_bins = 12
    row_profile = []
    center_profile = []
    left_profile = []
    right_profile = []
    for i in range(row_bins):
        y0 = int(round(i * h / row_bins))
        y1 = int(round((i + 1) * h / row_bins))
        band = mask[y0:y1]
        if band.size == 0 or not band.any():
            row_profile.append(0.0)
            center_profile.append(0.0)
        else:
            cols = np.nonzero(band.any(axis=0))[0]
            row_profile.append(float((cols.max() - cols.min() + 1) / max(1, w)))
            center_profile.append(float(cols.mean() / max(1, w - 1)))
    for i in range(band_bins):
        y0 = int(round(i * h / band_bins))
        y1 = int(round((i + 1) * h / band_bins))
        band = mask[y0:y1]
        left_profile.append(float(band[:, : w // 2].mean()) if band.size else 0.0)
        right_profile.append(float(band[:, w // 2 :].mean()) if band.size else 0.0)

    edge_contact = [
        float(mask[:, :3].mean()),
        float(mask[:, -3:].mean()),
        float(mask[:3, :].mean()),
        float(mask[-3:, :].mean()),
    ]
    global_parts = [area, cx, cy, sx, sy, angle, float(np.mean(left_profile)), float(np.mean(right_profile))]
    out = np.asarray([*global_parts, *row_profile, *center_profile, *left_profile, *right_profile, *edge_contact], dtype=np.float32)
    if out.shape[0] != 84:
        raise RuntimeError(f"shape feature inesperada: {out.shape}")
    return out


def feature(path: Path, variant: str) -> np.ndarray:
    cache_key = (variant, str(path))
    cached = FEATURE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    small = resize_rgb(path, (28, 64))
    if variant == "baseline":
        out = base_feature_from_rgb(small)
        FEATURE_CACHE[cache_key] = out
        return out
    norm = percentile_normalize(small)
    if variant == "baseline_norm":
        out = np.concatenate([base_feature_from_rgb(small), base_feature_from_rgb(norm)]).astype(np.float32)
        FEATURE_CACHE[cache_key] = out
        return out
    shape_rgb = resize_rgb(path, (64, 128))
    shape = shape_feature_from_rgb(shape_rgb)
    if variant == "baseline_shape":
        out = np.concatenate([base_feature_from_rgb(small), shape]).astype(np.float32)
        FEATURE_CACHE[cache_key] = out
        return out
    if variant == "baseline_norm_shape":
        out = np.concatenate([base_feature_from_rgb(small), base_feature_from_rgb(norm), shape]).astype(np.float32)
        FEATURE_CACHE[cache_key] = out
        return out
    raise ValueError(variant)


def extract_matrix(items: list[Item], variant: str) -> tuple[np.ndarray, np.ndarray]:
    X = [feature(item.path, variant) for item in items]
    y = [item.label for item in items]
    return np.stack(X).astype(np.float32), np.asarray(y, dtype="<U2")


def normalize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0).astype(np.float32)
    scale = X.std(axis=0).astype(np.float32)
    scale[scale == 0.0] = 1.0
    return ((X - mean) / scale).astype(np.float32), mean, scale


def normalize_apply(X: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((X - mean) / scale).astype(np.float32)


def fit_sgd(X: np.ndarray, y: np.ndarray, seed: int) -> SGDClassifier:
    clf = SGDClassifier(
        loss="log_loss",
        alpha=1e-4,
        class_weight="balanced",
        max_iter=4000,
        tol=1e-3,
        random_state=seed,
    )
    clf.fit(X, y)
    return clf


def predict_hierarchical(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, seed: int) -> np.ndarray:
    y_sc = np.where(y_train == "SC", "SC", "CARCACA")
    sc_model = fit_sgd(X_train, y_sc, seed)

    non_sc = y_train != "SC"
    y_cv = np.where(y_train[non_sc] == "CV", "CV", "LATERAL")
    cv_model = fit_sgd(X_train[non_sc], y_cv, seed + 1)

    side = np.isin(y_train, ["CE", "CD"])
    side_model = fit_sgd(X_train[side], y_train[side], seed + 2)

    pred: list[str] = []
    for x in X_test:
        row = x.reshape(1, -1)
        p_sc = str(sc_model.predict(row)[0])
        if p_sc == "SC":
            pred.append("SC")
            continue
        p_cv = str(cv_model.predict(row)[0])
        if p_cv == "CV":
            pred.append("CV")
            continue
        pred.append(str(side_model.predict(row)[0]))
    return np.asarray(pred, dtype="<U2")


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    idx = {label: i for i, label in enumerate(CLASS_ORDER)}
    mat = np.zeros((4, 4), dtype=np.int32)
    for gt, pred in zip(y_true.tolist(), y_pred.tolist()):
        mat[idx[gt], idx[pred]] += 1
    return mat


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mat = confusion(y_true, y_pred)
    f1s = []
    for i in range(4):
        tp = float(mat[i, i])
        fp = float(mat[:, i].sum() - tp)
        fn = float(mat[i, :].sum() - tp)
        precision = tp / max(1.0, tp + fp)
        recall = tp / max(1.0, tp + fn)
        f1s.append(0.0 if precision + recall == 0.0 else 2 * precision * recall / (precision + recall))
    return float(np.mean(f1s))


def critical_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    counts = Counter()
    for gt, pred in zip(y_true.tolist(), y_pred.tolist()):
        if gt in {"CE", "CD"} and pred == "CV":
            counts["cecd_para_cv"] += 1
        if gt in {"CE", "CD"} and pred == "SC":
            counts["cecd_para_sc"] += 1
        if gt == "CV" and pred in {"CE", "CD"}:
            counts["cv_para_cecd"] += 1
        if gt == "SC" and pred != "SC":
            counts["sc_para_carcaca"] += 1
    return {key: int(counts[key]) for key in ["cecd_para_cv", "cecd_para_sc", "cv_para_cecd", "sc_para_carcaca"]}


def evaluate_variant(items: list[Item], variant: str, mode: str, seed: int) -> dict[str, object]:
    train_items, test_items = split_items(items, seed)
    X_train, y_train = extract_matrix(train_items, variant)
    X_test, y_test = extract_matrix(test_items, variant)
    X_train_n, mean, scale = normalize_fit(X_train)
    X_test_n = normalize_apply(X_test, mean, scale)
    if mode == "flat":
        model = fit_sgd(X_train_n, y_train, seed)
        pred = model.predict(X_test_n).astype("<U2")
    elif mode == "hier":
        pred = predict_hierarchical(X_train_n, y_train, X_test_n, seed)
    else:
        raise ValueError(mode)
    crit = critical_counts(y_test, pred)
    return {
        "variant": variant,
        "mode": mode,
        "seed": seed,
        "train_n": len(train_items),
        "test_n": len(test_items),
        "acc": float(np.mean(y_test == pred)),
        "macro_f1": macro_f1(y_test, pred),
        **crit,
    }


def predict_hard(items: list[Item], variant: str, mode: str, hard_paths: list[Path]) -> list[dict[str, str]]:
    X, y = extract_matrix(items, variant)
    Xn, mean, scale = normalize_fit(X)
    Xh = np.stack([feature(path, variant) for path in hard_paths]).astype(np.float32)
    Xh_n = normalize_apply(Xh, mean, scale)
    if mode == "flat":
        model = fit_sgd(Xn, y, 999)
        pred = model.predict(Xh_n).astype("<U2")
    else:
        pred = predict_hierarchical(Xn, y, Xh_n, 999)
    rows = []
    for idx, (path, p) in enumerate(zip(hard_paths, pred.tolist()), start=1):
        rows.append({"idx": idx, "arquivo": str(path), "variant": variant, "mode": mode, "pred": p})
    return rows


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["variant"]), str(row["mode"]))].append(row)
    out: list[dict[str, object]] = []
    metrics = ["acc", "macro_f1", "cecd_para_cv", "cecd_para_sc", "cv_para_cecd", "sc_para_carcaca"]
    for (variant, mode), group in sorted(grouped.items()):
        rec: dict[str, object] = {"variant": variant, "mode": mode, "n_splits": len(group)}
        for metric in metrics:
            vals = np.asarray([float(g[metric]) for g in group], dtype=np.float32)
            rec[f"{metric}_mean"] = f"{float(vals.mean()):.6f}"
            rec[f"{metric}_max"] = f"{float(vals.max()):.6f}"
        out.append(rec)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    items = load_items()
    hard_paths = sorted(HARD_DIR.glob("*.png"))
    variants = ["baseline", "baseline_norm", "baseline_shape", "baseline_norm_shape"]
    modes = ["flat", "hier"]

    dataset_rows = []
    for label in CLASS_ORDER:
        class_items = [item for item in items if item.label == label]
        dataset_rows.append({"classe": label, "arquivos": len(class_items), "grupos": len({item.group for item in class_items})})
    write_csv(args.output_dir / "dataset_resumo.csv", dataset_rows, ["classe", "arquivos", "grupos"])

    eval_rows: list[dict[str, object]] = []
    for variant in variants:
        for mode in modes:
            for seed in SEEDS:
                print(f"[EVAL] {variant} {mode} seed={seed}", flush=True)
                eval_rows.append(evaluate_variant(items, variant, mode, seed))
    eval_fields = ["variant", "mode", "seed", "train_n", "test_n", "acc", "macro_f1", "cecd_para_cv", "cecd_para_sc", "cv_para_cecd", "sc_para_carcaca"]
    write_csv(args.output_dir / "avaliacao_repeated_group_split.csv", eval_rows, eval_fields)
    summary = summarize(eval_rows)
    summary_fields = list(summary[0].keys())
    write_csv(args.output_dir / "resumo_avaliacao_repeated_group_split.csv", summary, summary_fields)

    hard_rows: list[dict[str, str]] = []
    for variant in variants:
        for mode in modes:
            print(f"[HARD] {variant} {mode}", flush=True)
            hard_rows.extend(predict_hard(items, variant, mode, hard_paths))
    write_csv(args.output_dir / "predicoes_79_conflitos_por_candidato.csv", hard_rows, ["idx", "arquivo", "variant", "mode", "pred"])
    hard_summary: list[dict[str, object]] = []
    by_model: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for row in hard_rows:
        by_model[(row["variant"], row["mode"])][row["pred"]] += 1
    for (variant, mode), counter in sorted(by_model.items()):
        hard_summary.append({"variant": variant, "mode": mode, **{f"pred_{label}": counter.get(label, 0) for label in CLASS_ORDER}})
    write_csv(args.output_dir / "resumo_predicoes_79_conflitos.csv", hard_summary, ["variant", "mode", "pred_SC", "pred_CE", "pred_CD", "pred_CV"])

    with (args.output_dir / "README.txt").open("w", encoding="utf-8") as fp:
        fp.write("Estudo experimental de melhorias da triagem S6 CE/CD/CV/SC.\n")
        fp.write("Nao sobrescreve modelo de runtime.\n")
        fp.write("Sem espelhamento geometrico, para preservar fundo/camera real.\n")
        fp.write("Variantes: baseline, baseline_norm, baseline_shape, baseline_norm_shape.\n")
        fp.write("Modos: flat e hierarquico.\n")
        fp.write("Avaliacao: 10 splits por grupos + predicao nas 79 imagens dificeis.\n")
    print(args.output_dir)


if __name__ == "__main__":
    main()
