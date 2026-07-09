from __future__ import annotations

import argparse
import csv
import itertools
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


BASE_SOURCE_TAG = "02-04 - OK"
FOCUS_234 = (2, 3, 4)
FOCUS_456 = (4, 5, 6)


@dataclass
class ModelBundle:
    feature_names: list[str]
    base_model: Pipeline
    specialist_234: Pipeline | None
    specialist_456: Pipeline | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-train-csv",
        default="resultados/classificador_raw_anatomico_fullres_2026-04-15/features_raw_anatomico.csv",
    )
    parser.add_argument(
        "--extra-features-csv",
        default="resultados/inferencia_multidia_31-03_01-04_raw_anatomico_2026-04-18_100ppd_features/features_extraidas.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/modelos_focados_multidia_2026-04-18",
    )
    parser.add_argument("--seed", type=int, default=20260418)
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open("r", newline="", encoding="utf-8")))


def normalize_base_rows(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for row in rows:
        classe = int(row["classe_manual_num"])
        if classe not in {1, 2, 3, 4, 5}:
            continue
        row2 = dict(row)
        row2["source_tag"] = BASE_SOURCE_TAG
        row2["source_root"] = "resultados/classificador_raw_anatomico_fullres_2026-04-15/features_raw_anatomico.csv"
        row2["classe_manual_texto"] = ""
        out.append(row2)
    return out


def normalize_extra_rows(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for row in rows:
        classe = int(row["classe_manual_num"])
        if classe not in {1, 2, 3, 4, 5, 6}:
            continue
        row2 = dict(row)
        out.append(row2)
    return out


def feature_names_from_rows(rows: list[dict]) -> list[str]:
    return [
        key
        for key in rows[0].keys()
        if key
        not in {
            "source_tag",
            "source_root",
            "arquivo",
            "caminho",
            "classe_manual_pasta",
            "classe_manual_num",
            "classe_manual_texto",
            "triagem_sigla",
            "classe_pred_regra_num",
        }
    ]


def build_matrix(rows: list[dict], feature_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray([[float(row[name]) for name in feature_names] for row in rows], dtype=np.float32)
    y = np.asarray([int(row["classe_manual_num"]) for row in rows], dtype=np.int32)
    return x, y


def fit_svc(x_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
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
    pipe.fit(x_train, y_train)
    return pipe


def fit_logreg(x_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(
                    max_iter=4000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    pipe.fit(x_train, y_train)
    return pipe


def oversample_rows(rows: list[dict], seed: int, min_target: int = 80) -> list[dict]:
    by_class: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_class[int(row["classe_manual_num"])].append(row)
    if not by_class:
        return []
    rng = random.Random(seed)
    target = max(max(len(bucket) for bucket in by_class.values()), min_target)
    out: list[dict] = []
    for class_value, bucket in sorted(by_class.items()):
        bucket2 = bucket[:]
        while len(bucket2) < target:
            bucket2.append(dict(rng.choice(bucket)))
        out.extend(bucket2)
    return out


def fit_bundle(train_rows: list[dict], feature_names: list[str]) -> ModelBundle:
    x_train, y_train = build_matrix(train_rows, feature_names)
    base_model = fit_svc(x_train, y_train)

    specialist_234 = None
    rows_234 = [row for row in train_rows if int(row["classe_manual_num"]) in FOCUS_234]
    if len({int(row["classe_manual_num"]) for row in rows_234}) >= 2:
        x_234, y_234 = build_matrix(rows_234, feature_names)
        specialist_234 = fit_svc(x_234, y_234)

    specialist_456 = None
    rows_456 = [row for row in train_rows if int(row["classe_manual_num"]) in FOCUS_456]
    if len({int(row["classe_manual_num"]) for row in rows_456}) >= 2:
        rows_456_aug = oversample_rows(rows_456, seed=20260418, min_target=80)
        x_456, y_456 = build_matrix(rows_456_aug, feature_names)
        specialist_456 = fit_logreg(x_456, y_456)

    return ModelBundle(
        feature_names=feature_names,
        base_model=base_model,
        specialist_234=specialist_234,
        specialist_456=specialist_456,
    )


def full_probs(model: Pipeline, vector: np.ndarray, classes_all: list[int]) -> np.ndarray:
    probs = model.predict_proba(vector[None, :])[0]
    classes = model.classes_.astype(int)
    arr = np.zeros(len(classes_all), dtype=np.float32)
    for idx, class_value in enumerate(classes_all):
        if class_value in classes:
            arr[idx] = float(probs[int(np.where(classes == class_value)[0][0])])
    return arr


def top2_classes(probs: np.ndarray, classes_all: list[int]) -> tuple[int, int, float]:
    order = np.argsort(probs)[::-1]
    c1 = classes_all[int(order[0])]
    c2 = classes_all[int(order[1])] if len(order) > 1 else c1
    margin = float(probs[int(order[0])] - probs[int(order[1])]) if len(order) > 1 else 1.0
    return c1, c2, margin


def specialist_predict(model: Pipeline | None, vector: np.ndarray) -> tuple[int | None, float]:
    if model is None:
        return None, 0.0
    probs = model.predict_proba(vector[None, :])[0]
    classes = model.classes_.astype(int)
    idx = int(np.argmax(probs))
    return int(classes[idx]), float(probs[idx])


def apply_focused_hybrid(
    bundle: ModelBundle,
    row: dict,
    thr_234_margin: float,
    thr_234_conf: float,
    thr_456_margin: float,
    thr_456_conf: float,
) -> dict:
    vector = np.asarray([float(row[name]) for name in bundle.feature_names], dtype=np.float32)
    base_probs = full_probs(bundle.base_model, vector, [1, 2, 3, 4, 5, 6])
    base_pred = int(bundle.base_model.predict(vector[None, :])[0])
    pred = int(base_pred)
    used = ""

    top1, top2, margin = top2_classes(base_probs, [1, 2, 3, 4, 5, 6])
    top_pair = {top1, top2}

    if bundle.specialist_234 is not None and top_pair.issubset(set(FOCUS_234)) and margin <= thr_234_margin:
        spec_pred, spec_conf = specialist_predict(bundle.specialist_234, vector)
        if spec_pred is not None and spec_conf >= thr_234_conf:
            pred = int(spec_pred)
            used = "spec_234"

    top1_after = pred
    if bundle.specialist_456 is not None and (top1_after in FOCUS_456 or top_pair.issubset(set(FOCUS_456))) and margin <= thr_456_margin:
        spec_pred, spec_conf = specialist_predict(bundle.specialist_456, vector)
        if spec_pred is not None and spec_conf >= thr_456_conf:
            pred = int(spec_pred)
            used = "spec_456"

    return {
        "base_pred": base_pred,
        "focused_pred": pred,
        "used": used,
        "base_probs": base_probs,
        "margin": margin,
    }


def per_class_accuracy(rows: list[dict], pred_col: str) -> dict[int, float]:
    by_class: dict[int, list[int]] = defaultdict(list)
    for row in rows:
        cls = int(row["classe_manual_num"])
        by_class[cls].append(1 if int(row[pred_col]) == cls else 0)
    return {cls: float(np.mean(vals)) for cls, vals in by_class.items()}


def score_focus(rows: list[dict], pred_col: str) -> tuple[float, float, float, float, float]:
    per_class = per_class_accuracy(rows, pred_col)
    focus_values = [per_class.get(cls, 0.0) for cls in [2, 3, 4] if cls in per_class]
    high_values = [per_class.get(cls, 0.0) for cls in [5, 6] if cls in per_class]
    overall = float(np.mean([1 if int(row[pred_col]) == int(row["classe_manual_num"]) else 0 for row in rows])) if rows else 0.0
    macro_focus = float(np.mean(focus_values)) if focus_values else 0.0
    macro_high = float(np.mean(high_values)) if high_values else 0.0
    return (
        round(macro_focus, 6),
        round(per_class.get(3, 0.0), 6),
        round(per_class.get(4, 0.0), 6),
        round(macro_high, 6),
        round(overall, 6),
    )


def write_csv(path: Path, rows: list[dict], headers: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def split_train_calib(rows: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["source_tag"], int(row["classe_manual_num"]))].append(row)

    train_rows: list[dict] = []
    calib_rows: list[dict] = []
    rng = random.Random(seed)
    for key, bucket in sorted(grouped.items()):
        bucket2 = bucket[:]
        rng.shuffle(bucket2)
        n = len(bucket2)
        if n >= 8:
            n_calib = max(2, int(round(n * 0.30)))
        elif n >= 4:
            n_calib = 1
        else:
            n_calib = 0
        calib_rows.extend(bucket2[:n_calib])
        train_rows.extend(bucket2[n_calib:])
    return train_rows, calib_rows


def confusion_rows(rows: list[dict], pred_col: str, model_name: str) -> list[dict]:
    mat = confusion_matrix(
        [int(row["classe_manual_num"]) for row in rows],
        [int(row[pred_col]) for row in rows],
        labels=[1, 2, 3, 4, 5, 6],
    )
    out: list[dict] = []
    for idx, class_value in enumerate([1, 2, 3, 4, 5, 6]):
        out.append(
            {
                "modelo": model_name,
                "classe_real_num": class_value,
                "pred_1": int(mat[idx, 0]),
                "pred_2": int(mat[idx, 1]),
                "pred_3": int(mat[idx, 2]),
                "pred_4": int(mat[idx, 3]),
                "pred_5": int(mat[idx, 4]),
                "pred_6": int(mat[idx, 5]),
            }
        )
    return out


def evaluate_holdout(
    base_rows: list[dict],
    extra_rows: list[dict],
    holdout_source: str,
    seed: int,
    output_dir: Path,
) -> dict:
    train_extra_all = [row for row in extra_rows if row["source_tag"] != holdout_source]
    test_rows = [row for row in extra_rows if row["source_tag"] == holdout_source]
    train_extra, calib_rows = split_train_calib(train_extra_all, seed)
    train_rows = base_rows + train_extra

    feature_names = feature_names_from_rows(base_rows)
    bundle = fit_bundle(train_rows, feature_names)

    calib_pred_rows = []
    for row in calib_rows:
        payload = apply_focused_hybrid(bundle, row, 0.15, 0.55, 0.15, 0.55)
        row2 = dict(row)
        row2["base_pred"] = payload["base_pred"]
        row2["focused_pred"] = payload["focused_pred"]
        row2["specialist_used"] = payload["used"]
        calib_pred_rows.append(row2)

    threshold_grid = {
        "thr_234_margin": [0.05, 0.10, 0.15, 0.20, 0.25],
        "thr_234_conf": [0.45, 0.50, 0.55, 0.60, 0.65],
        "thr_456_margin": [0.05, 0.10, 0.15, 0.20, 0.25],
        "thr_456_conf": [0.45, 0.50, 0.55, 0.60, 0.65],
    }

    best_score = None
    best_thresholds = None
    best_calib_rows = None
    for values in itertools.product(
        threshold_grid["thr_234_margin"],
        threshold_grid["thr_234_conf"],
        threshold_grid["thr_456_margin"],
        threshold_grid["thr_456_conf"],
    ):
        t234m, t234c, t456m, t456c = values
        rows_candidate: list[dict] = []
        for row in calib_rows:
            payload = apply_focused_hybrid(bundle, row, t234m, t234c, t456m, t456c)
            row2 = dict(row)
            row2["base_pred"] = payload["base_pred"]
            row2["focused_pred"] = payload["focused_pred"]
            row2["specialist_used"] = payload["used"]
            rows_candidate.append(row2)
        score = score_focus(rows_candidate, "focused_pred")
        if best_score is None or score > best_score:
            best_score = score
            best_thresholds = {
                "thr_234_margin": t234m,
                "thr_234_conf": t234c,
                "thr_456_margin": t456m,
                "thr_456_conf": t456c,
            }
            best_calib_rows = rows_candidate

    assert best_thresholds is not None and best_calib_rows is not None

    test_pred_rows: list[dict] = []
    for row in test_rows:
        payload = apply_focused_hybrid(
            bundle,
            row,
            best_thresholds["thr_234_margin"],
            best_thresholds["thr_234_conf"],
            best_thresholds["thr_456_margin"],
            best_thresholds["thr_456_conf"],
        )
        row2 = dict(row)
        row2["base_pred"] = payload["base_pred"]
        row2["focused_pred"] = payload["focused_pred"]
        row2["specialist_used"] = payload["used"]
        row2["base_margin"] = round(payload["margin"], 6)
        test_pred_rows.append(row2)

    summary_rows = []
    for model_name, pred_col in [("base_balanced_aug", "base_pred"), ("focused_hybrid_v2", "focused_pred")]:
        y_true = np.asarray([int(row["classe_manual_num"]) for row in test_pred_rows], dtype=np.int32)
        y_pred = np.asarray([int(row[pred_col]) for row in test_pred_rows], dtype=np.int32)
        acc = float(accuracy_score(y_true, y_pred)) if len(y_true) else 0.0
        macro_f1 = float(f1_score(y_true, y_pred, average="macro")) if len(y_true) else 0.0
        per_class = per_class_accuracy(test_pred_rows, pred_col)
        summary_rows.append(
            {
                "holdout_source": holdout_source,
                "modelo": model_name,
                "total": len(test_pred_rows),
                "acc": round(acc, 6),
                "macro_f1": round(macro_f1, 6),
                "acc_c1": round(per_class.get(1, 0.0), 6),
                "acc_c2": round(per_class.get(2, 0.0), 6),
                "acc_c3": round(per_class.get(3, 0.0), 6),
                "acc_c4": round(per_class.get(4, 0.0), 6),
                "acc_c5": round(per_class.get(5, 0.0), 6),
                "acc_c6": round(per_class.get(6, 0.0), 6),
                "macro_234": round(float(np.mean([per_class.get(c, 0.0) for c in [2, 3, 4] if c in per_class])) if per_class else 0.0, 6),
                "macro_56": round(float(np.mean([per_class.get(c, 0.0) for c in [5, 6] if c in per_class])) if any(c in per_class for c in [5, 6]) else 0.0, 6),
            }
        )

    holdout_dir = output_dir / holdout_source.replace("/", "_")
    ensure_dir(holdout_dir)
    write_csv(holdout_dir / "predicoes_teste.csv", test_pred_rows, list(test_pred_rows[0].keys()))
    write_csv(holdout_dir / "predicoes_calibracao_melhor.csv", best_calib_rows, list(best_calib_rows[0].keys()))
    write_csv(holdout_dir / "resumo.csv", summary_rows, list(summary_rows[0].keys()))

    conf_rows = []
    conf_rows.extend(confusion_rows(test_pred_rows, "base_pred", "base_balanced_aug"))
    conf_rows.extend(confusion_rows(test_pred_rows, "focused_pred", "focused_hybrid_v2"))
    write_csv(
        holdout_dir / "matriz_confusao.csv",
        conf_rows,
        ["modelo", "classe_real_num", "pred_1", "pred_2", "pred_3", "pred_4", "pred_5", "pred_6"],
    )

    meta = holdout_dir / "README.md"
    with meta.open("w", encoding="utf-8") as fp:
        fp.write(f"# Holdout {holdout_source}\n\n")
        fp.write(f"- treino base 02-04: `{len(base_rows)}` linhas\n")
        fp.write(f"- treino extra usado: `{len(train_extra)}` linhas\n")
        fp.write(f"- calibracao extra: `{len(calib_rows)}` linhas\n")
        fp.write(f"- teste holdout: `{len(test_rows)}` linhas\n")
        fp.write(f"- thresholds escolhidos: `{best_thresholds}`\n")
        fp.write("- foco: refino 02/03/04 e cabeca alta 04/05/06\n")

    return {
        "summary_rows": summary_rows,
        "thresholds": best_thresholds,
    }


def train_final_all_sources(base_rows: list[dict], extra_rows: list[dict], output_dir: Path) -> None:
    feature_names = feature_names_from_rows(base_rows)
    all_rows = base_rows + extra_rows
    bundle = fit_bundle(all_rows, feature_names)

    pred_rows: list[dict] = []
    for row in extra_rows:
        payload = apply_focused_hybrid(bundle, row, 0.15, 0.55, 0.15, 0.55)
        row2 = {
            "source_tag": row["source_tag"],
            "arquivo": row["arquivo"],
            "classe_manual_num": int(row["classe_manual_num"]),
            "base_pred": payload["base_pred"],
            "focused_pred": payload["focused_pred"],
            "specialist_used": payload["used"],
        }
        pred_rows.append(row2)

    summary_rows = []
    for model_name, pred_col in [("base_balanced_all", "base_pred"), ("focused_hybrid_v2_all", "focused_pred")]:
        per_class = per_class_accuracy(pred_rows, pred_col)
        acc = float(np.mean([1 if int(row[pred_col]) == int(row["classe_manual_num"]) else 0 for row in pred_rows])) if pred_rows else 0.0
        summary_rows.append(
            {
                "modelo": model_name,
                "total": len(pred_rows),
                "acc": round(acc, 6),
                "acc_c1": round(per_class.get(1, 0.0), 6),
                "acc_c2": round(per_class.get(2, 0.0), 6),
                "acc_c3": round(per_class.get(3, 0.0), 6),
                "acc_c4": round(per_class.get(4, 0.0), 6),
                "acc_c5": round(per_class.get(5, 0.0), 6),
                "acc_c6": round(per_class.get(6, 0.0), 6),
            }
        )

    final_dir = output_dir / "final_all_sources"
    ensure_dir(final_dir)
    write_csv(final_dir / "predicoes_in_sample.csv", pred_rows, list(pred_rows[0].keys()))
    write_csv(final_dir / "resumo_in_sample.csv", summary_rows, list(summary_rows[0].keys()))


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    base_rows = normalize_base_rows(load_rows(Path(args.base_train_csv)))
    extra_rows = normalize_extra_rows(load_rows(Path(args.extra_features_csv)))

    all_summary_rows: list[dict] = []
    for holdout_source in sorted({row["source_tag"] for row in extra_rows}):
        result = evaluate_holdout(base_rows, extra_rows, holdout_source, args.seed, output_dir)
        all_summary_rows.extend(result["summary_rows"])

    write_csv(output_dir / "resumo_holdouts.csv", all_summary_rows, list(all_summary_rows[0].keys()))
    train_final_all_sources(base_rows, extra_rows, output_dir)

    with (output_dir / "README.md").open("w", encoding="utf-8") as fp:
        fp.write("# Modelos focados multidia\n\n")
        fp.write("Objetivos:\n")
        fp.write("- reforcar a separacao entre 02 / 03 / 04\n")
        fp.write("- incorporar supervisao adicional para 05 / 06 usando as pastas do frigorifico\n\n")
        fp.write("Entradas:\n")
        fp.write(f"- base 02-04: `{args.base_train_csv}`\n")
        fp.write(f"- extras 31-03/01-04: `{args.extra_features_csv}`\n")


if __name__ == "__main__":
    main()
