from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

import testar_segregador_triagem_s6 as seg


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "resultados/segregador_triagem_s6_candidate_2026-06-26"
MODEL_DIR = ROOT / "models"

STAGE1_MODEL = MODEL_DIR / "prima_triagem_stage1_sc_cecd_cv_logreg_norm_shape_candidate.npz"
STAGE2_MODEL = MODEL_DIR / "prima_triagem_stage2_ce_cd_logreg_norm_shape_candidate.npz"


def ordered_params(model, order: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    classes = np.asarray(model.classes_).astype(str)
    coef = np.asarray(model.coef_, dtype=np.float32)
    intercept = np.asarray(model.intercept_, dtype=np.float32)
    if coef.shape[0] == 1 and len(classes) == 2:
        coef = np.concatenate([-coef, coef], axis=0)
        intercept = np.concatenate([-intercept, intercept], axis=0)
    order_idx = [int(np.where(classes == label)[0][0]) for label in order]
    return (
        np.asarray(order, dtype="<U5"),
        coef[order_idx].astype(np.float32),
        intercept[order_idx].astype(np.float32),
    )


def save_model(path: Path, classes: np.ndarray, mean: np.ndarray, scale: np.ndarray, coef: np.ndarray, intercept: np.ndarray, stage: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        classes=classes,
        mean=mean.astype(np.float32),
        scale=np.where(scale.astype(np.float32) == 0.0, 1.0, scale.astype(np.float32)),
        coef=coef.astype(np.float32),
        intercept=intercept.astype(np.float32),
        feature_variant=np.asarray(["baseline_norm_shape"], dtype="<U32"),
        trainer=np.asarray(["LogisticRegression_lbfgs_balanced"], dtype="<U64"),
        c_value=np.asarray([0.3], dtype=np.float32),
        stage=np.asarray([stage], dtype="<U32"),
    )


def predict_npz(model_path: Path, X_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(model_path, allow_pickle=False)
    classes = data["classes"].astype(str)
    scores = (X_norm @ data["coef"].astype(np.float32).T) + data["intercept"].astype(np.float32)
    pred = classes[np.argmax(scores, axis=1)]
    return pred.astype("<U5"), scores.astype(np.float32)


def predict_candidate(stage1_path: Path, stage2_path: Path, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stage1 = np.load(stage1_path, allow_pickle=False)
    mean = stage1["mean"].astype(np.float32)
    scale = np.where(stage1["scale"].astype(np.float32) == 0.0, 1.0, stage1["scale"].astype(np.float32))
    Xn = ((X - mean) / scale).astype(np.float32)
    stage_pred, stage_scores = predict_npz(stage1_path, Xn)
    side_pred, side_scores = predict_npz(stage2_path, Xn)
    final = np.asarray([side if stg == "CE_CD" else stg for stg, side in zip(stage_pred.tolist(), side_pred.tolist())], dtype="<U5")
    return final, stage_scores, side_scores


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    items = seg.load_items()
    X, y = seg.extract_matrix(items, "baseline_norm_shape")
    Xn, mean, scale = seg.normalize_fit(X)

    y_stage1 = np.where(np.isin(y, ["CE", "CD"]), "CE_CD", y).astype("<U5")
    stage1 = seg.fit_logreg(Xn, y_stage1, c_value=0.3)
    side_mask = np.isin(y, ["CE", "CD"])
    stage2 = seg.fit_logreg(Xn[side_mask], y[side_mask].astype("<U2"), c_value=0.3)

    classes1, coef1, intercept1 = ordered_params(stage1, seg.STAGE1_ORDER)
    classes2, coef2, intercept2 = ordered_params(stage2, seg.SIDE_ORDER)
    save_model(STAGE1_MODEL, classes1, mean, scale, coef1, intercept1, "stage1_sc_cecd_cv")
    save_model(STAGE2_MODEL, classes2, mean, scale, coef2, intercept2, "stage2_ce_cd")

    pred_train, stage_scores, side_scores = predict_candidate(STAGE1_MODEL, STAGE2_MODEL, X)
    train_rows = []
    for item, gt, pred in zip(items, y.tolist(), pred_train.tolist()):
        train_rows.append({"arquivo": str(item.path), "classe_real": gt, "classe_pred": pred, "acerto": int(gt == pred)})
    write_csv(args.output_dir / "predicoes_base_2_treino_final.csv", train_rows, ["arquivo", "classe_real", "classe_pred", "acerto"])

    hard_paths = sorted(seg.HARD_DIR.glob("*.png"))
    Xh = np.stack([seg.featmod.feature(path, "baseline_norm_shape") for path in hard_paths]).astype(np.float32)
    pred_hard, hard_stage_scores, hard_side_scores = predict_candidate(STAGE1_MODEL, STAGE2_MODEL, Xh)
    hard_rows = []
    for idx, path in enumerate(hard_paths, start=1):
        hard_rows.append(
            {
                "idx": idx,
                "arquivo": str(path),
                "pred": str(pred_hard[idx - 1]),
                "stage1_score_sc": float(hard_stage_scores[idx - 1, 0]),
                "stage1_score_ce_cd": float(hard_stage_scores[idx - 1, 1]),
                "stage1_score_cv": float(hard_stage_scores[idx - 1, 2]),
                "stage2_score_ce": float(hard_side_scores[idx - 1, 0]),
                "stage2_score_cd": float(hard_side_scores[idx - 1, 1]),
            }
        )
    write_csv(
        args.output_dir / "predicoes_79_dificeis_candidate.csv",
        hard_rows,
        [
            "idx",
            "arquivo",
            "pred",
            "stage1_score_sc",
            "stage1_score_ce_cd",
            "stage1_score_cv",
            "stage2_score_ce",
            "stage2_score_cd",
        ],
    )

    summary_rows = []
    train_counter = Counter((gt, pred) for gt, pred in zip(y.tolist(), pred_train.tolist()))
    for gt in seg.CLASS_ORDER:
        for pred in seg.CLASS_ORDER:
            summary_rows.append({"conjunto": "base_2_treino_final", "classe_real": gt, "classe_pred": pred, "quantidade": train_counter.get((gt, pred), 0)})
    hard_counter = Counter(pred_hard.tolist())
    for pred in seg.CLASS_ORDER:
        summary_rows.append({"conjunto": "79_dificeis", "classe_real": "", "classe_pred": pred, "quantidade": hard_counter.get(pred, 0)})
    write_csv(args.output_dir / "resumo_candidate.csv", summary_rows, ["conjunto", "classe_real", "classe_pred", "quantidade"])

    with (args.output_dir / "README.txt").open("w", encoding="utf-8") as fp:
        fp.write("Candidato segregador triagem S6.\n")
        fp.write("Feature: baseline_norm_shape.\n")
        fp.write("Treinador: LogisticRegression lbfgs class_weight=balanced C=0.3.\n")
        fp.write(f"Stage1: {STAGE1_MODEL}\n")
        fp.write(f"Stage2: {STAGE2_MODEL}\n")
        fp.write("Nao substitui o modelo atual da runtime.\n")

    print(f"stage1={STAGE1_MODEL}")
    print(f"stage2={STAGE2_MODEL}")
    print(f"output={args.output_dir}")


if __name__ == "__main__":
    main()
