from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


META_COLUMNS = {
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features-csv",
        default="",
        help="Mantido por compatibilidade; se informado sozinho, usa apenas este csv.",
    )
    parser.add_argument(
        "--base-features-csv",
        default="resultados/classificador_raw_anatomico_fullres_2026-04-15/features_raw_anatomico.csv",
    )
    parser.add_argument(
        "--extra-features-csv",
        default="resultados/inferencia_multidia_31-03_01-04_current_relative_warm_100ppd/features_extraidas.csv",
    )
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--thr-p5", type=float, default=0.90)
    parser.add_argument("--thr-spec234", type=float, default=0.45)
    return parser.parse_args()


def normalize_base_rows(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for row in rows:
        classe = int(row["classe_manual_num"])
        if classe not in {1, 2, 3, 4, 5}:
            continue
        row2 = dict(row)
        row2["source_tag"] = "02-04 - OK"
        out.append(row2)
    return out


def normalize_extra_rows(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for row in rows:
        classe = int(row["classe_manual_num"])
        if classe not in {1, 2, 3, 4, 5, 6}:
            continue
        out.append(dict(row))
    return out


def load_features_from_rows(rows: list[dict]) -> tuple[list[str], np.ndarray, np.ndarray]:
    feature_names = [k for k in rows[0].keys() if k not in META_COLUMNS]
    x = np.asarray([[float(row[k]) for k in feature_names] for row in rows], dtype=np.float32)
    y = np.asarray([int(row["classe_manual_num"]) for row in rows], dtype=np.int32)
    return feature_names, x, y


def export_base_svc(feature_names: list[str], x: np.ndarray, y: np.ndarray, out_path: Path) -> None:
    mask = np.isin(y, [1, 2, 3, 4, 5])
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x[mask]).astype(np.float32)
    svc = SVC(C=2.0, gamma="scale", kernel="rbf", probability=True, random_state=42)
    svc.fit(x_scaled, y[mask])
    np.savez(
        out_path,
        feature_names=np.asarray(feature_names, dtype="<U128"),
        classes=svc.classes_.astype(np.int32),
        mean=scaler.mean_.astype(np.float32),
        scale=np.where(scaler.scale_.astype(np.float32) == 0.0, 1.0, scaler.scale_.astype(np.float32)),
        support_vectors=svc.support_vectors_.astype(np.float32),
        n_support=svc.n_support_.astype(np.int32),
        dual_coef=svc.dual_coef_.astype(np.float32),
        intercept=svc.intercept_.astype(np.float32),
        gamma=np.asarray(svc._gamma, dtype=np.float32),
        probA=svc.probA_.astype(np.float32),
        probB=svc.probB_.astype(np.float32),
    )


def export_ordinal(feature_names: list[str], x: np.ndarray, y: np.ndarray, out_path: Path) -> None:
    mask = np.isin(y, [1, 2, 3, 4, 5])
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x[mask]).astype(np.float32)
    coef_rows: list[np.ndarray] = []
    intercept_rows: list[float] = []
    for thr in [1, 2, 3, 4]:
        yy = (y[mask] > thr).astype(np.int32)
        clf = LogisticRegression(
            solver="lbfgs",
            class_weight="balanced",
            max_iter=4000,
            random_state=42,
        )
        clf.fit(x_scaled, yy)
        coef_rows.append(clf.coef_[0].astype(np.float32))
        intercept_rows.append(float(clf.intercept_[0]))
    np.savez(
        out_path,
        feature_names=np.asarray(feature_names, dtype="<U128"),
        mean=scaler.mean_.astype(np.float32),
        scale=np.where(scaler.scale_.astype(np.float32) == 0.0, 1.0, scaler.scale_.astype(np.float32)),
        coef=np.asarray(coef_rows, dtype=np.float32),
        intercept=np.asarray(intercept_rows, dtype=np.float32),
    )


def export_specialist_45(feature_names: list[str], x: np.ndarray, y: np.ndarray, out_path: Path, threshold: float) -> None:
    mask = np.isin(y, [4, 5])
    pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(
                    max_iter=5000,
                    class_weight={4: 1.0, 5: 10.0},
                    random_state=42,
                ),
            ),
        ]
    )
    pipe.fit(x[mask], y[mask])
    imp = pipe.named_steps["imp"]
    scaler = pipe.named_steps["scaler"]
    clf = pipe.named_steps["logreg"]
    np.savez(
        out_path,
        feature_names=np.asarray(feature_names, dtype="<U128"),
        median=imp.statistics_.astype(np.float32),
        mean=scaler.mean_.astype(np.float32),
        scale=np.where(scaler.scale_.astype(np.float32) == 0.0, 1.0, scaler.scale_.astype(np.float32)),
        coef=clf.coef_[0].astype(np.float32),
        intercept=np.asarray(clf.intercept_[0], dtype=np.float32),
        classes=clf.classes_.astype(np.int32),
        threshold=np.asarray(threshold, dtype=np.float32),
    )


def export_specialist_234(feature_names: list[str], x: np.ndarray, y: np.ndarray, out_path: Path, threshold: float) -> None:
    mask = np.isin(y, [2, 3, 4])
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x[mask]).astype(np.float32)
    svc = SVC(C=2.0, gamma="scale", kernel="rbf", probability=True, class_weight="balanced", random_state=42)
    svc.fit(x_scaled, y[mask])
    np.savez(
        out_path,
        feature_names=np.asarray(feature_names, dtype="<U128"),
        classes=svc.classes_.astype(np.int32),
        mean=scaler.mean_.astype(np.float32),
        scale=np.where(scaler.scale_.astype(np.float32) == 0.0, 1.0, scaler.scale_.astype(np.float32)),
        support_vectors=svc.support_vectors_.astype(np.float32),
        n_support=svc.n_support_.astype(np.int32),
        dual_coef=svc.dual_coef_.astype(np.float32),
        intercept=svc.intercept_.astype(np.float32),
        gamma=np.asarray(svc._gamma, dtype=np.float32),
        probA=svc.probA_.astype(np.float32),
        probB=svc.probB_.astype(np.float32),
        threshold=np.asarray(threshold, dtype=np.float32),
    )


def main() -> None:
    args = parse_args()
    if args.features_csv:
        rows = list(csv.DictReader(Path(args.features_csv).open("r", newline="", encoding="utf-8")))
    else:
        base_rows = normalize_base_rows(list(csv.DictReader(Path(args.base_features_csv).open("r", newline="", encoding="utf-8"))))
        extra_rows = normalize_extra_rows(list(csv.DictReader(Path(args.extra_features_csv).open("r", newline="", encoding="utf-8"))))
        rows = base_rows + extra_rows
    feature_names, x, y = load_features_from_rows(rows)
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    export_base_svc(feature_names, x, y, models_dir / "prima_multidia_base_svc_runtime_current.npz")
    export_ordinal(feature_names, x, y, models_dir / "prima_multidia_ordinal_runtime_current.npz")
    export_specialist_45(
        feature_names,
        x,
        y,
        models_dir / "prima_multidia_specialist_45_runtime_current.npz",
        threshold=float(args.thr_p5),
    )
    export_specialist_234(
        feature_names,
        x,
        y,
        models_dir / "prima_multidia_specialist_234_runtime_current.npz",
        threshold=float(args.thr_spec234),
    )

    print("Modelos exportados:")
    print(models_dir / "prima_multidia_base_svc_runtime_current.npz")
    print(models_dir / "prima_multidia_ordinal_runtime_current.npz")
    print(models_dir / "prima_multidia_specialist_45_runtime_current.npz")
    print(models_dir / "prima_multidia_specialist_234_runtime_current.npz")


if __name__ == "__main__":
    main()
