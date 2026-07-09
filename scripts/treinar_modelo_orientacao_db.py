from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = ROOT / "scripts" / "testar_percentual_gordura.py"
INPUT_DIR = ROOT / "banco de dados" / "rotulacao_manual_orientacao_15_2026-03-17"
MODEL_PATH = ROOT / "models" / "prima_orientacao_grabcut_crop_logreg_runtime.npz"
REPORT_DIR = ROOT / "resultados_debug_carcaca_rotulacao_2026-03-25" / "treino_modelo_orientacao_db"


def load_base_module():
    spec = importlib.util.spec_from_file_location("prima_treino_base", BASE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BASE = load_base_module()


def parse_manual_label(path: Path) -> str | None:
    name = path.name.upper()
    if name.endswith("_CE.JPG") or "(CE)" in name:
        return "CE"
    if name.endswith("_CD.JPG") or "(CD)" in name:
        return "CD"
    if name.endswith("_CV.JPG") or "CARCACA_VIRADA" in name:
        return "CV"
    return None


def build_dataset() -> tuple[np.ndarray, np.ndarray, list[str]]:
    X: list[np.ndarray] = []
    y: list[str] = []
    names: list[str] = []
    for path in sorted(INPUT_DIR.rglob("*.jpg")):
        manual = parse_manual_label(path)
        if manual is None:
            continue
        rgb, ycbcr, _ = BASE.carregar_arrays(path)
        yy, cb, cr = [ycbcr[..., idx] for idx in range(3)]
        carcaca = BASE.segmentar_carcaca_grabcut_crop(rgb, yy, cb, cr)
        center_x, _ = BASE.calcular_linha_central(carcaca)
        features, *_ = BASE.extrair_features_orientacao(carcaca, center_x, yy, cb, cr)
        X.append(BASE.vectorizar_features_orientacao(features))
        y.append(manual)
        names.append(path.name)
    return np.asarray(X, dtype=np.float32), np.asarray(y), names


def main() -> None:
    X, y, names = build_dataset()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    scaler = StandardScaler()
    classifier = LogisticRegression(
        max_iter=5000,
        multi_class="ovr",
        penalty="l1",
        solver="liblinear",
        C=1.0,
        class_weight="balanced",
    )
    pipeline = make_pipeline(StandardScaler(), classifier)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=1)

    X_scaled = scaler.fit_transform(X)
    classifier.fit(X_scaled, y)
    train_pred = classifier.predict(X_scaled)
    train_acc = accuracy_score(y, train_pred)

    scale = np.where(scaler.scale_.astype(np.float32) == 0.0, 1.0, scaler.scale_.astype(np.float32))
    np.savez(
        MODEL_PATH,
        classes=classifier.classes_.astype(str),
        mean=scaler.mean_.astype(np.float32),
        scale=scale,
        coef=classifier.coef_.astype(np.float32),
        intercept=classifier.intercept_.astype(np.float32),
    )

    with (REPORT_DIR / "metricas.txt").open("w", encoding="utf-8") as fp:
        fp.write(f"n={len(y)}\n")
        fp.write(f"feature_dim={X.shape[1]}\n")
        fp.write("model=logreg_l1_ovr_balanced\n")
        fp.write(f"cv_mean_acc={cv_scores.mean():.6f}\n")
        fp.write(f"cv_std_acc={cv_scores.std():.6f}\n")
        fp.write("cv_scores=" + ",".join(f"{score:.6f}" for score in cv_scores) + "\n")
        fp.write(f"train_acc={train_acc:.6f}\n")
        fp.write(f"model_path={MODEL_PATH}\n")

    with (REPORT_DIR / "treino_previsoes.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["arquivo", "manual", "previsto", "divergente"])
        for name, target, pred in zip(names, y, train_pred):
            writer.writerow([name, target, pred, int(target != pred)])


if __name__ == "__main__":
    main()
