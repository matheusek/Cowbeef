from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estudar_melhorias_triagem_4classes_s6 as estudo
import testar_treinadores_triagem_4classes_s6 as trein

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "banco de dados" / "Separação de Carcaças - CE_CD_CV_SC_2"
OUTPUT_PATH = ROOT / "models" / "prima_triagem_carcaca_4classes_logreg_baseline_candidate.npz"

CLASS_DIRS = {
    "SC": TRAIN_DIR / "Carcaça SC",
    "CE": TRAIN_DIR / "Carcaça CE",
    "CD": TRAIN_DIR / "Carcaça CD",
    "CV": TRAIN_DIR / "Carcaça CV",
}
VARIANT = "baseline"
TRAINER = "logreg_lbfgs_c1"
SEED = 42
RESIZE_WH = (28, 64)
HIST_BINS = 12


def main() -> None:
    items = []
    for label, d in CLASS_DIRS.items():
        for p in sorted(d.glob("*.png")):
            items.append((p, label))

    X = np.stack([estudo.feature(p, VARIANT) for p, _ in items]).astype(np.float32)
    y = np.asarray([label for _, label in items], dtype="<U2")
    X_n, mean, scale = estudo.normalize_fit(X)
    bundle = trein.fit_bundle(X_n, y, TRAINER, SEED)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUTPUT_PATH,
        classes=bundle.classes,
        mean=mean,
        scale=scale,
        coef=bundle.coef,
        intercept=bundle.intercept,
        resize_wh=np.asarray(RESIZE_WH, dtype=np.int32),
        hist_bins=np.asarray([HIST_BINS], dtype=np.int32),
    )
    print(f"Treinado em {len(items)} imagens de {TRAIN_DIR.name}")
    print(f"variant={VARIANT} trainer={TRAINER} seed={SEED}")
    print("Salvo em:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
