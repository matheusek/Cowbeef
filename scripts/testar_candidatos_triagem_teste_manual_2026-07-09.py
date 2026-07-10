from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estudar_melhorias_triagem_4classes_s6 as estudo
import testar_treinadores_triagem_4classes_s6 as trein

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "banco de dados" / "Separação de Carcaças - CE_CD_CV_SC_2"
TEST_DIR = ROOT / "banco de dados" / "Teste Manual Segregacao 2026-07-09"
RUNTIME_MODEL_PATH = ROOT / "models" / "prima_triagem_carcaca_4classes_sgd_runtime.npz"
OUTPUT_DIR = ROOT / "resultados" / "teste_candidatos_triagem_teste_manual_2026-07-09"

CLASS_ORDER = estudo.CLASS_ORDER  # ("SC", "CE", "CD", "CV")
TRAIN_CLASS_DIRS = {
    "SC": TRAIN_DIR / "Carcaça SC",
    "CE": TRAIN_DIR / "Carcaça CE",
    "CD": TRAIN_DIR / "Carcaça CD",
    "CV": TRAIN_DIR / "Carcaça CV",
}
TEST_NAME_RE = re.compile(r"^amostra_(\d+)([a-z]+)\.(png|jpg|jpeg)$", re.IGNORECASE)
VARIANTS = ["baseline", "baseline_norm", "baseline_shape", "baseline_norm_shape"]
TRAINERS = ["sgd_log_loss", "logreg_lbfgs_c03", "logreg_lbfgs_c1", "logreg_lbfgs_c3", "linear_svc_c1", "ridge"]
SEEDS = (42, 999, 7)


@dataclass(frozen=True)
class Item:
    path: Path
    label: str


def load_train_items() -> list[Item]:
    items: list[Item] = []
    for label, class_dir in TRAIN_CLASS_DIRS.items():
        for path in sorted(class_dir.glob("*.png")):
            items.append(Item(path=path, label=label))
    return items


def load_test_items() -> list[Item]:
    items: list[Item] = []
    unmatched: list[str] = []
    for path in sorted(TEST_DIR.glob("amostra_*")):
        m = TEST_NAME_RE.match(path.name)
        if not m:
            unmatched.append(path.name)
            continue
        label = m.group(2).upper()
        if label not in CLASS_ORDER:
            unmatched.append(path.name)
            continue
        items.append(Item(path=path, label=label))
    if unmatched:
        print(f"[AVISO] arquivos de teste sem sufixo de classe reconhecido: {unmatched}", flush=True)
    return items


def extract_matrix(items: list[Item], variant: str) -> tuple[np.ndarray, np.ndarray]:
    X = [estudo.feature(item.path, variant) for item in items]
    y = [item.label for item in items]
    return np.stack(X).astype(np.float32), np.asarray(y, dtype="<U2")


def confusion_labeled(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> np.ndarray:
    idx = {label: i for i, label in enumerate(labels)}
    mat = np.zeros((len(labels), len(labels)), dtype=np.int32)
    for gt, pred in zip(y_true.tolist(), y_pred.tolist()):
        mat[idx[gt], idx[pred]] += 1
    return mat


def load_runtime_model() -> dict:
    data = np.load(RUNTIME_MODEL_PATH, allow_pickle=False)
    return {
        "classes": data["classes"].astype(str),
        "mean": data["mean"].astype(np.float32),
        "scale": np.where(data["scale"].astype(np.float32) == 0.0, 1.0, data["scale"].astype(np.float32)),
        "coef": data["coef"].astype(np.float32),
        "intercept": data["intercept"].astype(np.float32),
    }


def predict_runtime_model(bundle: dict, X_baseline_raw: np.ndarray) -> np.ndarray:
    x_norm = (X_baseline_raw - bundle["mean"]) / bundle["scale"]
    scores = (x_norm @ bundle["coef"].T) + bundle["intercept"]
    classes = bundle["classes"]
    pred_idx = np.argmax(scores, axis=1)
    return classes[pred_idx].astype("<U2")


def estimar_area_visual(rgb_uint8: np.ndarray) -> float:
    gray = Image.fromarray(rgb_uint8.astype(np.uint8), mode="RGB").convert("L").resize((80, 160))
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    threshold = max(0.18, float(np.percentile(arr, 20) + 0.08))
    return float((arr > threshold).mean())


def aplicar_guardas(sigla: str, scores_por_classe: dict[str, float], area: float) -> str:
    final = sigla
    if final == "SC" and area > 0.32:
        candidatas = [s for s in ("CE", "CD", "CV") if s in scores_por_classe]
        if candidatas:
            final = max(candidatas, key=lambda s: scores_por_classe.get(s, -np.inf))
    if final == "CV" and area > 0.40:
        margem_cv_cd = scores_por_classe.get("CV", -np.inf) - scores_por_classe.get("CD", -np.inf)
        margem_ce_cd = scores_por_classe.get("CE", -np.inf) - scores_por_classe.get("CD", -np.inf)
        if margem_cv_cd < 120.0 and margem_ce_cd < 35.0:
            final = "CD"
    return final


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_items = load_train_items()
    test_items = load_test_items()
    test_labels_present = sorted({it.label for it in test_items})
    print(f"Treino: {len(train_items)} imagens ({ {l: sum(1 for i in train_items if i.label == l) for l in CLASS_ORDER} })")
    print(f"Teste manual: {len(test_items)} imagens ({ {l: sum(1 for i in test_items if i.label == l) for l in CLASS_ORDER} })")
    print(f"Classes presentes no teste manual: {test_labels_present}")

    # ---------- baseline atual da runtime (modelo ja treinado, sem retreinar) ----------
    print("\n=== Avaliando modelo atual da runtime (SGD ja treinado) no teste manual ===")
    runtime_bundle = load_runtime_model()
    X_test_baseline_raw = np.stack([estudo.base_feature_from_rgb(estudo.resize_rgb(it.path, (28, 64))) for it in test_items]).astype(np.float32)
    y_test = np.asarray([it.label for it in test_items], dtype="<U2")
    pred_runtime_raw = predict_runtime_model(runtime_bundle, X_test_baseline_raw)

    x_norm_all = (X_test_baseline_raw - runtime_bundle["mean"]) / runtime_bundle["scale"]
    scores_all = (x_norm_all @ runtime_bundle["coef"].T) + runtime_bundle["intercept"]
    pred_runtime_guarded = []
    for i, it in enumerate(test_items):
        scores_dict = {cls: float(scores_all[i, j]) for j, cls in enumerate(runtime_bundle["classes"])}
        rgb_small = estudo.resize_rgb(it.path, (28, 64))
        area = estimar_area_visual(rgb_small)
        sigla_raw = str(pred_runtime_raw[i])
        pred_runtime_guarded.append(aplicar_guardas(sigla_raw, scores_dict, area))
    pred_runtime_guarded = np.asarray(pred_runtime_guarded, dtype="<U2")

    runtime_rows = [
        {"modo": "raw", "acc": float(np.mean(y_test == pred_runtime_raw)), **estudo.critical_counts(y_test, pred_runtime_raw)},
        {"modo": "com_guardas", "acc": float(np.mean(y_test == pred_runtime_guarded)), **estudo.critical_counts(y_test, pred_runtime_guarded)},
    ]
    write_csv(args.output_dir / "runtime_atual_no_teste_manual.csv", runtime_rows, ["modo", "acc", "cecd_para_cv", "cecd_para_sc", "cv_para_cecd", "sc_para_carcaca"])
    print("runtime raw acc:", runtime_rows[0]["acc"])
    print("runtime com guardas acc:", runtime_rows[1]["acc"])

    labels_confusion = [l for l in CLASS_ORDER if l in test_labels_present or l in {"CE", "CD", "CV", "SC"}]
    conf_runtime = confusion_labeled(y_test, pred_runtime_guarded, CLASS_ORDER)
    print("Confusao runtime (com guardas), linhas=verdade, colunas=predito, ordem", CLASS_ORDER)
    print(conf_runtime)

    # ---------- candidatos: variante de feature x treinador x seed, treinado no dataset _2 inteiro ----------
    print("\n=== Avaliando candidatos (treino completo em CE_CD_CV_SC_2) ===")
    eval_rows: list[dict[str, object]] = []
    best = None
    all_confusions: dict[str, np.ndarray] = {}
    for variant in VARIANTS:
        X_train, y_train = extract_matrix(train_items, variant)
        X_test, _ = extract_matrix(test_items, variant)
        X_train_n, mean, scale = estudo.normalize_fit(X_train)
        X_test_n = estudo.normalize_apply(X_test, mean, scale)
        for trainer in TRAINERS:
            for seed in SEEDS:
                bundle = trein.fit_bundle(X_train_n, y_train, trainer, seed)
                pred, scores = trein.predict_scores(bundle, X_test_n)
                acc = float(np.mean(y_test == pred))
                crit = estudo.critical_counts(y_test, pred)
                row = {
                    "variant": variant,
                    "trainer": trainer,
                    "seed": seed,
                    "acc": acc,
                    "macro_f1": estudo.macro_f1(y_test, pred),
                    **crit,
                }
                eval_rows.append(row)
                key = f"{variant}|{trainer}|{seed}"
                all_confusions[key] = confusion_labeled(y_test, pred, CLASS_ORDER)
                if best is None or acc > best[0]:
                    best = (acc, variant, trainer, seed, pred)
        print(f"[OK] variante {variant} avaliada", flush=True)

    eval_fields = ["variant", "trainer", "seed", "acc", "macro_f1", "cecd_para_cv", "cecd_para_sc", "cv_para_cecd", "sc_para_carcaca"]
    write_csv(args.output_dir / "avaliacao_candidatos_no_teste_manual.csv", eval_rows, eval_fields)

    # resumo por variant+trainer (media/min/max entre seeds, pra medir estabilidade)
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in eval_rows:
        grouped[(str(row["variant"]), str(row["trainer"]))].append(row)
    summary_rows = []
    for (variant, trainer), group in sorted(grouped.items()):
        accs = np.asarray([float(g["acc"]) for g in group], dtype=np.float32)
        cecd_cv = np.asarray([int(g["cecd_para_cv"]) for g in group], dtype=np.int32)
        summary_rows.append({
            "variant": variant,
            "trainer": trainer,
            "acc_mean": float(accs.mean()),
            "acc_min": float(accs.min()),
            "acc_max": float(accs.max()),
            "cecd_para_cv_mean": float(cecd_cv.mean()),
            "cecd_para_cv_max": int(cecd_cv.max()),
        })
    write_csv(args.output_dir / "resumo_candidatos.csv", summary_rows, ["variant", "trainer", "acc_mean", "acc_min", "acc_max", "cecd_para_cv_mean", "cecd_para_cv_max"])
    summary_rows.sort(key=lambda r: r["acc_mean"], reverse=True)

    print("\n=== Top 10 candidatos por acuracia media (entre seeds) no teste manual ===")
    for row in summary_rows[:10]:
        print(row)

    if best is not None:
        acc, variant, trainer, seed, pred = best
        print(f"\nMelhor unico: variant={variant} trainer={trainer} seed={seed} acc={acc:.4f}")
        conf_best = confusion_labeled(y_test, pred, CLASS_ORDER)
        print("Confusao (linhas=verdade, colunas=predito), ordem", CLASS_ORDER)
        print(conf_best)

    print("\nSaida:", args.output_dir)


if __name__ == "__main__":
    main()
