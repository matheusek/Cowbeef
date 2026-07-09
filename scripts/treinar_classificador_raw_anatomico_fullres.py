from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import types

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def ensure_runtime_stubs() -> None:
    if "edge" not in sys.modules:
        edge = types.ModuleType("edge")

        class _Dummy:
            def __init__(self, *args, **kwargs):
                pass

            @staticmethod
            def get(*args, **kwargs):
                return None

            @staticmethod
            def set(*args, **kwargs):
                return None

            def __call__(self, *args, **kwargs):
                return None

        edge.ImageInputStream = _Dummy
        edge.ImageOutputStream = _Dummy
        edge.VarHandler = _Dummy
        sys.modules["edge"] = edge

    if "edge.utils" not in sys.modules:
        edge_utils = types.ModuleType("edge.utils")

        def get_path(*parts):
            return str(Path(*parts))

        edge_utils.get_path = get_path
        sys.modules["edge.utils"] = edge_utils

    if "system" not in sys.modules:
        sys.modules["system"] = types.ModuleType("system")

    if "system.system_vars" not in sys.modules:
        system_vars = types.ModuleType("system.system_vars")

        class SysHandler:
            @staticmethod
            def get(*args, **kwargs):
                return None

            @staticmethod
            def set(*args, **kwargs):
                return None

        system_vars.SysHandler = SysHandler
        sys.modules["system.system_vars"] = system_vars


def load_runtime_module():
    ensure_runtime_stubs()
    path = Path("scripts/runtime_cvu300/script_prima_foods_7C5JT5S5.py").resolve()
    source = path.read_text(encoding="utf-8")
    if "from __future__ import annotations" not in source.splitlines()[:5]:
        source = "from __future__ import annotations\n" + source
    marker = "\ngarantir_variaveis_base()\n"
    if marker in source:
        source = source.split(marker, 1)[0]
    module_name = "prima_runtime_raw_anatomico"
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def slugify_classe_pasta(text: str) -> str:
    return (
        text.replace(" ", "_")
        .replace("-", "")
        .replace("ã", "a")
        .replace("Ã", "A")
        .replace("ç", "c")
        .replace("Ç", "C")
        .replace("é", "e")
        .replace("É", "E")
        .replace("í", "i")
        .replace("Í", "I")
        .replace("ó", "o")
        .replace("Ó", "O")
        .replace("ú", "u")
        .replace("Ú", "U")
        .replace("â", "a")
        .replace("Â", "A")
        .replace("ê", "e")
        .replace("Ê", "E")
        .replace("ô", "o")
        .replace("Ô", "O")
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lote-dir",
        default="resultados/runtime_manual_02_04_alt_carcaca_fullres_100max",
    )
    parser.add_argument(
        "--base-features-csv",
        default="resultados/classificador_hierarquico_anatomico_fullres_2026-04-15/features_hierarquico.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/classificador_raw_anatomico_fullres_2026-04-15",
    )
    return parser.parse_args()


def load_mask(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    return arr >= 128


def safe_stats(arr: np.ndarray, mask: np.ndarray, prefix: str) -> dict[str, float]:
    values = arr[mask]
    if values.size == 0:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_q25": 0.0,
            f"{prefix}_q50": 0.0,
            f"{prefix}_q75": 0.0,
        }
    return {
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_std": float(values.std()),
        f"{prefix}_q25": float(np.quantile(values, 0.25)),
        f"{prefix}_q50": float(np.quantile(values, 0.50)),
        f"{prefix}_q75": float(np.quantile(values, 0.75)),
    }


def build_raw_features(runtime, rgb: np.ndarray, carcaca: np.ndarray, gordura: np.ndarray) -> dict[str, float]:
    ycbcr = np.asarray(Image.fromarray(rgb, mode="RGB").convert("YCbCr"), dtype=np.float32)
    y = ycbcr[..., 0]
    cb = ycbcr[..., 1]
    cr = ycbcr[..., 2]
    lab_l, lab_b = runtime.rgb_to_lab_l_b(rgb)
    rgb_f = rgb.astype(np.float32)
    red_ratio = rgb_f[..., 0] / np.maximum(rgb_f.sum(axis=2), 1.0)
    lean = carcaca & (~gordura)

    feat: dict[str, float] = {}
    for name, arr in [
        ("carc_y", y),
        ("carc_cb", cb),
        ("carc_cr", cr),
        ("carc_lab_l", lab_l),
        ("carc_lab_b", lab_b),
        ("carc_red_ratio", red_ratio),
    ]:
        base_name = name.split("_", 1)[1]
        feat.update(safe_stats(arr, carcaca, f"carc_{base_name}"))

    for name, arr in [
        ("fat_y", y),
        ("fat_cb", cb),
        ("fat_cr", cr),
        ("fat_lab_l", lab_l),
        ("fat_lab_b", lab_b),
        ("fat_red_ratio", red_ratio),
    ]:
        base_name = name.split("_", 1)[1]
        feat.update(safe_stats(arr, gordura, f"fat_{base_name}"))

    for name, arr in [
        ("lean_y", y),
        ("lean_cb", cb),
        ("lean_cr", cr),
        ("lean_lab_l", lab_l),
        ("lean_lab_b", lab_b),
        ("lean_red_ratio", red_ratio),
    ]:
        base_name = name.split("_", 1)[1]
        feat.update(safe_stats(arr, lean, f"lean_{base_name}"))

    for base_name in ["y", "cb", "cr", "lab_l", "lab_b", "red_ratio"]:
        feat[f"delta_fat_lean_{base_name}_mean"] = feat[f"fat_{base_name}_mean"] - feat[f"lean_{base_name}_mean"]
        feat[f"delta_fat_lean_{base_name}_q50"] = feat[f"fat_{base_name}_q50"] - feat[f"lean_{base_name}_q50"]

    h, _ = carcaca.shape
    for idx, roi in enumerate(runtime.ROI_BANDS, start=1):
        top = int(round(h * roi["top_frac"]))
        bottom = int(round(h * roi["bottom_frac"]))
        carc_roi = carcaca[top:bottom, :]
        fat_roi = gordura[top:bottom, :]
        lean_roi = carc_roi & (~fat_roi)
        for base_name, arr in [
            ("y", y[top:bottom, :]),
            ("cb", cb[top:bottom, :]),
            ("cr", cr[top:bottom, :]),
            ("lab_l", lab_l[top:bottom, :]),
            ("lab_b", lab_b[top:bottom, :]),
        ]:
            fat_stats = safe_stats(arr, fat_roi, f"roi_{idx}_fat_{base_name}")
            lean_stats = safe_stats(arr, lean_roi, f"roi_{idx}_lean_{base_name}")
            feat.update(fat_stats)
            feat.update(lean_stats)
            feat[f"roi_{idx}_delta_{base_name}_mean"] = (
                fat_stats[f"roi_{idx}_fat_{base_name}_mean"] - lean_stats[f"roi_{idx}_lean_{base_name}_mean"]
            )
            feat[f"roi_{idx}_delta_{base_name}_q50"] = (
                fat_stats[f"roi_{idx}_fat_{base_name}_q50"] - lean_stats[f"roi_{idx}_lean_{base_name}_q50"]
            )
    return feat


def build_eval_result(name: str, y: np.ndarray, pred: np.ndarray) -> dict[str, object]:
    conf = confusion_matrix(y, pred, labels=[1, 2, 3, 4, 5])
    per_class_acc = {}
    for class_value in [1, 2, 3, 4, 5]:
        mask = y == class_value
        per_class_acc[class_value] = float(np.mean(pred[mask] == y[mask])) if np.any(mask) else 0.0
    return {
        "name": name,
        "pred": pred,
        "acc": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "conf": conf,
        "per_class_acc": per_class_acc,
    }


def save_confusion(path: Path, conf: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["classe_real", "pred_1", "pred_2", "pred_3", "pred_4", "pred_5"])
        for idx, class_value in enumerate([1, 2, 3, 4, 5]):
            writer.writerow([class_value, *conf[idx].tolist()])


def main() -> None:
    args = parse_args()
    runtime = load_runtime_module()
    lote_dir = Path(args.lote_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_rows = list(csv.DictReader(Path(args.base_features_csv).open(newline="", encoding="utf-8")))
    result_rows = list(csv.DictReader((lote_dir / "resultado_lote.csv").open(encoding="utf-8")))
    result_by_file = {row["arquivo"]: row for row in result_rows}

    feature_rows = []
    y_list = []
    for row in base_rows:
        file_name = row["arquivo"]
        lote_row = result_by_file[file_name]
        classe_slug = slugify_classe_pasta(lote_row["classe_manual_pasta"])
        carcaca = load_mask(lote_dir / "mascaras_carcaca" / classe_slug / lote_row["arquivo_mascara_carcaca"])
        gordura = load_mask(lote_dir / "mascaras_gordura" / classe_slug / lote_row["arquivo_mascara_gordura"])
        rgb = np.asarray(Image.open(lote_row["caminho"]).convert("RGB"), dtype=np.uint8)

        feat = {k: row[k] for k in row.keys()}
        feat.update(build_raw_features(runtime, rgb, carcaca, gordura))
        feature_rows.append(feat)
        y_list.append(int(row["classe_manual_num"]))

    raw_feature_names = [
        key
        for key in feature_rows[0].keys()
        if key not in {"arquivo", "classe_manual_num", "triagem_sigla", "classe_pred_regra_num"}
    ]
    X = np.asarray([[float(row[k]) for k in raw_feature_names] for row in feature_rows], dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int32)

    with (output_dir / "features_raw_anatomico.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["arquivo", "classe_manual_num", "triagem_sigla", "classe_pred_regra_num", *raw_feature_names])
        writer.writeheader()
        for row in feature_rows:
            writer.writerow({k: row[k] for k in writer.fieldnames})

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    logreg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(solver="lbfgs", class_weight="balanced", max_iter=4000, random_state=42)),
        ]
    )
    svc = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svc", SVC(C=2.0, gamma="scale", kernel="rbf")),
        ]
    )
    pred_logreg = cross_val_predict(logreg, X, y, cv=cv, method="predict")
    pred_svc = cross_val_predict(svc, X, y, cv=cv, method="predict")

    results = [
        build_eval_result("direct_logreg_raw_anatomico", y, pred_logreg),
        build_eval_result("direct_svc_raw_anatomico", y, pred_svc),
    ]

    with (output_dir / "resumo_modelos.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["modelo", "acc", "macro_f1", "acc_c1", "acc_c2", "acc_c3", "acc_c4", "acc_c5"])
        for result in results:
            writer.writerow(
                [
                    result["name"],
                    f"{result['acc']:.4f}",
                    f"{result['macro_f1']:.4f}",
                    f"{result['per_class_acc'][1]:.4f}",
                    f"{result['per_class_acc'][2]:.4f}",
                    f"{result['per_class_acc'][3]:.4f}",
                    f"{result['per_class_acc'][4]:.4f}",
                    f"{result['per_class_acc'][5]:.4f}",
                ]
            )
            save_confusion(output_dir / f"matriz_{result['name']}.csv", result["conf"])

    readme = (
        "Teste com features adicionais da imagem crua, mantendo máscaras e ROIs atuais.\n\n"
        "Features novas:\n"
        "- estatísticas de Y/Cb/Cr/Lab dentro da carcaça\n"
        "- estatísticas dentro da gordura e dentro da parte magra\n"
        "- deltas gordura vs magro\n"
        "- estatísticas por ROI na gordura e no magro\n\n"
        "Arquivos principais:\n"
        "- `resumo_modelos.csv`\n"
        "- `matriz_direct_logreg_raw_anatomico.csv`\n"
        "- `matriz_direct_svc_raw_anatomico.csv`\n"
        "- `features_raw_anatomico.csv`\n"
    )
    (output_dir / "README.md").write_text(readme, encoding="utf-8")


if __name__ == "__main__":
    main()
