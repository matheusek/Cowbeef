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


FEATURE_NAMES = [
    "gordura_total_int",
    "gordura_esquerda_int",
    "gordura_direita_int",
    "roi_1_int",
    "roi_2_int",
    "roi_3_int",
    "roi_4_int",
    "roi_1_esquerda_int",
    "roi_2_esquerda_int",
    "roi_3_esquerda_int",
    "roi_4_esquerda_int",
    "roi_1_direita_int",
    "roi_2_direita_int",
    "roi_3_direita_int",
    "roi_4_direita_int",
    "roi_1_norm",
    "roi_2_norm",
    "roi_3_norm",
    "roi_4_norm",
    "score_gordura",
    "desvio_roi",
    "assimetria_lateral",
    "score_final",
    "gordura_pct",
    "carcaca_px_k",
]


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
    module_name = "prima_runtime_train_manual"
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lote-dir",
        default="resultados/runtime_base_manual_02_04_lote_100max",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/classificador_manual_02_04_100max",
    )
    return parser.parse_args()


def load_mask(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    return arr >= 128


def main() -> None:
    args = parse_args()
    runtime = load_runtime_module()
    lote_dir = Path(args.lote_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = lote_dir / "resultado_lote.csv"
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))

    feat_rows = []
    X = []
    y = []

    for row in rows:
        classe_manual_num = int(row["classe_manual_num"])
        triagem_sigla = row["triagem_sigla"]
        if triagem_sigla not in {"CE", "CD"}:
            continue
        if classe_manual_num not in {1, 2, 3, 4, 5}:
            continue

        classe_slug = (
            row["classe_manual_pasta"].replace(" ", "_")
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
        )
        carcaca = load_mask(lote_dir / "mascaras_carcaca" / classe_slug / row["arquivo_mascara_carcaca"])
        gordura = load_mask(lote_dir / "mascaras_gordura" / classe_slug / row["arquivo_mascara_gordura"])

        center_x, _ = runtime.calcular_linha_central(carcaca)
        carcaca_esq, carcaca_dir = runtime.dividir_lados(carcaca, center_x)
        gordura_esq = gordura & carcaca_esq
        gordura_dir = gordura & carcaca_dir
        _, _, _, esquerda_int = runtime.calcular_percentual_regiao(carcaca_esq, gordura_esq)
        _, _, _, direita_int = runtime.calcular_percentual_regiao(carcaca_dir, gordura_dir)
        roi_resultados = runtime.calcular_resultados_rois(carcaca, gordura, carcaca_esq, carcaca_dir, gordura_esq, gordura_dir)
        gordura_total_int = runtime.clamp_modbus_int((float(gordura.sum()) / float(max(int(carcaca.sum()), 1))) * 100.0)
        orientacao_int = 1 if triagem_sigla == "CE" else 2
        classificacao = runtime.classificar_carcaca_por_percentuais(
            orientacao_int=orientacao_int,
            gordura_total_int=gordura_total_int,
            gordura_esquerda_int=esquerda_int,
            gordura_direita_int=direita_int,
            roi_1_int=roi_resultados[0].gordura_int,
            roi_2_int=roi_resultados[1].gordura_int,
            roi_3_int=roi_resultados[2].gordura_int,
            roi_4_int=roi_resultados[3].gordura_int,
            roi_1_esquerda_int=roi_resultados[0].gordura_esquerda_int,
            roi_2_esquerda_int=roi_resultados[1].gordura_esquerda_int,
            roi_3_esquerda_int=roi_resultados[2].gordura_esquerda_int,
            roi_4_esquerda_int=roi_resultados[3].gordura_esquerda_int,
            roi_1_direita_int=roi_resultados[0].gordura_direita_int,
            roi_2_direita_int=roi_resultados[1].gordura_direita_int,
            roi_3_direita_int=roi_resultados[2].gordura_direita_int,
            roi_4_direita_int=roi_resultados[3].gordura_direita_int,
        )

        feat = {
            "arquivo": row["arquivo"],
            "classe_manual_num": classe_manual_num,
            "classe_pred_regra_num": int(row["classe_pred_num"]),
            "triagem_sigla": triagem_sigla,
            "gordura_total_int": gordura_total_int,
            "gordura_esquerda_int": esquerda_int,
            "gordura_direita_int": direita_int,
            "roi_1_int": roi_resultados[0].gordura_int,
            "roi_2_int": roi_resultados[1].gordura_int,
            "roi_3_int": roi_resultados[2].gordura_int,
            "roi_4_int": roi_resultados[3].gordura_int,
            "roi_1_esquerda_int": roi_resultados[0].gordura_esquerda_int,
            "roi_2_esquerda_int": roi_resultados[1].gordura_esquerda_int,
            "roi_3_esquerda_int": roi_resultados[2].gordura_esquerda_int,
            "roi_4_esquerda_int": roi_resultados[3].gordura_esquerda_int,
            "roi_1_direita_int": roi_resultados[0].gordura_direita_int,
            "roi_2_direita_int": roi_resultados[1].gordura_direita_int,
            "roi_3_direita_int": roi_resultados[2].gordura_direita_int,
            "roi_4_direita_int": roi_resultados[3].gordura_direita_int,
            "roi_1_norm": classificacao.roi_1_norm,
            "roi_2_norm": classificacao.roi_2_norm,
            "roi_3_norm": classificacao.roi_3_norm,
            "roi_4_norm": classificacao.roi_4_norm,
            "score_gordura": classificacao.score_gordura,
            "desvio_roi": classificacao.desvio_roi,
            "assimetria_lateral": classificacao.assimetria_lateral,
            "score_final": classificacao.score_final,
            "gordura_pct": float(row["gordura_pct"]),
            "carcaca_px_k": int(row["carcaca_px"]) / 1000.0,
        }
        feat_rows.append(feat)
        X.append([feat[name] for name in FEATURE_NAMES])
        y.append(classe_manual_num)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32)

    # Rule baseline
    regra_acc = accuracy_score(y, np.asarray([r["classe_pred_regra_num"] for r in feat_rows]))

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    multi_class="multinomial",
                    solver="lbfgs",
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=42,
                ),
            ),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pred = cross_val_predict(pipe, X, y, cv=cv, method="predict")
    proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")

    model_acc = accuracy_score(y, pred)
    model_f1 = f1_score(y, pred, average="macro")
    cm = confusion_matrix(y, pred, labels=[1, 2, 3, 4, 5])

    pipe.fit(X, y)
    scaler = pipe.named_steps["scaler"]
    clf = pipe.named_steps["clf"]
    np.savez(
        output_dir / "classificador_manual_02_04_logreg.npz",
        feature_names=np.asarray(FEATURE_NAMES),
        classes=clf.classes_.astype(np.int32),
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
        coef=clf.coef_.astype(np.float32),
        intercept=clf.intercept_.astype(np.float32),
    )

    # Save feature CSV
    feat_headers = ["arquivo", "classe_manual_num", "classe_pred_regra_num", "triagem_sigla", *FEATURE_NAMES]
    with (output_dir / "features_ce_cd.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=feat_headers)
        writer.writeheader()
        writer.writerows(feat_rows)

    # Save predictions
    pred_rows = []
    for row, p, pb in zip(feat_rows, pred, proba):
        out = {
            "arquivo": row["arquivo"],
            "classe_manual_num": row["classe_manual_num"],
            "classe_pred_regra_num": row["classe_pred_regra_num"],
            "classe_pred_logreg_num": int(p),
        }
        for cls, prob in zip(pipe.named_steps["clf"].classes_, pb):
            out[f"proba_{int(cls)}"] = round(float(prob), 6)
        pred_rows.append(out)
    pred_headers = ["arquivo", "classe_manual_num", "classe_pred_regra_num", "classe_pred_logreg_num", "proba_1", "proba_2", "proba_3", "proba_4", "proba_5"]
    with (output_dir / "predicoes_cv5.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=pred_headers)
        writer.writeheader()
        writer.writerows(pred_rows)

    # Save confusion matrix
    with (output_dir / "matriz_confusao_logreg.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["classe_manual_num", "pred_1", "pred_2", "pred_3", "pred_4", "pred_5"])
        for idx, cls in enumerate([1, 2, 3, 4, 5]):
            writer.writerow([cls, *cm[idx].tolist()])

    # Feature importance proxy
    coef_abs = np.mean(np.abs(clf.coef_), axis=0)
    imp = sorted(zip(FEATURE_NAMES, coef_abs), key=lambda x: x[1], reverse=True)
    with (output_dir / "importancia_features.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["feature", "mean_abs_coef"])
        for name, val in imp:
            writer.writerow([name, round(float(val), 6)])

    with (output_dir / "README.md").open("w", encoding="utf-8") as fp:
        fp.write("# Classificador Manual 02-04\n\n")
        fp.write(f"- Amostras CE/CD usadas: `{len(y)}`\n")
        fp.write(f"- Baseline regra atual: `{regra_acc*100:.2f}%`\n")
        fp.write(f"- LogReg CV5 acc: `{model_acc*100:.2f}%`\n")
        fp.write(f"- LogReg CV5 macro_f1: `{model_f1*100:.2f}%`\n")
        fp.write(f"- Modelo exportado: `classificador_manual_02_04_logreg.npz`\n")


if __name__ == "__main__":
    main()
