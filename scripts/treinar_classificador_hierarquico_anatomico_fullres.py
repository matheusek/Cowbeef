from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys
import types

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_FEATURE_NAMES = [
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

EXTRA_FEATURE_NAMES = [
    "roi_1_share",
    "roi_2_share",
    "roi_3_share",
    "roi_4_share",
    "roi_12_share",
    "roi_34_share",
    "roi_34_minus_12",
    "roi_3_minus_1",
    "roi_4_minus_2",
    "fat_component_count",
    "fat_largest_component_share",
    "fat_occupied_rows_share",
    "fat_longest_run_rows_share",
    "fat_mean_width_share",
    "fat_max_width_share",
    "fat_mean_fill_share",
    "fat_edge_touch_rows_share",
    "fat_left_touch_rows_share",
    "fat_right_touch_rows_share",
    "fat_centroid_y_norm",
    "fat_centroid_x_norm",
    "fat_y_q25_norm",
    "fat_y_q50_norm",
    "fat_y_q75_norm",
    "fat_top_half_share",
    "fat_bottom_half_share",
    "fat_left_share_total",
    "fat_right_share_total",
    "side_balance_share",
    "roi_1_component_count",
    "roi_1_largest_component_share",
    "roi_1_occupied_rows_share",
    "roi_1_longest_run_rows_share",
    "roi_1_mean_width_share",
    "roi_1_mean_fill_share",
    "roi_2_component_count",
    "roi_2_largest_component_share",
    "roi_2_occupied_rows_share",
    "roi_2_longest_run_rows_share",
    "roi_2_mean_width_share",
    "roi_2_mean_fill_share",
    "roi_3_component_count",
    "roi_3_largest_component_share",
    "roi_3_occupied_rows_share",
    "roi_3_longest_run_rows_share",
    "roi_3_mean_width_share",
    "roi_3_mean_fill_share",
    "roi_4_component_count",
    "roi_4_largest_component_share",
    "roi_4_occupied_rows_share",
    "roi_4_longest_run_rows_share",
    "roi_4_mean_width_share",
    "roi_4_mean_fill_share",
]

FEATURE_NAMES = BASE_FEATURE_NAMES + EXTRA_FEATURE_NAMES

CLASS_TEXT = {
    1: "01-Ausente",
    2: "02-Escassa",
    3: "03-Escassa Mais",
    4: "04-Mediana",
    5: "05-Uniforme",
}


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
    module_name = "prima_runtime_hierarquico_fullres"
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lote-dir",
        default="resultados/runtime_manual_02_04_alt_carcaca_fullres_100max",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/classificador_hierarquico_anatomico_fullres_2026-04-15",
    )
    return parser.parse_args()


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


def load_mask(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    return arr >= 128


def longest_true_run(mask_1d: np.ndarray) -> int:
    best = 0
    cur = 0
    for value in mask_1d.astype(bool):
        if value:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def component_stats(mask: np.ndarray) -> tuple[int, float]:
    count = int(mask.sum())
    if count == 0:
        return 0, 0.0
    labels, n_labels = ndi.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    sizes = np.bincount(labels.ravel())[1:]
    largest = int(sizes.max()) if sizes.size else 0
    return int(n_labels), float(largest / max(count, 1))


def row_profile_stats(carcaca: np.ndarray, gordura: np.ndarray) -> dict[str, float]:
    carc_rows = carcaca.any(axis=1)
    valid_rows = np.where(carc_rows)[0]
    if valid_rows.size == 0:
        return {
            "occupied_rows_share": 0.0,
            "longest_run_rows_share": 0.0,
            "mean_width_share": 0.0,
            "max_width_share": 0.0,
            "mean_fill_share": 0.0,
            "edge_touch_rows_share": 0.0,
            "left_touch_rows_share": 0.0,
            "right_touch_rows_share": 0.0,
        }

    occupied_rows = []
    width_shares = []
    fill_shares = []
    edge_touch = []
    left_touch = []
    right_touch = []
    fat_rows_binary = []

    for y in valid_rows.tolist():
        carc_x = np.flatnonzero(carcaca[y])
        gordura_x = np.flatnonzero(gordura[y])
        has_fat = gordura_x.size > 0
        fat_rows_binary.append(has_fat)
        occupied_rows.append(1.0 if has_fat else 0.0)
        carc_count = float(carc_x.size)
        fat_count = float(gordura_x.size)
        fill_shares.append(fat_count / carc_count if carc_count else 0.0)
        if has_fat:
            carc_left = int(carc_x[0])
            carc_right = int(carc_x[-1])
            fat_left = int(gordura_x[0])
            fat_right = int(gordura_x[-1])
            carc_width = max(1, carc_right - carc_left + 1)
            fat_width = fat_right - fat_left + 1
            width_shares.append(float(fat_width / carc_width))
            hit_left = fat_left <= carc_left + 2
            hit_right = fat_right >= carc_right - 2
            left_touch.append(1.0 if hit_left else 0.0)
            right_touch.append(1.0 if hit_right else 0.0)
            edge_touch.append(1.0 if (hit_left or hit_right) else 0.0)
        else:
            width_shares.append(0.0)
            left_touch.append(0.0)
            right_touch.append(0.0)
            edge_touch.append(0.0)

    fat_rows_binary = np.asarray(fat_rows_binary, dtype=bool)
    return {
        "occupied_rows_share": float(np.mean(occupied_rows)),
        "longest_run_rows_share": float(longest_true_run(fat_rows_binary) / max(len(valid_rows), 1)),
        "mean_width_share": float(np.mean(width_shares)),
        "max_width_share": float(np.max(width_shares) if width_shares else 0.0),
        "mean_fill_share": float(np.mean(fill_shares)),
        "edge_touch_rows_share": float(np.mean(edge_touch)),
        "left_touch_rows_share": float(np.mean(left_touch)),
        "right_touch_rows_share": float(np.mean(right_touch)),
    }


def global_fat_position_stats(carcaca: np.ndarray, gordura: np.ndarray) -> dict[str, float]:
    ys_c, xs_c = np.where(carcaca)
    ys_f, xs_f = np.where(gordura)
    if ys_c.size == 0:
        return {
            "fat_centroid_y_norm": 0.5,
            "fat_centroid_x_norm": 0.5,
            "fat_y_q25_norm": 0.5,
            "fat_y_q50_norm": 0.5,
            "fat_y_q75_norm": 0.5,
            "fat_top_half_share": 0.0,
            "fat_bottom_half_share": 0.0,
        }
    y0 = int(ys_c.min())
    y1 = int(ys_c.max())
    x0 = int(xs_c.min())
    x1 = int(xs_c.max())
    h = max(1, y1 - y0 + 1)
    w = max(1, x1 - x0 + 1)
    if ys_f.size == 0:
        return {
            "fat_centroid_y_norm": 0.5,
            "fat_centroid_x_norm": 0.5,
            "fat_y_q25_norm": 0.5,
            "fat_y_q50_norm": 0.5,
            "fat_y_q75_norm": 0.5,
            "fat_top_half_share": 0.0,
            "fat_bottom_half_share": 0.0,
        }
    ys_norm = (ys_f - y0) / h
    xs_norm = (xs_f - x0) / w
    return {
        "fat_centroid_y_norm": float(ys_norm.mean()),
        "fat_centroid_x_norm": float(xs_norm.mean()),
        "fat_y_q25_norm": float(np.quantile(ys_norm, 0.25)),
        "fat_y_q50_norm": float(np.quantile(ys_norm, 0.50)),
        "fat_y_q75_norm": float(np.quantile(ys_norm, 0.75)),
        "fat_top_half_share": float(np.mean(ys_norm < 0.5)),
        "fat_bottom_half_share": float(np.mean(ys_norm >= 0.5)),
    }


def build_extra_features(
    runtime,
    carcaca: np.ndarray,
    gordura: np.ndarray,
    carcaca_esq: np.ndarray,
    carcaca_dir: np.ndarray,
    gordura_esq: np.ndarray,
    gordura_dir: np.ndarray,
    classificacao,
) -> dict[str, float]:
    roi_sum = max(
        float(classificacao.roi_1_norm + classificacao.roi_2_norm + classificacao.roi_3_norm + classificacao.roi_4_norm),
        1e-6,
    )
    extra: dict[str, float] = {
        "roi_1_share": float(classificacao.roi_1_norm / roi_sum),
        "roi_2_share": float(classificacao.roi_2_norm / roi_sum),
        "roi_3_share": float(classificacao.roi_3_norm / roi_sum),
        "roi_4_share": float(classificacao.roi_4_norm / roi_sum),
        "roi_12_share": float((classificacao.roi_1_norm + classificacao.roi_2_norm) / roi_sum),
        "roi_34_share": float((classificacao.roi_3_norm + classificacao.roi_4_norm) / roi_sum),
        "roi_34_minus_12": float(
            ((classificacao.roi_3_norm + classificacao.roi_4_norm) - (classificacao.roi_1_norm + classificacao.roi_2_norm))
            / roi_sum
        ),
        "roi_3_minus_1": float((classificacao.roi_3_norm - classificacao.roi_1_norm) / roi_sum),
        "roi_4_minus_2": float((classificacao.roi_4_norm - classificacao.roi_2_norm) / roi_sum),
    }

    comp_count, largest_share = component_stats(gordura)
    extra["fat_component_count"] = float(comp_count)
    extra["fat_largest_component_share"] = largest_share
    extra.update(global_fat_position_stats(carcaca, gordura))

    total_profile = row_profile_stats(carcaca, gordura)
    extra["fat_occupied_rows_share"] = total_profile["occupied_rows_share"]
    extra["fat_longest_run_rows_share"] = total_profile["longest_run_rows_share"]
    extra["fat_mean_width_share"] = total_profile["mean_width_share"]
    extra["fat_max_width_share"] = total_profile["max_width_share"]
    extra["fat_mean_fill_share"] = total_profile["mean_fill_share"]
    extra["fat_edge_touch_rows_share"] = total_profile["edge_touch_rows_share"]
    extra["fat_left_touch_rows_share"] = total_profile["left_touch_rows_share"]
    extra["fat_right_touch_rows_share"] = total_profile["right_touch_rows_share"]

    gordura_total = max(int(gordura.sum()), 1)
    extra["fat_left_share_total"] = float(gordura_esq.sum() / gordura_total)
    extra["fat_right_share_total"] = float(gordura_dir.sum() / gordura_total)
    extra["side_balance_share"] = float(abs(extra["fat_left_share_total"] - extra["fat_right_share_total"]))

    h, _ = carcaca.shape
    for idx, roi in enumerate(runtime.ROI_BANDS, start=1):
        top = int(round(h * roi["top_frac"]))
        bottom = int(round(h * roi["bottom_frac"]))
        carcaca_roi = carcaca[top:bottom, :]
        gordura_roi = gordura[top:bottom, :]
        roi_comp_count, roi_largest_share = component_stats(gordura_roi)
        roi_profile = row_profile_stats(carcaca_roi, gordura_roi)
        extra[f"roi_{idx}_component_count"] = float(roi_comp_count)
        extra[f"roi_{idx}_largest_component_share"] = roi_largest_share
        extra[f"roi_{idx}_occupied_rows_share"] = roi_profile["occupied_rows_share"]
        extra[f"roi_{idx}_longest_run_rows_share"] = roi_profile["longest_run_rows_share"]
        extra[f"roi_{idx}_mean_width_share"] = roi_profile["mean_width_share"]
        extra[f"roi_{idx}_mean_fill_share"] = roi_profile["mean_fill_share"]
    return extra


@dataclass
class EvaluationResult:
    name: str
    pred: np.ndarray
    proba: np.ndarray | None
    acc: float
    macro_f1: float
    conf: np.ndarray
    per_class_acc: dict[int, float]


def fit_direct_logreg_cv(X: np.ndarray, y: np.ndarray) -> EvaluationResult:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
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
    pred = cross_val_predict(pipe, X, y, cv=cv, method="predict")
    proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")
    return build_eval_result("direct_logreg_anatomico", y, pred, proba)


def fit_direct_rf_cv(X: np.ndarray, y: np.ndarray) -> EvaluationResult:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf = RandomForestClassifier(
        n_estimators=600,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    pred = cross_val_predict(clf, X, y, cv=cv, method="predict")
    proba = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")
    return build_eval_result("direct_rf_anatomico", y, pred, proba)


def fit_hierarchical_rf_cv(X: np.ndarray, y: np.ndarray) -> EvaluationResult:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pred = np.zeros_like(y)
    proba = np.zeros((len(y), 5), dtype=np.float32)
    for train_idx, test_idx in cv.split(X, y):
        X_train = X[train_idx]
        y_train = y[train_idx]
        X_test = X[test_idx]

        stage_01 = RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )
        stage_05 = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=43,
            n_jobs=-1,
        )
        stage_mid = RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=44,
            n_jobs=-1,
        )

        y01 = (y_train == 1).astype(np.int32)
        stage_01.fit(X_train, y01)
        p01 = stage_01.predict_proba(X_test)[:, list(stage_01.classes_).index(1)]

        mask_not_01 = y_train != 1
        y05 = (y_train[mask_not_01] == 5).astype(np.int32)
        stage_05.fit(X_train[mask_not_01], y05)
        p05 = stage_05.predict_proba(X_test)[:, list(stage_05.classes_).index(1)]

        mask_mid = np.isin(y_train, [2, 3, 4])
        stage_mid.fit(X_train[mask_mid], y_train[mask_mid])
        pmid = stage_mid.predict_proba(X_test)

        fold_scores = np.zeros((len(test_idx), 5), dtype=np.float32)
        fold_scores[:, 0] = p01.astype(np.float32)
        rem_01 = np.clip(1.0 - p01, 0.0, 1.0)
        fold_scores[:, 4] = (rem_01 * p05).astype(np.float32)
        rem_015 = np.clip(rem_01 * (1.0 - p05), 0.0, 1.0)
        for class_value in [2, 3, 4]:
            class_pos = list(stage_mid.classes_).index(class_value)
            fold_scores[:, class_value - 1] = (rem_015 * pmid[:, class_pos]).astype(np.float32)

        pred[test_idx] = np.argmax(fold_scores, axis=1) + 1
        proba[test_idx] = fold_scores
    return build_eval_result("hierarchical_rf_anatomico", y, pred, proba)


def build_eval_result(name: str, y: np.ndarray, pred: np.ndarray, proba: np.ndarray | None) -> EvaluationResult:
    conf = confusion_matrix(y, pred, labels=[1, 2, 3, 4, 5])
    per_class_acc = {}
    for class_value in [1, 2, 3, 4, 5]:
        mask = y == class_value
        per_class_acc[class_value] = float(np.mean(pred[mask] == y[mask])) if np.any(mask) else 0.0
    return EvaluationResult(
        name=name,
        pred=pred,
        proba=proba,
        acc=float(accuracy_score(y, pred)),
        macro_f1=float(f1_score(y, pred, average="macro")),
        conf=conf,
        per_class_acc=per_class_acc,
    )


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

    rows = list(csv.DictReader((lote_dir / "resultado_lote.csv").open(encoding="utf-8")))
    feat_rows: list[dict[str, float | int | str]] = []
    X: list[list[float]] = []
    y: list[int] = []

    for row in rows:
        classe_manual_num = int(row["classe_manual_num"])
        triagem_sigla = row["triagem_sigla"]
        if triagem_sigla not in {"CE", "CD"}:
            continue
        if classe_manual_num not in {1, 2, 3, 4, 5}:
            continue

        classe_slug = slugify_classe_pasta(row["classe_manual_pasta"])
        carcaca = load_mask(lote_dir / "mascaras_carcaca" / classe_slug / row["arquivo_mascara_carcaca"])
        gordura = load_mask(lote_dir / "mascaras_gordura" / classe_slug / row["arquivo_mascara_gordura"])

        center_x, _ = runtime.calcular_linha_central(carcaca)
        carcaca_esq, carcaca_dir = runtime.dividir_lados(carcaca, center_x)
        gordura_esq = gordura & carcaca_esq
        gordura_dir = gordura & carcaca_dir
        _, _, _, esquerda_int = runtime.calcular_percentual_regiao(carcaca_esq, gordura_esq)
        _, _, _, direita_int = runtime.calcular_percentual_regiao(carcaca_dir, gordura_dir)
        roi_resultados = runtime.calcular_resultados_rois(
            carcaca,
            gordura,
            carcaca_esq,
            carcaca_dir,
            gordura_esq,
            gordura_dir,
        )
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

        feat: dict[str, float | int | str] = {
            "arquivo": row["arquivo"],
            "classe_manual_num": classe_manual_num,
            "triagem_sigla": triagem_sigla,
            "classe_pred_regra_num": int(row["classe_pred_num"]),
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
        feat.update(
            build_extra_features(
                runtime,
                carcaca,
                gordura,
                carcaca_esq,
                carcaca_dir,
                gordura_esq,
                gordura_dir,
                classificacao,
            )
        )
        feat_rows.append(feat)
        X.append([float(feat[name]) for name in FEATURE_NAMES])
        y.append(classe_manual_num)

    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.int32)

    with (output_dir / "features_hierarquico.csv").open("w", newline="", encoding="utf-8") as fp:
        fieldnames = ["arquivo", "classe_manual_num", "triagem_sigla", "classe_pred_regra_num", *FEATURE_NAMES]
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for feat in feat_rows:
            writer.writerow({name: feat[name] for name in fieldnames})

    regra_pred = np.asarray([int(row["classe_pred_regra_num"]) for row in feat_rows], dtype=np.int32)
    regra_result = build_eval_result("regra_runtime_fullres", y_arr, regra_pred, None)
    direct_logreg = fit_direct_logreg_cv(X_arr, y_arr)
    direct_rf = fit_direct_rf_cv(X_arr, y_arr)
    hier_rf = fit_hierarchical_rf_cv(X_arr, y_arr)

    results = [regra_result, direct_logreg, direct_rf, hier_rf]
    with (output_dir / "resumo_modelos.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["modelo", "acc", "macro_f1", "acc_c1", "acc_c2", "acc_c3", "acc_c4", "acc_c5"])
        for result in results:
            writer.writerow(
                [
                    result.name,
                    f"{result.acc:.4f}",
                    f"{result.macro_f1:.4f}",
                    f"{result.per_class_acc[1]:.4f}",
                    f"{result.per_class_acc[2]:.4f}",
                    f"{result.per_class_acc[3]:.4f}",
                    f"{result.per_class_acc[4]:.4f}",
                    f"{result.per_class_acc[5]:.4f}",
                ]
            )

    for result in results:
        save_confusion(output_dir / f"matriz_{result.name}.csv", result.conf)
        with (output_dir / f"predicoes_{result.name}.csv").open("w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            header = ["arquivo", "classe_manual_num", "classe_pred_num"]
            if result.proba is not None:
                header.extend([f"proba_{class_value}" for class_value in [1, 2, 3, 4, 5]])
            writer.writerow(header)
            for idx, feat in enumerate(feat_rows):
                row_out = [feat["arquivo"], int(feat["classe_manual_num"]), int(result.pred[idx])]
                if result.proba is not None:
                    row_out.extend([f"{float(result.proba[idx, c - 1]):.6f}" for c in [1, 2, 3, 4, 5]])
                writer.writerow(row_out)

    rf_full = RandomForestClassifier(
        n_estimators=600,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    rf_full.fit(X_arr, y_arr)
    importances = sorted(
        zip(FEATURE_NAMES, rf_full.feature_importances_),
        key=lambda item: item[1],
        reverse=True,
    )
    with (output_dir / "importancia_features_direct_rf.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["feature", "importance"])
        for name, value in importances:
            writer.writerow([name, f"{float(value):.8f}"])

    readme = (
        "Protótipo offline com features anatômicas novas extraídas das máscaras do lote `fullres`.\n\n"
        "Objetivo:\n"
        "- manter o pipeline operacional intacto\n"
        "- enriquecer internamente a cabeça `01..05`\n"
        "- comparar multiclasses direto versus hierárquico\n\n"
        "Modelos avaliados:\n"
        "- `regra_runtime_fullres`: regra atual da runtime no lote fullres\n"
        "- `direct_logreg_anatomico`: logística multiclasses nas features novas\n"
        "- `direct_rf_anatomico`: random forest multiclasses nas features novas\n"
        "- `hierarchical_rf_anatomico`: estágios `01`, `05` e `02/03/04`\n\n"
        "Arquivos principais:\n"
        "- `resumo_modelos.csv`\n"
        "- `matriz_<modelo>.csv`\n"
        "- `predicoes_<modelo>.csv`\n"
        "- `importancia_features_direct_rf.csv`\n"
        "- `features_hierarquico.csv`\n"
    )
    (output_dir / "README.md").write_text(readme, encoding="utf-8")


if __name__ == "__main__":
    main()
