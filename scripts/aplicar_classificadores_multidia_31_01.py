from __future__ import annotations

import argparse
import csv
import importlib.util
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
import time
import types

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


CLASS_MAP = {
    "01- Ausente": (1, "Ausente"),
    "02- Escassa": (2, "Escassa"),
    "03- Escassa Mais": (3, "Escassa Mais"),
    "04- Mediana": (4, "Mediana"),
    "05- Uniforme": (5, "Uniforme"),
    "06- Excessiva": (6, "Excessiva"),
    "07- Não Identificada": (7, "Nao Identificada"),
}

CLASS_TEXT = {
    1: "01-Ausente",
    2: "02-Escassa",
    3: "03-Escassa Mais",
    4: "04-Mediana",
    5: "05-Uniforme",
    6: "06-Excessiva",
    7: "07-Nao Identificada",
    8: "08-Sem Classificacao",
}

HYBRID_THRESHOLDS = {
    (1, 2): 0.55,
    (2, 3): 0.60,
    (3, 4): 0.55,
    (4, 5): 0.55,
}

PAIR_ORDER = [(4, 5), (3, 4), (2, 3), (1, 2)]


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
    module_name = "prima_runtime_multidia_apply"
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def load_module_from_path(module_name: str, path_str: str):
    path = Path(path_str).resolve()
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manual-root",
        action="append",
        dest="manual_roots",
        default=None,
        help="Pode ser informado mais de uma vez",
    )
    parser.add_argument(
        "--selection-csv",
        default="",
        help="CSV opcional com selecao precomputada; usa apenas path e classe manual da pasta",
    )
    parser.add_argument(
        "--train-features-csv",
        default="resultados/classificador_raw_anatomico_fullres_2026-04-15/features_raw_anatomico.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/inferencia_multidia_31-03_01-04_raw_anatomico_2026-04-18",
    )
    parser.add_argument(
        "--carcaca-metodo",
        default="grabcut_crop_bgmodel_grabcut_fullres",
    )
    parser.add_argument(
        "--gordura-metodo",
        default="relative_warm",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="0 sem limite",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Paraleliza a inferencia offline; use 1 para modo sequencial",
    )
    return parser.parse_args()


def inferir_source_tag(manual_root: Path) -> str:
    if manual_root.name == "Direcionamento da Classificação" and manual_root.parent.name:
        return manual_root.parent.name
    partes = [parte for parte in manual_root.parts if parte not in {"", "."}]
    return partes[-1] if partes else manual_root.name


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


def classe_texto_por_numero(value: int) -> str:
    return CLASS_TEXT.get(int(value), f"{int(value):02d}-Desconhecida")


def collect_items(manual_roots: list[Path], limit: int) -> list[dict]:
    items: list[dict] = []
    for manual_root in manual_roots:
        source_tag = inferir_source_tag(manual_root)
        for pasta in sorted(x for x in manual_root.iterdir() if x.is_dir()):
            classe = CLASS_MAP.get(pasta.name)
            if classe is None:
                continue
            classe_num, classe_texto = classe
            for path in sorted(pasta.iterdir()):
                if not path.is_file() or path.suffix.lower() != ".png":
                    continue
                items.append(
                    {
                        "path": str(path),
                        "path_real": str(path.resolve()),
                        "arquivo": path.name,
                        "source_tag": source_tag,
                        "source_root": str(manual_root.resolve()),
                        "classe_manual_pasta": pasta.name,
                        "classe_manual_num": classe_num,
                        "classe_manual_texto": classe_texto,
                    }
                )
                if limit > 0 and len(items) >= limit:
                    return items
    return items


def load_selection_csv(path: Path, limit: int) -> list[dict]:
    items: list[dict] = []
    with path.open("r", newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            items.append(
                {
                    "path": row.get("path") or row.get("caminho") or row.get("path_real"),
                    "path_real": row.get("path_real") or row.get("caminho") or str(Path(row["path"]).resolve()),
                    "arquivo": row["arquivo"],
                    "source_tag": row.get("source_tag", ""),
                    "source_root": row.get("source_root", ""),
                    "classe_manual_pasta": row["classe_manual_pasta"],
                    "classe_manual_num": int(row["classe_manual_num"]),
                    "classe_manual_texto": row["classe_manual_texto"],
                }
            )
            if limit > 0 and len(items) >= limit:
                break
    return items


def load_training_features(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rows = list(csv.DictReader(path.open("r", newline="", encoding="utf-8")))
    feature_names = [k for k in rows[0].keys() if k not in {"arquivo", "classe_manual_num", "triagem_sigla", "classe_pred_regra_num"}]
    x_train = np.asarray([[float(row[k]) for k in feature_names] for row in rows], dtype=np.float32)
    y_train = np.asarray([int(row["classe_manual_num"]) for row in rows], dtype=np.int32)
    return x_train, y_train, feature_names


def fit_base_svc(x_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(
                    C=2.0,
                    gamma="scale",
                    kernel="rbf",
                    probability=True,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model


def fit_pair_models(x_train: np.ndarray, y_train: np.ndarray) -> dict[tuple[int, int], Pipeline]:
    pair_models: dict[tuple[int, int], Pipeline] = {}
    for pair in HYBRID_THRESHOLDS:
        mask = np.isin(y_train, pair)
        pair_model = fit_base_svc(x_train[mask], y_train[mask])
        pair_models[pair] = pair_model
    return pair_models


def fit_ordinal_models(x_train: np.ndarray, y_train: np.ndarray) -> list[Pipeline]:
    models: list[Pipeline] = []
    for thr in [1, 2, 3, 4]:
        yy = (y_train > thr).astype(int)
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        solver="lbfgs",
                        class_weight="balanced",
                        max_iter=4000,
                        random_state=42,
                    ),
                ),
            ]
        )
        model.fit(x_train, yy)
        models.append(model)
    return models


def predict_base_svc(model: Pipeline, features: np.ndarray) -> tuple[int, np.ndarray]:
    probs = model.predict_proba(features[None, :])[0]
    classes = model.classes_.astype(int)
    pred = int(classes[int(np.argmax(probs))])
    full_probs = np.zeros(5, dtype=np.float32)
    for idx, class_value in enumerate(classes):
        full_probs[class_value - 1] = float(probs[idx])
    return pred, full_probs


def predict_hybrid(
    base_pred: int,
    pair_models: dict[tuple[int, int], Pipeline],
    features: np.ndarray,
) -> tuple[int, str]:
    pred = int(base_pred)
    used = ""
    for pair in PAIR_ORDER:
        if pred not in pair:
            continue
        model = pair_models[pair]
        probs = model.predict_proba(features[None, :])[0]
        classes = model.classes_.astype(int)
        prob_a = float(probs[int(np.where(classes == pair[0])[0][0])])
        prob_b = float(probs[int(np.where(classes == pair[1])[0][0])])
        pair_top = pair[0] if prob_a >= prob_b else pair[1]
        pair_conf = max(prob_a, prob_b)
        if pair_conf >= HYBRID_THRESHOLDS[pair]:
            pred = int(pair_top)
            used = f"{pair[0]}_{pair[1]}"
    return pred, used


def predict_ordinal(ordinal_models: list[Pipeline], features: np.ndarray) -> tuple[int, np.ndarray]:
    probs = np.zeros(4, dtype=np.float32)
    for idx, model in enumerate(ordinal_models):
        probs[idx] = float(model.predict_proba(features[None, :])[0, 1])
    for idx in range(1, 4):
        if probs[idx] > probs[idx - 1]:
            probs[idx] = probs[idx - 1]
    class_probs = np.zeros(5, dtype=np.float32)
    class_probs[0] = 1.0 - probs[0]
    class_probs[1] = probs[0] - probs[1]
    class_probs[2] = probs[1] - probs[2]
    class_probs[3] = probs[2] - probs[3]
    class_probs[4] = probs[3]
    class_probs = np.clip(class_probs, 0.0, 1.0)
    class_probs /= max(float(class_probs.sum()), 1e-6)
    pred = int(np.argmax(class_probs) + 1)
    return pred, class_probs


def compute_feature_row(feature_base, hier_mod, raw_mod, rgb_uint8: np.ndarray, triagem_sigla: str, carcaca_metodo: str, gordura_metodo: str) -> dict:
    rgb = rgb_uint8.astype(np.float32)
    ycbcr = np.asarray(Image.fromarray(rgb_uint8, mode="RGB").convert("YCbCr"), dtype=np.float32)
    y, cb, cr = [ycbcr[..., idx] for idx in range(3)]
    carcaca = feature_base.segmentar_carcaca_por_metodo(carcaca_metodo, rgb, y, cb, cr)
    gordura = feature_base.segmentar_gordura_por_metodo(gordura_metodo, rgb, y, cb, cr, carcaca)
    center_x, _ = feature_base.calcular_linha_central(carcaca)
    carcaca_esq, carcaca_dir = feature_base.dividir_lados(carcaca, center_x)
    gordura_esq = gordura & carcaca_esq
    gordura_dir = gordura & carcaca_dir
    _, _, _, esquerda_int = feature_base.calcular_percentual_regiao(carcaca_esq, gordura_esq)
    _, _, _, direita_int = feature_base.calcular_percentual_regiao(carcaca_dir, gordura_dir)
    roi_resultados = feature_base.calcular_resultados_rois(carcaca, gordura, carcaca_esq, carcaca_dir, gordura_esq, gordura_dir)
    gordura_total_int = feature_base.clamp_modbus_int((float(gordura.sum()) / float(max(int(carcaca.sum()), 1))) * 100.0)
    orientacao_int = 1 if triagem_sigla == "CE" else 2
    classificacao = feature_base.classificar_carcaca_por_percentuais(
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
    gordura_pct = (float(gordura.sum()) / float(max(int(carcaca.sum()), 1))) * 100.0
    base_feat = {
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
        "gordura_pct": gordura_pct,
        "carcaca_px_k": int(carcaca.sum()) / 1000.0,
    }
    extra_feat = hier_mod.build_extra_features(feature_base, carcaca, gordura, carcaca_esq, carcaca_dir, gordura_esq, gordura_dir, classificacao)
    raw_feat = raw_mod.build_raw_features(feature_base, rgb_uint8, carcaca, gordura)
    all_feat = {}
    all_feat.update(base_feat)
    all_feat.update(extra_feat)
    all_feat.update(raw_feat)
    return {
        "features": all_feat,
        "carcaca": carcaca,
        "gordura": gordura,
        "classificacao_regra": classificacao,
        "carcaca_px": int(carcaca.sum()),
        "gordura_px": int(gordura.sum()),
        "gordura_pct": gordura_pct,
    }


def write_csv(path: Path, rows: list[dict], headers: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if not args.manual_roots:
        args.manual_roots = [
            "banco de dados/31-03 - OK/Direcionamento da Classificação",
            "banco de dados/01-04 - OK/Direcionamento da Classificação",
        ]

    runtime = load_runtime_module()
    feature_base = load_module_from_path("prima_feature_base_apply", "scripts/testar_percentual_gordura.py")
    hier_mod = load_module_from_path("prima_hierarquico_features_apply", "scripts/treinar_classificador_hierarquico_anatomico_fullres.py")
    raw_mod = load_module_from_path("prima_raw_features_apply", "scripts/treinar_classificador_raw_anatomico_fullres.py")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.selection_csv:
        items = load_selection_csv(Path(args.selection_csv), args.limit)
    else:
        items = collect_items([Path(root) for root in args.manual_roots], args.limit)

    x_train, y_train, feature_names = load_training_features(Path(args.train_features_csv))
    base_svc = fit_base_svc(x_train, y_train)
    pair_models = fit_pair_models(x_train, y_train)
    ordinal_models = fit_ordinal_models(x_train, y_train)
    triagem_model = runtime.load_triagem_model()

    rows_out: list[dict] = []
    feature_rows_out: list[dict] = []
    start = time.perf_counter()

    def process_item(item: dict) -> dict:
        t0 = time.perf_counter()
        rgb_uint8 = np.asarray(Image.open(item["path"]).convert("RGB"), dtype=np.uint8)

        triagem_sigla = "CV"
        triagem_scores = None
        if triagem_model is not None:
            try:
                triagem_sigla, triagem_scores = runtime.predict_triagem_model(triagem_model, rgb_uint8)
            except Exception:
                triagem_sigla = "CV"
        triagem_sigla = str(triagem_sigla).upper()
        triagem_int = next((codigo for codigo, dados in runtime.ORIENTACOES.items() if dados["sigla"] == triagem_sigla), 0)

        classe_pred_regra_num = 8 if triagem_sigla == "SC" else 7
        classe_pred_base_svc_num = classe_pred_regra_num
        classe_pred_hybrid_num = classe_pred_regra_num
        classe_pred_ordinal_logreg_num = classe_pred_regra_num
        specialist_used = ""
        carcaca_px = 0
        gordura_px = 0
        gordura_pct = 0.0
        score_gordura = 0.0

        if triagem_sigla in {"CE", "CD"}:
            computed = compute_feature_row(feature_base, hier_mod, raw_mod, rgb_uint8, triagem_sigla, args.carcaca_metodo, args.gordura_metodo)
            vector = np.asarray([float(computed["features"].get(name, 0.0)) for name in feature_names], dtype=np.float32)
            regra = computed["classificacao_regra"]
            classe_pred_regra_num = int(regra.classe_num)
            score_gordura = float(regra.score_gordura)
            carcaca_px = int(computed["carcaca_px"])
            gordura_px = int(computed["gordura_px"])
            gordura_pct = float(computed["gordura_pct"])

            classe_pred_base_svc_num, _ = predict_base_svc(base_svc, vector)
            classe_pred_hybrid_num, specialist_used = predict_hybrid(classe_pred_base_svc_num, pair_models, vector)
            classe_pred_ordinal_logreg_num, _ = predict_ordinal(ordinal_models, vector)
            feature_payload = {
                "source_tag": item["source_tag"],
                "source_root": item["source_root"],
                "arquivo": item["arquivo"],
                "caminho": item["path_real"],
                "classe_manual_pasta": item["classe_manual_pasta"],
                "classe_manual_num": int(item["classe_manual_num"]),
                "classe_manual_texto": item["classe_manual_texto"],
                "triagem_sigla": triagem_sigla,
                "classe_pred_regra_num": int(classe_pred_regra_num),
                **{name: float(computed["features"].get(name, 0.0)) for name in feature_names},
            }
        else:
            feature_payload = None

        return {
            "prediction_row": {
                "arquivo": item["arquivo"],
                "caminho": item["path_real"],
                "source_tag": item["source_tag"],
                "source_root": item["source_root"],
                "classe_manual_pasta": item["classe_manual_pasta"],
                "classe_manual_num": int(item["classe_manual_num"]),
                "classe_manual_texto": item["classe_manual_texto"],
                "triagem_sigla": triagem_sigla,
                "triagem_int": triagem_int,
                "triagem_scores": "" if triagem_scores is None else np.array2string(np.asarray(triagem_scores), precision=4, separator=" "),
                "carcaca_px": carcaca_px,
                "gordura_px": gordura_px,
                "gordura_pct": round(gordura_pct, 4),
                "score_gordura_regra": round(score_gordura, 4),
                "classe_pred_regra_num": int(classe_pred_regra_num),
                "classe_pred_regra_texto": classe_texto_por_numero(int(classe_pred_regra_num)),
                "classe_pred_base_svc_num": int(classe_pred_base_svc_num),
                "classe_pred_base_svc_texto": classe_texto_por_numero(int(classe_pred_base_svc_num)),
                "classe_pred_hybrid_num": int(classe_pred_hybrid_num),
                "classe_pred_hybrid_texto": classe_texto_por_numero(int(classe_pred_hybrid_num)),
                "classe_pred_ordinal_logreg_num": int(classe_pred_ordinal_logreg_num),
                "classe_pred_ordinal_logreg_texto": classe_texto_por_numero(int(classe_pred_ordinal_logreg_num)),
                "specialist_used": specialist_used,
                "tempo_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
            "feature_row": feature_payload,
        }

    if args.workers <= 1:
        for idx, item in enumerate(items, start=1):
            payload = process_item(item)
            row = payload["prediction_row"]
            rows_out.append(row)
            if payload["feature_row"] is not None:
                feature_rows_out.append(payload["feature_row"])
            if idx % 25 == 0 or idx == len(items):
                print(
                    f"[{idx}/{len(items)}] {item['arquivo']} "
                    f"manual={item['classe_manual_num']} triagem={row['triagem_sigla']} "
                    f"svc={row['classe_pred_base_svc_num']} hybrid={row['classe_pred_hybrid_num']} "
                    f"ord={row['classe_pred_ordinal_logreg_num']}"
                )
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(process_item, item): item for item in items}
            for idx, future in enumerate(as_completed(futures), start=1):
                item = futures[future]
                payload = future.result()
                row = payload["prediction_row"]
                rows_out.append(row)
                if payload["feature_row"] is not None:
                    feature_rows_out.append(payload["feature_row"])
                if idx % 25 == 0 or idx == len(items):
                    print(
                        f"[{idx}/{len(items)}] {item['arquivo']} "
                        f"manual={item['classe_manual_num']} triagem={row['triagem_sigla']} "
                        f"svc={row['classe_pred_base_svc_num']} hybrid={row['classe_pred_hybrid_num']} "
                        f"ord={row['classe_pred_ordinal_logreg_num']}"
                    )

    rows_out.sort(key=lambda row: (row["source_tag"], row["arquivo"]))

    headers = list(rows_out[0].keys()) if rows_out else []
    if rows_out:
        write_csv(output_dir / "predicoes.csv", rows_out, headers)
    if feature_rows_out:
        feature_rows_out.sort(key=lambda row: (row["source_tag"], row["arquivo"]))
        write_csv(output_dir / "features_extraidas.csv", feature_rows_out, list(feature_rows_out[0].keys()))

    summary_rows: list[dict] = []
    models = [
        ("classe_pred_regra_num", "regra_runtime"),
        ("classe_pred_base_svc_num", "base_svc_raw"),
        ("classe_pred_hybrid_num", "hybrid_specialists_raw"),
        ("classe_pred_ordinal_logreg_num", "ordinal_logreg"),
    ]
    groups: dict[str, list[dict]] = defaultdict(list)
    groups["TOTAL"] = rows_out
    for row in rows_out:
        groups[row["source_tag"]].append(row)

    for group_name, group_rows in groups.items():
        total = len(group_rows)
        for col_name, model_name in models:
            acertos = sum(int(row["classe_manual_num"]) == int(row[col_name]) for row in group_rows)
            summary_rows.append(
                {
                    "grupo": group_name,
                    "modelo": model_name,
                    "total": total,
                    "acertos": acertos,
                    "acc": round((acertos / total) if total else 0.0, 6),
                }
            )
    write_csv(output_dir / "resumo_acc.csv", summary_rows, ["grupo", "modelo", "total", "acertos", "acc"])

    confusion_rows: list[dict] = []
    for col_name, model_name in models:
        confusion: dict[int, Counter[int]] = defaultdict(Counter)
        for row in rows_out:
            confusion[int(row["classe_manual_num"])][int(row[col_name])] += 1
        for classe_real in sorted(confusion):
            row_out = {
                "modelo": model_name,
                "classe_real_num": classe_real,
                "classe_real_texto": classe_texto_por_numero(classe_real),
            }
            for classe_pred in range(1, 9):
                row_out[f"pred_{classe_pred}"] = confusion[classe_real][classe_pred]
            confusion_rows.append(row_out)
    write_csv(
        output_dir / "matriz_confusao.csv",
        confusion_rows,
        ["modelo", "classe_real_num", "classe_real_texto", "pred_1", "pred_2", "pred_3", "pred_4", "pred_5", "pred_6", "pred_7", "pred_8"],
    )

    readme = output_dir / "README.md"
    elapsed_s = time.perf_counter() - start
    with readme.open("w", encoding="utf-8") as fp:
        fp.write("# Inferencia offline em 31-03 e 01-04\n\n")
        fp.write("Base de treino:\n")
        fp.write(f"- `{args.train_features_csv}`\n\n")
        fp.write("Bases avaliadas:\n")
        if args.selection_csv:
            fp.write(f"- selecao precomputada: `{args.selection_csv}`\n")
        else:
            for root in args.manual_roots:
                fp.write(f"- `{root}`\n")
        fp.write(f"\nTotal de imagens: `{len(rows_out)}`\n")
        fp.write(f"Tempo total: `{elapsed_s:.2f} s`\n")
        fp.write(f"Workers: `{args.workers}`\n")
        fp.write(f"Metodo de carcaca: `{args.carcaca_metodo}`\n")
        fp.write("\nObservacoes:\n")
        fp.write("- o nome do arquivo nao entra como feature de classificacao\n")
        fp.write("- a classe manual vem apenas da pasta de origem\n")
        fp.write("- os modelos `base_svc_raw`, `hybrid_specialists_raw` e `ordinal_logreg` treinam em `01..05`\n")
        fp.write("- `07-Nao Identificada` e `08-Sem Classificacao` continuam vindo da triagem inicial\n")
        fp.write("- `06-Excessiva` nao existe na base de treino `02-04`, entao continua sendo um caso sem supervisao dedicada nesses modelos\n")


if __name__ == "__main__":
    main()
