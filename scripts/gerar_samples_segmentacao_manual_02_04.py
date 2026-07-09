from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import random
from pathlib import Path
import sys
import time
import types

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


CLASS_MAP = {
    "01- Ausente": (1, "Ausente"),
    "02- Escassa": (2, "Escassa"),
    "03- Escassa Mais": (3, "Escassa Mais"),
    "04- Mediana": (4, "Mediana"),
    "05- Uniforme": (5, "Uniforme"),
    "06- Excessiva": (6, "Excessiva"),
    "07- Não Identificada": (7, "Nao Identificada"),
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
    module_name = "prima_runtime_samples"
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manual-root",
        default="banco de dados/02-04-avaliados/02-04 - OK/Direcionamento da Classificação",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/samples_segmentacao_manual_02_04",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260413,
    )
    return parser.parse_args()


def inferir_sigla_nome(nome: str) -> str:
    if nome.endswith("-CE.png"):
        return "CE"
    if nome.endswith("-CD.png"):
        return "CD"
    if nome.endswith("-CV.png"):
        return "CV"
    return "OUTRO"


def coletar_itens(manual_root: Path) -> list[dict]:
    itens: list[dict] = []
    for pasta in sorted(x for x in manual_root.iterdir() if x.is_dir()):
        classe = CLASS_MAP.get(pasta.name)
        if classe is None:
            continue
        classe_num, classe_texto = classe
        for path in sorted(pasta.iterdir()):
            if not path.is_file() or path.suffix.lower() != ".png":
                continue
            itens.append(
                {
                    "path": path,
                    "arquivo": path.name,
                    "classe_manual_pasta": pasta.name,
                    "classe_manual_num": classe_num,
                    "classe_manual_texto": classe_texto,
                    "sigla_nome": inferir_sigla_nome(path.name),
                }
            )
    return itens


def selecionar_amostras(itens: list[dict], samples_per_class: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    por_classe: dict[int, list[dict]] = defaultdict(list)
    for item in itens:
        por_classe[item["classe_manual_num"]].append(item)
    selecionados: list[dict] = []
    for classe_num in sorted(por_classe):
        bucket = por_classe[classe_num][:]
        rng.shuffle(bucket)
        selecionados.extend(sorted(bucket[: min(samples_per_class, len(bucket))], key=lambda x: x["arquivo"]))
    return selecionados


def mask_to_image(mask: np.ndarray) -> Image.Image:
    arr = np.where(mask, 255, 0).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def overlay_segmentacao(rgb_uint8: np.ndarray, carcaca: np.ndarray, gordura: np.ndarray) -> Image.Image:
    base = rgb_uint8.astype(np.float32).copy()

    carcaca_fill = carcaca.astype(bool)
    gordura_fill = gordura.astype(bool)
    carcaca_edge = ndi.binary_dilation(carcaca_fill, iterations=1) ^ carcaca_fill
    gordura_edge = ndi.binary_dilation(gordura_fill, iterations=1) ^ gordura_fill

    green = np.array([80, 255, 140], dtype=np.float32)
    red = np.array([255, 80, 80], dtype=np.float32)
    yellow = np.array([255, 220, 60], dtype=np.float32)

    base[carcaca_fill] = (base[carcaca_fill] * 0.78) + (green * 0.22)
    base[gordura_fill] = (base[gordura_fill] * 0.50) + (red * 0.50)
    base[carcaca_edge] = green
    base[gordura_edge] = yellow
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")


def salvar_csv_rows(path: Path, headers: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    runtime = load_runtime_module()

    manual_root = Path(args.manual_root)
    output_dir = Path(args.output_dir)
    dir_orig = output_dir / "originais"
    dir_carc = output_dir / "mascaras_carcaca"
    dir_gord = output_dir / "mascaras_gordura"
    dir_overlay = output_dir / "overlays"
    for d in (dir_orig, dir_carc, dir_gord, dir_overlay):
        d.mkdir(parents=True, exist_ok=True)

    itens = coletar_itens(manual_root)
    itens = selecionar_amostras(itens, args.samples_per_class, args.seed)

    rows: list[dict] = []
    for idx, item in enumerate(itens, start=1):
        rgb_uint8 = np.asarray(Image.open(item["path"]).convert("RGB"), dtype=np.uint8)
        rgb = rgb_uint8.astype(np.float32)
        ycbcr = np.asarray(Image.fromarray(rgb_uint8, mode="RGB").convert("YCbCr"), dtype=np.float32)
        y, cb, cr = [ycbcr[..., i] for i in range(3)]

        t0 = time.perf_counter()
        triagem_sigla = "CV"
        triagem_model = runtime.load_triagem_model()
        if triagem_model:
            try:
                triagem_sigla, _ = runtime.predict_triagem_model(triagem_model, rgb_uint8)
            except Exception:
                triagem_sigla = "CV"

        carcaca = runtime.segmentar_carcaca(rgb, y, cb, cr)
        gordura = runtime.segmentar_gordura(rgb, y, cb, cr, carcaca)
        center_x, _ = runtime.calcular_linha_central(carcaca)
        carcaca_esq, carcaca_dir = runtime.dividir_lados(carcaca, center_x)
        gordura_esq = gordura & carcaca_esq
        gordura_dir = gordura & carcaca_dir
        _, _, _, esquerda_int = runtime.calcular_percentual_regiao(carcaca_esq, gordura_esq)
        _, _, _, direita_int = runtime.calcular_percentual_regiao(carcaca_dir, gordura_dir)
        roi_resultados = runtime.calcular_resultados_rois(carcaca, gordura, carcaca_esq, carcaca_dir, gordura_esq, gordura_dir)
        gordura_total_int = runtime.clamp_modbus_int((float(gordura.sum()) / float(max(int(carcaca.sum()), 1))) * 100.0)
        orientacao_int = next((codigo for codigo, dados in runtime.ORIENTACOES.items() if dados["sigla"] == triagem_sigla), 3)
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
        tempo_ms = (time.perf_counter() - t0) * 1000.0

        carcaca_px = int(carcaca.sum())
        gordura_px = int(gordura.sum())
        gordura_pct = (gordura_px / carcaca_px) * 100.0 if carcaca_px else 0.0

        Image.fromarray(rgb_uint8, mode="RGB").save(dir_orig / item["arquivo"])
        mask_to_image(carcaca).save(dir_carc / item["arquivo"].replace(".png", "__mascara_carcaca.png"))
        mask_to_image(gordura).save(dir_gord / item["arquivo"].replace(".png", "__mascara_gordura.png"))
        overlay_segmentacao(rgb_uint8, carcaca, gordura).save(dir_overlay / item["arquivo"].replace(".png", "__overlay_segmentacao.png"))

        rows.append(
            {
                "arquivo": item["arquivo"],
                "caminho": str(item["path"].resolve()),
                "classe_manual_num": item["classe_manual_num"],
                "classe_manual_texto": item["classe_manual_texto"],
                "sigla_nome": item["sigla_nome"],
                "triagem_pred_sigla": triagem_sigla,
                "classe_pred_num": classificacao.classe_num,
                "classe_pred_texto": classificacao.classe_texto,
                "score_gordura": round(float(classificacao.score_gordura), 2),
                "gordura_total_int": int(gordura_total_int),
                "carcaca_px": carcaca_px,
                "gordura_px": gordura_px,
                "gordura_pct": round(gordura_pct, 2),
                "tempo_analise_ms": round(tempo_ms, 2),
                "arquivo_mascara_carcaca": item["arquivo"].replace(".png", "__mascara_carcaca.png"),
                "arquivo_mascara_gordura": item["arquivo"].replace(".png", "__mascara_gordura.png"),
                "arquivo_overlay": item["arquivo"].replace(".png", "__overlay_segmentacao.png"),
            }
        )
        print(f"[{idx}/{len(itens)}] {item['arquivo']} manual={item['classe_manual_num']} triagem={triagem_sigla} classe={classificacao.classe_num} tempo={tempo_ms:.1f}ms")

    headers = [
        "arquivo",
        "caminho",
        "classe_manual_num",
        "classe_manual_texto",
        "sigla_nome",
        "triagem_pred_sigla",
        "classe_pred_num",
        "classe_pred_texto",
        "score_gordura",
        "gordura_total_int",
        "carcaca_px",
        "gordura_px",
        "gordura_pct",
        "tempo_analise_ms",
        "arquivo_mascara_carcaca",
        "arquivo_mascara_gordura",
        "arquivo_overlay",
    ]
    salvar_csv_rows(output_dir / "samples.csv", headers, rows)

    with (output_dir / "README.md").open("w", encoding="utf-8") as fp:
        fp.write("# Samples de Segmentacao Manual 02-04\n\n")
        fp.write(f"- Total de amostras: `{len(rows)}`\n")
        fp.write(f"- Samples por classe manual: `{args.samples_per_class}`\n")
        fp.write("- Artefatos por imagem:\n")
        fp.write("  - original\n")
        fp.write("  - mascara da carcaca\n")
        fp.write("  - mascara da gordura\n")
        fp.write("  - overlay combinado\n")


if __name__ == "__main__":
    main()
