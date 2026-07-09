from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path
import sys
import time
import types

import numpy as np
from PIL import Image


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
    module_name = "prima_runtime_alt_carcaca"
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def load_base_module():
    base_path = Path("scripts/testar_percentual_gordura.py").resolve()
    spec = importlib.util.spec_from_file_location("prima_alt_carcaca_base", base_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-lote-csv",
        default="resultados/runtime_base_manual_02_04_lote_100max/resultado_lote.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/runtime_manual_02_04_alt_carcaca_fullres_100max",
    )
    parser.add_argument(
        "--carcaca-metodo",
        default="grabcut_crop_bgmodel_grabcut_fullres",
        choices=(
            "heuristica",
            "grabcut",
            "grabcut_crop",
            "grabcut_crop_refino_leve",
            "grabcut_crop_area_min",
            "grabcut_crop_bottom_clamp",
            "grabcut_crop_mid_lateral_clamp",
            "grabcut_crop_strip_cut",
            "grabcut_crop_bgmodel_silhueta",
            "grabcut_crop_bgmodel_grabcut_fullres",
            "grabcut_crop_roi_join",
            "grabcut_crop_dualpass",
            "grabcut_crop_top_bottom_refino",
        ),
    )
    return parser.parse_args()


def slug_classe(nome: str) -> str:
    return (
        nome.replace(" ", "_")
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


def bool_mask_to_pil(mask: np.ndarray) -> Image.Image:
    arr = np.where(mask, 255, 0).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def append_csv_row(path: Path, headers: list[str], row: dict) -> None:
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    runtime = load_runtime_module()
    base = load_base_module()

    source_csv = Path(args.source_lote_csv)
    source_rows = list(csv.DictReader(source_csv.open(encoding="utf-8")))
    output_dir = Path(args.output_dir)
    orig_root = output_dir / "originais"
    audit_root = output_dir / "audits_runtime"
    carc_root = output_dir / "mascaras_carcaca"
    gord_root = output_dir / "mascaras_gordura"
    for base_dir in (orig_root, audit_root, carc_root, gord_root):
        base_dir.mkdir(parents=True, exist_ok=True)

    headers = [
        "arquivo",
        "caminho",
        "classe_manual_pasta",
        "classe_manual_num",
        "classe_manual_texto",
        "sigla_nome",
        "triagem_sigla",
        "triagem_int",
        "classe_pred_num",
        "classe_pred_texto",
        "score_gordura",
        "gordura_total_int",
        "gordura_esquerda_int",
        "gordura_direita_int",
        "carcaca_px",
        "gordura_px",
        "gordura_pct",
        "tempo_analise_ms",
        "arquivo_audit",
        "arquivo_mascara_carcaca",
        "arquivo_mascara_gordura",
    ]
    csv_path = output_dir / "resultado_lote.csv"
    if csv_path.exists():
        csv_path.unlink()

    triagem_model = runtime.load_triagem_model()
    tempos_ms: list[float] = []

    total = len(source_rows)
    for idx, row in enumerate(source_rows, start=1):
        path = Path(row["caminho"])
        rgb_uint8 = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        classe_dir = slug_classe(row["classe_manual_pasta"])
        for base_dir in (orig_root, audit_root, carc_root, gord_root):
            (base_dir / classe_dir).mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        triagem_sigla = "CV"
        if triagem_model:
            try:
                triagem_sigla, _ = runtime.predict_triagem_model(triagem_model, rgb_uint8)
            except Exception:
                triagem_sigla = "CV"
        triagem_sigla = str(triagem_sigla).upper()
        triagem_int = next((codigo for codigo, dados in runtime.ORIENTACOES.items() if dados["sigla"] == triagem_sigla), 0)

        carcaca = np.zeros(rgb_uint8.shape[:2], dtype=bool)
        gordura = np.zeros(rgb_uint8.shape[:2], dtype=bool)
        gordura_total_int = 0
        esquerda_int = 0
        direita_int = 0
        carcaca_px = 0
        gordura_px = 0
        gordura_pct = 0.0
        classe_pred_num = 8 if triagem_sigla == "SC" else 7
        classe_pred_texto = "Sem_Classificacao" if triagem_sigla == "SC" else "Nao_Identificada"
        score_gordura = 0.0

        if triagem_sigla in {"CE", "CD"}:
            rgb = rgb_uint8.astype(np.float32)
            ycbcr = np.asarray(Image.fromarray(rgb_uint8, mode="RGB").convert("YCbCr"), dtype=np.float32)
            y, cb, cr = [ycbcr[..., i] for i in range(3)]
            carcaca = base.segmentar_carcaca_por_metodo(args.carcaca_metodo, rgb, y, cb, cr)
            gordura = runtime.segmentar_gordura(rgb, y, cb, cr, carcaca)
            carcaca_px = int(carcaca.sum())
            gordura_px = int(gordura.sum())
            gordura_pct = (gordura_px / carcaca_px) * 100.0 if carcaca_px else 0.0
            center_x, valid_rows = runtime.calcular_linha_central(carcaca)
            carcaca_esq, carcaca_dir = runtime.dividir_lados(carcaca, center_x)
            gordura_esq = gordura & carcaca_esq
            gordura_dir = gordura & carcaca_dir
            _, _, _, esquerda_int = runtime.calcular_percentual_regiao(carcaca_esq, gordura_esq)
            _, _, _, direita_int = runtime.calcular_percentual_regiao(carcaca_dir, gordura_dir)
            roi_resultados = runtime.calcular_resultados_rois(carcaca, gordura, carcaca_esq, carcaca_dir, gordura_esq, gordura_dir)
            gordura_total_int = runtime.clamp_modbus_int((float(gordura.sum()) / float(max(int(carcaca.sum()), 1))) * 100.0)
            orientacao = runtime.ResultadoOrientacao(
                orientacao=runtime.sigla_para_label(triagem_sigla),
                score=0.0,
                esquerda_ref_px=0.0,
                direita_ref_px=0.0,
                esquerda_inf_px=0.0,
                direita_inf_px=0.0,
            )
            classificacao = runtime.classificar_carcaca_por_percentuais(
                orientacao_int=triagem_int,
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
            classe_pred_num = classificacao.classe_num
            classe_pred_texto = classificacao.classe_texto
            score_gordura = classificacao.score_gordura
            audit_img = runtime.montar_overlay(
                rgb,
                carcaca,
                gordura,
                roi_resultados,
                center_x,
                valid_rows,
                esquerda_int,
                direita_int,
                orientacao,
                classificacao,
            )
        else:
            audit_img = runtime.montar_audit_simples(rgb_uint8.astype(np.float32), triagem_sigla, classe_pred_texto)

        tempo_ms = (time.perf_counter() - t0) * 1000.0
        tempos_ms.append(tempo_ms)

        nome_stem = path.stem
        arquivo_audit = f"{nome_stem}__audit_runtime.png"
        arquivo_carc = f"{nome_stem}__mascara_carcaca.png"
        arquivo_gord = f"{nome_stem}__mascara_gordura.png"

        Image.fromarray(rgb_uint8, mode="RGB").save(orig_root / classe_dir / row["arquivo"])
        audit_img.save(audit_root / classe_dir / arquivo_audit)
        bool_mask_to_pil(carcaca).save(carc_root / classe_dir / arquivo_carc)
        bool_mask_to_pil(gordura).save(gord_root / classe_dir / arquivo_gord)

        out_row = {
            "arquivo": row["arquivo"],
            "caminho": row["caminho"],
            "classe_manual_pasta": row["classe_manual_pasta"],
            "classe_manual_num": row["classe_manual_num"],
            "classe_manual_texto": row["classe_manual_texto"],
            "sigla_nome": row["sigla_nome"],
            "triagem_sigla": triagem_sigla,
            "triagem_int": triagem_int,
            "classe_pred_num": classe_pred_num,
            "classe_pred_texto": classe_pred_texto,
            "score_gordura": round(float(score_gordura), 2),
            "gordura_total_int": int(gordura_total_int),
            "gordura_esquerda_int": int(esquerda_int),
            "gordura_direita_int": int(direita_int),
            "carcaca_px": carcaca_px,
            "gordura_px": gordura_px,
            "gordura_pct": round(gordura_pct, 2),
            "tempo_analise_ms": round(tempo_ms, 2),
            "arquivo_audit": arquivo_audit,
            "arquivo_mascara_carcaca": arquivo_carc,
            "arquivo_mascara_gordura": arquivo_gord,
        }
        append_csv_row(csv_path, headers, out_row)
        if idx % 50 == 0 or idx == total:
            print(
                f"[{idx}/{total}] {row['arquivo']} triagem={triagem_sigla} "
                f"classe={classe_pred_num} tempo={tempo_ms:.1f}ms"
            )

    tempo_medio = float(np.mean(tempos_ms)) if tempos_ms else 0.0
    tempo_p95 = float(np.percentile(tempos_ms, 95)) if tempos_ms else 0.0
    tempo_max = float(np.max(tempos_ms)) if tempos_ms else 0.0
    with (output_dir / "README.md").open("w", encoding="utf-8") as fp:
        fp.write("# Lote Runtime x Base Manual 02-04 com Carcaca Alternativa\n\n")
        fp.write(f"- Metodo de carcaca: `{args.carcaca_metodo}`\n")
        fp.write(f"- Total de imagens: `{total}`\n")
        fp.write(f"- Tempo medio: `{tempo_medio:.2f} ms`\n")
        fp.write(f"- Tempo p95: `{tempo_p95:.2f} ms`\n")
        fp.write(f"- Tempo maximo: `{tempo_max:.2f} ms`\n")
        fp.write("- Pastas geradas:\n")
        fp.write("  - originais/\n")
        fp.write("  - audits_runtime/\n")
        fp.write("  - mascaras_carcaca/\n")
        fp.write("  - mascaras_gordura/\n")
        fp.write("  - resultado_lote.csv\n")


if __name__ == "__main__":
    main()
