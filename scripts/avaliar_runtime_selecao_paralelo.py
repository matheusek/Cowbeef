from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image


RUNTIME = None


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
    module_name = f"prima_runtime_parallel_{os.getpid()}"
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--selection-csv",
        default="resultados/amostras_multidia_31-03_01-04_100ppd_sem_nome.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/runtime_base_manual_multidia_31-03_01-04_100ppd_sem_nome_parallel",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 2) - 1)),
    )
    return parser.parse_args()


def process_row(row: dict) -> dict:
    global RUNTIME
    path = Path(row["path"])
    rgb_uint8 = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    frame_bgr = rgb_uint8[..., ::-1].copy()

    t0 = time.perf_counter()
    resultado = RUNTIME.analisar_bgr_frame(row["arquivo"], frame_bgr)
    tempo_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "arquivo": row["arquivo"],
        "caminho": row.get("path_real") or str(path.resolve()),
        "source_tag": row.get("source_tag", ""),
        "source_root": row.get("source_root", ""),
        "classe_manual_pasta": row["classe_manual_pasta"],
        "classe_manual_num": int(row["classe_manual_num"]),
        "classe_manual_texto": row["classe_manual_texto"],
        "sigla_nome": row.get("sigla_nome", ""),
        "triagem_sigla": str(resultado.get("triagem_sigla", "")),
        "triagem_int": int(resultado.get("triagem_int", 0)),
        "classe_pred_num": int(resultado.get("classe_num", 0)),
        "classe_pred_texto": str(resultado.get("classe_texto", "")),
        "score_gordura": round(float(resultado.get("score_gordura", 0.0)), 2),
        "gordura_total_int": int(resultado.get("gordura_total_int", 0)),
        "gordura_esquerda_int": int(resultado.get("gordura_esquerda_int", 0)),
        "gordura_direita_int": int(resultado.get("gordura_direita_int", 0)),
        "tempo_analise_ms": round(tempo_ms, 2),
        "worker_pid": os.getpid(),
    }


def main() -> None:
    args = parse_args()
    global RUNTIME
    RUNTIME = load_runtime_module()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with Path(args.selection_csv).open("r", newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))

    headers = [
        "arquivo",
        "caminho",
        "source_tag",
        "source_root",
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
        "tempo_analise_ms",
        "worker_pid",
    ]
    csv_path = output_dir / "resultado_lote.csv"

    start = time.perf_counter()
    tempos_ms: list[float] = []
    resultados: list[dict] = []
    total = len(rows)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(process_row, row) for row in rows]
        for idx, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            resultados.append(result)
            tempos_ms.append(float(result["tempo_analise_ms"]))
            if idx % 50 == 0 or idx == total:
                print(
                    f"[{idx}/{total}] {result['arquivo']} "
                    f"manual={result['classe_manual_num']} "
                    f"triagem={result['triagem_sigla']} classe={result['classe_pred_num']} "
                    f"tempo={result['tempo_analise_ms']:.1f}ms"
                )

    resultados.sort(key=lambda row: (row["source_tag"], row["arquivo"]))
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        writer.writerows(resultados)

    elapsed_s = time.perf_counter() - start
    tempo_medio = float(np.mean(tempos_ms)) if tempos_ms else 0.0
    tempo_p95 = float(np.percentile(tempos_ms, 95)) if tempos_ms else 0.0
    tempo_max = float(np.max(tempos_ms)) if tempos_ms else 0.0

    readme = output_dir / "README.md"
    with readme.open("w", encoding="utf-8") as fp:
        fp.write("# Avaliacao paralela da runtime em selecao precomputada\n\n")
        fp.write(f"- CSV de selecao: `{args.selection_csv}`\n")
        fp.write(f"- Total de imagens: `{total}`\n")
        fp.write(f"- Workers: `{args.workers}`\n")
        fp.write(f"- Tempo total: `{elapsed_s:.2f} s`\n")
        fp.write(f"- Tempo medio por imagem: `{tempo_medio:.2f} ms`\n")
        fp.write(f"- Tempo p95 por imagem: `{tempo_p95:.2f} ms`\n")
        fp.write(f"- Tempo maximo por imagem: `{tempo_max:.2f} ms`\n")
        fp.write("- Arquivos gerados:\n")
        fp.write("  - resultado_lote.csv\n")


if __name__ == "__main__":
    main()
