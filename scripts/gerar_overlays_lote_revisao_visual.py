from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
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
    module_name = "prima_runtime_overlay_lote"
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def bgr_to_pil(frame_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(frame_bgr[..., ::-1].astype(np.uint8), mode="RGB")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifesto-csv",
        default="resultados/lote_revisao_visual_50_2026-04-19/manifesto.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/lote_revisao_visual_50_2026-04-19/overlays_runtime",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runtime = load_runtime_module()
    manifesto_csv = Path(args.manifesto_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(manifesto_csv.open("r", newline="", encoding="utf-8")))
    out_rows: list[dict] = []

    for idx, row in enumerate(rows, start=1):
        img_path = Path(row["caminho_original"])
        rgb_uint8 = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        frame_bgr = rgb_uint8[..., ::-1].copy()
        resultado = runtime.analisar_bgr_frame(row["arquivo_original"], frame_bgr)
        overlay_name = Path(row["arquivo_copiado"]).stem + "__overlay_runtime.png"
        bgr_to_pil(resultado["frame_audit"]).save(output_dir / overlay_name)

        out_rows.append(
            {
                "idx": row["idx"],
                "arquivo_original": row["arquivo_original"],
                "overlay_runtime": overlay_name,
                "triagem_sigla_runtime": str(resultado.get("triagem_sigla", "")),
                "classe_runtime_num": int(resultado.get("classe_num", 0)),
                "classe_runtime_texto": str(resultado.get("classe_texto", "")),
                "score_gordura_runtime": round(float(resultado.get("score_gordura", 0.0)), 4),
                "gordura_total_int_runtime": int(resultado.get("gordura_total_int", 0)),
                "gordura_esquerda_int_runtime": int(resultado.get("gordura_esquerda_int", 0)),
                "gordura_direita_int_runtime": int(resultado.get("gordura_direita_int", 0)),
                "pred_base_manifesto": row.get("pred_base", ""),
                "pred_focused_manifesto": row.get("pred_focused", ""),
                "motivo_revisao": row.get("motivo_revisao", ""),
            }
        )

        if idx % 10 == 0 or idx == len(rows):
            print(f"[{idx}/{len(rows)}] {row['arquivo_original']} -> {overlay_name}")

    csv_out = output_dir / "overlays_runtime_manifesto.csv"
    with csv_out.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    readme = output_dir / "README.md"
    with readme.open("w", encoding="utf-8") as fp:
        fp.write("# Overlays runtime do lote de revisao visual\n\n")
        fp.write(f"- Manifesto de entrada: `{manifesto_csv}`\n")
        fp.write(f"- Total de imagens: `{len(rows)}`\n")
        fp.write("- Saidas:\n")
        fp.write("  - `*.png` com overlay estilo runtime CVU300\n")
        fp.write("  - `overlays_runtime_manifesto.csv`\n")


if __name__ == "__main__":
    main()
