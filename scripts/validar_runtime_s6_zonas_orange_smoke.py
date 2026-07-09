from __future__ import annotations

import argparse
import csv
from pathlib import Path
import random
import sys
import time
import types

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_PATH = ROOT / "scripts/runtime_cvu300/script_prima_foods_7C5JT5S6.py"
DEFAULT_INPUT_DIR = ROOT / "banco de dados/conferidos_abril_2026"
DEFAULT_OUTPUT_DIR = ROOT / "resultados/smoke_runtime_s6_zonas_orange_2026-06-23"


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
            return str(ROOT.joinpath(*parts))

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
    source = RUNTIME_PATH.read_text(encoding="utf-8")
    marker = "\ngarantir_variaveis_base()\n"
    if marker in source:
        source = source.split(marker, 1)[0]
    module_name = "prima_runtime_s6_zonas_orange_smoke"
    module = types.ModuleType(module_name)
    module.__file__ = str(RUNTIME_PATH)
    sys.modules[module_name] = module
    exec(compile(source, str(RUNTIME_PATH), "exec"), module.__dict__)
    return module


def escolher_imagens(input_dir: Path, max_images: int, seed: int) -> list[Path]:
    imagens = [
        path
        for path in input_dir.rglob("*")
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        and any(token in path.name.upper() for token in ("-CE-", "-CD-"))
    ]
    rng = random.Random(seed)
    rng.shuffle(imagens)
    return imagens[:max_images]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-images", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260623)
    parser.add_argument("--inputs", nargs="*", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    paths = args.inputs if args.inputs else escolher_imagens(args.input_dir, args.max_images, args.seed)
    runtime = load_runtime_module()
    rows: list[dict[str, object]] = []
    for idx, path in enumerate(paths, start=1):
        rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        frame_bgr = rgb[..., ::-1].copy()
        t0 = time.perf_counter()
        resultado = runtime.analisar_bgr_frame(path.name, frame_bgr)
        tempo_analise_ms = int(round((time.perf_counter() - t0) * 1000.0))
        overlay = Image.fromarray(resultado["frame_audit"][..., ::-1].astype(np.uint8), mode="RGB")
        overlay_path = overlay_dir / f"{path.stem}_s6_zonas_orange.jpg"
        overlay.save(overlay_path, quality=92)
        row = {
            "idx": idx,
            "arquivo": str(path),
            "overlay": str(overlay_path),
            "triagem_sigla": resultado.get("triagem_sigla", ""),
            "classe_num": resultado.get("classe_num", 0),
            "classe_texto": resultado.get("classe_texto", ""),
            "tempo_analise_ms": tempo_analise_ms,
            "gordura_total_int": resultado.get("gordura_total_int", 0),
        }
        for zona_idx in range(1, 8):
            row[f"z{zona_idx}_int"] = resultado.get(f"z{zona_idx}_int", 0)
        rows.append(row)
        print(f"[{idx}/{len(paths)}] {path.name} -> {overlay_path}")

    csv_path = output_dir / "smoke_runtime_s6_zonas_orange.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
