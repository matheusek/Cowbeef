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
    module_name = "prima_runtime_batch_manual"
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manual-root",
        action="append",
        dest="manual_roots",
        default=None,
        help="Pode ser informado múltiplas vezes para combinar dias/bases distintas",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/runtime_base_manual_02_04_lote",
    )
    parser.add_argument(
        "--selection-csv",
        default="",
        help="Usa uma selecao precomputada de imagens em vez de coletar direto dos manual-roots",
    )
    parser.add_argument(
        "--selection-output-csv",
        default="",
        help="Salva a selecao sorteada em CSV antes do processamento",
    )
    parser.add_argument(
        "--selection-only",
        action="store_true",
        help="Apenas sorteia/salva a selecao e encerra, sem rodar a runtime",
    )
    parser.add_argument(
        "--no-save-images",
        action="store_true",
        help="Nao salva originais/audits/mascaras; gera apenas resultado_lote.csv",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=0,
        help="0 usa todas; com multiplos manual-roots, o limite vale por classe em cada base",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="0 sem limite global",
    )
    parser.add_argument("--seed", type=int, default=20260413)
    parser.add_argument(
        "--somente-cecd",
        action="store_true",
        help="Mantém só imagens com sufixo -CE/-CD",
    )
    args = parser.parse_args()
    if not args.manual_roots:
        args.manual_roots = ["banco de dados/02-04-avaliados/02-04 - OK/Direcionamento da Classificação"]
    return args


def inferir_sigla_nome(nome: str) -> str:
    if nome.endswith("-CE.png"):
        return "CE"
    if nome.endswith("-CD.png"):
        return "CD"
    if nome.endswith("-CV.png"):
        return "CV"
    return "OUTRO"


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


def inferir_source_tag(manual_root: Path) -> str:
    if manual_root.name == "Direcionamento da Classificação" and manual_root.parent.name:
        return manual_root.parent.name
    partes = [parte for parte in manual_root.parts if parte not in {"", "."}]
    if partes:
        return partes[-1]
    return manual_root.name


def coletar_itens(manual_roots: list[Path], somente_cecd: bool) -> list[dict]:
    itens: list[dict] = []
    vistos_path: set[str] = set()
    vistos_logicos: set[tuple[str, str, str]] = set()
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
                path_real = str(path.resolve())
                logical_key = (source_tag, pasta.name, path.name)
                if path_real in vistos_path or logical_key in vistos_logicos:
                    continue
                vistos_path.add(path_real)
                vistos_logicos.add(logical_key)
                sigla_nome = inferir_sigla_nome(path.name)
                if somente_cecd and sigla_nome not in {"CE", "CD"}:
                    continue
                itens.append(
                    {
                        "path": path,
                        "path_real": path_real,
                        "arquivo": path.name,
                        "source_tag": source_tag,
                        "source_root": str(manual_root.resolve()),
                        "classe_manual_pasta": pasta.name,
                        "classe_manual_num": classe_num,
                        "classe_manual_texto": classe_texto,
                        "sigla_nome": sigla_nome,
                    }
                )
    return itens


def selecionar_itens(itens: list[dict], samples_per_class: int, limit: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    if samples_per_class > 0:
        por_classe: dict[tuple[str, int], list[dict]] = defaultdict(list)
        for item in itens:
            chave = (item["source_tag"], item["classe_manual_num"])
            por_classe[chave].append(item)
        escolhidos: list[dict] = []
        for chave in sorted(por_classe):
            bucket = por_classe[chave][:]
            rng.shuffle(bucket)
            escolhidos.extend(bucket[: min(samples_per_class, len(bucket))])
        itens = sorted(escolhidos, key=lambda x: (x["source_tag"], x["arquivo"]))
    if limit > 0 and limit < len(itens):
        itens = sorted(rng.sample(itens, limit), key=lambda x: (x["source_tag"], x["arquivo"]))
    return itens


def bgr_to_pil(frame_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(frame_bgr[..., ::-1].astype(np.uint8), mode="RGB")


def bool_mask_to_pil(mask: np.ndarray) -> Image.Image:
    arr = np.where(mask, 255, 0).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def salvar_csv_rows(path: Path, headers: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def carregar_processados(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    with csv_path.open("r", newline="", encoding="utf-8") as fp:
        processados: set[str] = set()
        for row in csv.DictReader(fp):
            caminho = row.get("caminho")
            if caminho:
                processados.add(str(Path(caminho).resolve()))
                continue
            arquivo = row.get("arquivo")
            if arquivo:
                processados.add(arquivo)
        return processados


def append_csv_row(path: Path, headers: list[str], row: dict) -> None:
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def save_selection_csv(path: Path, itens: list[dict]) -> None:
    headers = [
        "path",
        "path_real",
        "arquivo",
        "source_tag",
        "source_root",
        "classe_manual_pasta",
        "classe_manual_num",
        "classe_manual_texto",
        "sigla_nome",
    ]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        for item in itens:
            writer.writerow(
                {
                    "path": str(item["path"]),
                    "path_real": item["path_real"],
                    "arquivo": item["arquivo"],
                    "source_tag": item["source_tag"],
                    "source_root": item["source_root"],
                    "classe_manual_pasta": item["classe_manual_pasta"],
                    "classe_manual_num": item["classe_manual_num"],
                    "classe_manual_texto": item["classe_manual_texto"],
                    "sigla_nome": item["sigla_nome"],
                }
            )


def load_selection_csv(path: Path) -> list[dict]:
    itens: list[dict] = []
    with path.open("r", newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            itens.append(
                {
                    "path": Path(row["path"]),
                    "path_real": row.get("path_real") or str(Path(row["path"]).resolve()),
                    "arquivo": row["arquivo"],
                    "source_tag": row.get("source_tag", ""),
                    "source_root": row.get("source_root", ""),
                    "classe_manual_pasta": row["classe_manual_pasta"],
                    "classe_manual_num": int(row["classe_manual_num"]),
                    "classe_manual_texto": row["classe_manual_texto"],
                    "sigla_nome": row["sigla_nome"],
                }
            )
    return itens


def main() -> None:
    args = parse_args()
    manual_roots = [Path(path) for path in args.manual_roots]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.selection_csv:
        itens = load_selection_csv(Path(args.selection_csv))
    else:
        itens = coletar_itens(manual_roots, args.somente_cecd)
        itens = selecionar_itens(itens, args.samples_per_class, args.limit, args.seed)

    if args.selection_output_csv:
        selection_output = Path(args.selection_output_csv)
        selection_output.parent.mkdir(parents=True, exist_ok=True)
        save_selection_csv(selection_output, itens)

    if args.selection_only:
        print(f"Selecao salva com {len(itens)} imagens.")
        return

    runtime = load_runtime_module()
    orig_root = output_dir / "originais"
    audit_root = output_dir / "audits_runtime"
    carc_root = output_dir / "mascaras_carcaca"
    gord_root = output_dir / "mascaras_gordura"
    save_images = not args.no_save_images
    if save_images:
        for base in (orig_root, audit_root, carc_root, gord_root):
            base.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "resultado_lote.csv"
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
        "carcaca_px",
        "gordura_px",
        "gordura_pct",
        "tempo_analise_ms",
        "arquivo_audit",
        "arquivo_mascara_carcaca",
        "arquivo_mascara_gordura",
    ]
    processados = carregar_processados(csv_path)
    itens = [item for item in itens if item["path_real"] not in processados and item["arquivo"] not in processados]

    rows: list[dict] = []
    tempos_ms: list[float] = []

    total = len(itens)
    for idx, item in enumerate(itens, start=1):
        rgb_uint8 = np.asarray(Image.open(item["path"]).convert("RGB"), dtype=np.uint8)
        frame_bgr = rgb_uint8[..., ::-1].copy()
        classe_dir = slug_classe(item["classe_manual_pasta"])

        if save_images:
            for base in (orig_root, audit_root, carc_root, gord_root):
                (base / classe_dir).mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        resultado = runtime.analisar_bgr_frame(item["arquivo"], frame_bgr)
        tempo_ms = (time.perf_counter() - t0) * 1000.0
        tempos_ms.append(tempo_ms)

        triagem_sigla = str(resultado.get("triagem_sigla", ""))
        classe_pred_num = int(resultado.get("classe_num", 0))
        classe_pred_texto = str(resultado.get("classe_texto", ""))

        carcaca = np.zeros(rgb_uint8.shape[:2], dtype=bool)
        gordura = np.zeros(rgb_uint8.shape[:2], dtype=bool)
        carcaca_px = 0
        gordura_px = 0
        gordura_pct = 0.0

        if triagem_sigla in {"CE", "CD"}:
            rgb = rgb_uint8.astype(np.float32)
            ycbcr = np.asarray(Image.fromarray(rgb_uint8, mode="RGB").convert("YCbCr"), dtype=np.float32)
            y, cb, cr = [ycbcr[..., i] for i in range(3)]
            carcaca = runtime.segmentar_carcaca(rgb, y, cb, cr)
            gordura = runtime.segmentar_gordura(rgb, y, cb, cr, carcaca)
            carcaca_px = int(carcaca.sum())
            gordura_px = int(gordura.sum())
            gordura_pct = (gordura_px / carcaca_px) * 100.0 if carcaca_px else 0.0

        nome_stem = f"{slug_classe(item['source_tag'])}__{item['path'].stem}"
        arquivo_audit = f"{nome_stem}__audit_runtime.png"
        arquivo_carc = f"{nome_stem}__mascara_carcaca.png"
        arquivo_gord = f"{nome_stem}__mascara_gordura.png"

        arquivo_original = f"{nome_stem}{item['path'].suffix.lower()}"
        if save_images:
            Image.fromarray(rgb_uint8, mode="RGB").save(orig_root / classe_dir / arquivo_original)
            bgr_to_pil(resultado["frame_audit"]).save(audit_root / classe_dir / arquivo_audit)
            bool_mask_to_pil(carcaca).save(carc_root / classe_dir / arquivo_carc)
            bool_mask_to_pil(gordura).save(gord_root / classe_dir / arquivo_gord)

        row = {
            "arquivo": item["arquivo"],
            "caminho": item["path_real"],
            "source_tag": item["source_tag"],
            "source_root": item["source_root"],
            "classe_manual_pasta": item["classe_manual_pasta"],
            "classe_manual_num": item["classe_manual_num"],
            "classe_manual_texto": item["classe_manual_texto"],
            "sigla_nome": item["sigla_nome"],
            "triagem_sigla": triagem_sigla,
            "triagem_int": int(resultado.get("triagem_int", 0)),
            "classe_pred_num": classe_pred_num,
            "classe_pred_texto": classe_pred_texto,
            "score_gordura": round(float(resultado.get("score_gordura", 0.0)), 2),
            "gordura_total_int": int(resultado.get("gordura_total_int", 0)),
            "gordura_esquerda_int": int(resultado.get("gordura_esquerda_int", 0)),
            "gordura_direita_int": int(resultado.get("gordura_direita_int", 0)),
            "carcaca_px": carcaca_px,
            "gordura_px": gordura_px,
            "gordura_pct": round(gordura_pct, 2),
            "tempo_analise_ms": round(tempo_ms, 2),
            "arquivo_audit": arquivo_audit,
            "arquivo_mascara_carcaca": arquivo_carc,
            "arquivo_mascara_gordura": arquivo_gord,
        }
        rows.append(row)
        append_csv_row(csv_path, headers, row)

        if idx % 50 == 0 or idx == total:
            print(
                f"[{idx}/{total}] {item['arquivo']} manual={item['classe_manual_num']} "
                f"triagem={triagem_sigla} classe={classe_pred_num} tempo={tempo_ms:.1f}ms"
            )

    tempo_medio = float(np.mean(tempos_ms)) if tempos_ms else 0.0
    tempo_p95 = float(np.percentile(tempos_ms, 95)) if tempos_ms else 0.0
    tempo_max = float(np.max(tempos_ms)) if tempos_ms else 0.0
    with (output_dir / "README.md").open("w", encoding="utf-8") as fp:
        fp.write("# Lote Runtime x Base Manual 02-04\n\n")
        fp.write("- Bases de origem:\n")
        for manual_root in manual_roots:
            fp.write(f"  - `{manual_root}`\n")
        fp.write(f"- Total de imagens novas nesta execucao: `{len(rows)}`\n")
        fp.write(f"- Total ja presente no CSV: `{len(carregar_processados(csv_path))}`\n")
        fp.write(f"- Tempo medio: `{tempo_medio:.2f} ms`\n")
        fp.write(f"- Tempo p95: `{tempo_p95:.2f} ms`\n")
        fp.write(f"- Tempo maximo: `{tempo_max:.2f} ms`\n")
        fp.write(f"- Salvar imagens: `{'nao' if args.no_save_images else 'sim'}`\n")
        if not args.no_save_images:
            fp.write("- Pastas geradas:\n")
            fp.write("  - originais/\n")
            fp.write("  - audits_runtime/\n")
            fp.write("  - mascaras_carcaca/\n")
            fp.write("  - mascaras_gordura/\n")
        fp.write("  - resultado_lote.csv\n")


if __name__ == "__main__":
    main()
