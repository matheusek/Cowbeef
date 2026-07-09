from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import importlib.util
from pathlib import Path
import random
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
            def __init__(self, *args, **kwargs):
                pass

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
    module_name = "prima_runtime_offline"
    module = types.ModuleType(module_name)
    sys.modules[module_name] = module
    module.__file__ = str(path)
    code = compile(source, str(path), "exec")
    exec(code, module.__dict__)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manual-root",
        default="banco de dados/02-04-avaliados/02-04 - OK/Direcionamento da Classificação",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/comparacao_runtime_manual_02_04",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="0 usa todas",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=0,
        help="0 usa todas as imagens de cada classe; aplica teto por classe manual",
    )
    parser.add_argument("--seed", type=int, default=20260413)
    parser.add_argument(
        "--somente-cecd",
        action="store_true",
        help="Mantém só arquivos com sufixo -CE/-CD",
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


def coletar_itens(manual_root: Path, somente_cecd: bool) -> list[dict]:
    itens: list[dict] = []
    for pasta in sorted(x for x in manual_root.iterdir() if x.is_dir()):
        classe = CLASS_MAP.get(pasta.name)
        if classe is None:
            continue
        classe_num, classe_texto = classe
        for path in sorted(pasta.iterdir()):
            if not path.is_file() or path.suffix.lower() != ".png":
                continue
            sigla_nome = inferir_sigla_nome(path.name)
            if somente_cecd and sigla_nome not in {"CE", "CD"}:
                continue
            itens.append(
                {
                    "path": path,
                    "arquivo": path.name,
                    "classe_manual_num": classe_num,
                    "classe_manual_texto": classe_texto,
                    "classe_manual_pasta": pasta.name,
                    "sigla_nome": sigla_nome,
                }
            )
    return itens


def amostrar(itens: list[dict], limit: int, seed: int) -> list[dict]:
    if limit <= 0 or limit >= len(itens):
        return itens
    rng = random.Random(seed)
    por_classe: dict[int, list[dict]] = defaultdict(list)
    for item in itens:
        por_classe[item["classe_manual_num"]].append(item)
    escolhidos: list[dict] = []
    classes = sorted(por_classe)
    while len(escolhidos) < limit:
        mudou = False
        for classe in classes:
            bucket = por_classe[classe]
            if not bucket:
                continue
            idx = rng.randrange(len(bucket))
            escolhidos.append(bucket.pop(idx))
            mudou = True
            if len(escolhidos) >= limit:
                break
        if not mudou:
            break
    return sorted(escolhidos, key=lambda x: x["arquivo"])


def limitar_por_classe(itens: list[dict], samples_per_class: int, seed: int) -> list[dict]:
    if samples_per_class <= 0:
        return itens
    rng = random.Random(seed)
    por_classe: dict[int, list[dict]] = defaultdict(list)
    for item in itens:
        por_classe[item["classe_manual_num"]].append(item)
    out: list[dict] = []
    for classe_num in sorted(por_classe):
        bucket = por_classe[classe_num][:]
        rng.shuffle(bucket)
        out.extend(sorted(bucket[: min(samples_per_class, len(bucket))], key=lambda x: x["arquivo"]))
    return out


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
    output_dir.mkdir(parents=True, exist_ok=True)

    itens = coletar_itens(manual_root, args.somente_cecd)
    itens = limitar_por_classe(itens, args.samples_per_class, args.seed)
    itens = amostrar(itens, args.limit, args.seed)

    rows: list[dict] = []
    confusao: dict[int, Counter] = defaultdict(Counter)
    triagem_vs_manual: dict[str, Counter] = defaultdict(Counter)
    tempos_ms: list[float] = []

    total = len(itens)
    t0_all = time.perf_counter()
    for idx, item in enumerate(itens, start=1):
        rgb = np.asarray(Image.open(item["path"]).convert("RGB"), dtype=np.uint8)
        frame_bgr = rgb[..., ::-1].copy()
        t0 = time.perf_counter()
        resultado = runtime.analisar_bgr_frame(item["arquivo"], frame_bgr)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        tempos_ms.append(dt_ms)

        classe_pred_num = int(resultado.get("classe_num", 0))
        classe_pred_texto = str(resultado.get("classe_texto", ""))
        triagem_sigla = str(resultado.get("triagem_sigla", ""))

        rows.append(
            {
                "arquivo": item["arquivo"],
                "caminho": str(item["path"].resolve()),
                "sigla_nome": item["sigla_nome"],
                "classe_manual_num": item["classe_manual_num"],
                "classe_manual_texto": item["classe_manual_texto"],
                "classe_pred_num": classe_pred_num,
                "classe_pred_texto": classe_pred_texto,
                "triagem_sigla": triagem_sigla,
                "triagem_int": int(resultado.get("triagem_int", 0)),
                "orientacao_int": int(resultado.get("orientacao_int", 0)),
                "gordura_total_int": int(resultado.get("gordura_total_int", 0)),
                "gordura_esquerda_int": int(resultado.get("gordura_esquerda_int", 0)),
                "gordura_direita_int": int(resultado.get("gordura_direita_int", 0)),
                "score_gordura": float(resultado.get("score_gordura", 0.0)),
                "tempo_analise_ms": round(dt_ms, 2),
                "acertou_classe": int(classe_pred_num == item["classe_manual_num"]),
            }
        )
        confusao[item["classe_manual_num"]][classe_pred_num] += 1
        triagem_vs_manual[triagem_sigla][item["classe_manual_num"]] += 1

        if idx % 100 == 0 or idx == total:
            print(
                f"[{idx}/{total}] {item['arquivo']} -> manual={item['classe_manual_num']} "
                f"pred={classe_pred_num} triagem={triagem_sigla} tempo={dt_ms:.1f}ms"
            )

    total_ms = (time.perf_counter() - t0_all) * 1000.0

    headers = [
        "arquivo",
        "caminho",
        "sigla_nome",
        "classe_manual_num",
        "classe_manual_texto",
        "classe_pred_num",
        "classe_pred_texto",
        "triagem_sigla",
        "triagem_int",
        "orientacao_int",
        "gordura_total_int",
        "gordura_esquerda_int",
        "gordura_direita_int",
        "score_gordura",
        "tempo_analise_ms",
        "acertou_classe",
    ]
    salvar_csv_rows(output_dir / "comparacao_por_imagem.csv", headers, rows)

    classes_presentes = sorted({r["classe_manual_num"] for r in rows} | {r["classe_pred_num"] for r in rows})
    conf_rows: list[dict] = []
    for manual in classes_presentes:
        row = {"classe_manual_num": manual}
        for pred in classes_presentes:
            row[f"pred_{pred}"] = confusao[manual][pred]
        conf_rows.append(row)
    salvar_csv_rows(
        output_dir / "matriz_confusao.csv",
        ["classe_manual_num", *[f"pred_{x}" for x in classes_presentes]],
        conf_rows,
    )

    tri_rows: list[dict] = []
    for tri in sorted(triagem_vs_manual):
        row = {"triagem_sigla": tri}
        for manual in classes_presentes:
            row[f"manual_{manual}"] = triagem_vs_manual[tri][manual]
        tri_rows.append(row)
    salvar_csv_rows(
        output_dir / "triagem_vs_manual.csv",
        ["triagem_sigla", *[f"manual_{x}" for x in classes_presentes]],
        tri_rows,
    )

    acertos = sum(int(r["acertou_classe"]) for r in rows)
    acc = (acertos / len(rows)) if rows else 0.0
    tempo_medio = float(np.mean(tempos_ms)) if tempos_ms else 0.0
    tempo_p95 = float(np.percentile(tempos_ms, 95)) if tempos_ms else 0.0
    tempo_max = float(np.max(tempos_ms)) if tempos_ms else 0.0

    with (output_dir / "README.md").open("w", encoding="utf-8") as fp:
        fp.write("# Comparacao Runtime x Base Manual 02-04\n\n")
        fp.write(f"- Total de imagens processadas: `{len(rows)}`\n")
        fp.write(f"- Acuracia bruta de classe: `{acc*100:.2f}%`\n")
        fp.write(f"- Tempo medio por imagem: `{tempo_medio:.2f} ms`\n")
        fp.write(f"- Tempo p95 por imagem: `{tempo_p95:.2f} ms`\n")
        fp.write(f"- Tempo maximo por imagem: `{tempo_max:.2f} ms`\n")
        fp.write(f"- Tempo total do lote: `{total_ms/1000.0:.2f} s`\n\n")
        fp.write("## Distribuicao manual processada\n")
        cont_manual = Counter(r["classe_manual_num"] for r in rows)
        for classe in sorted(cont_manual):
            fp.write(f"- Classe {classe}: {cont_manual[classe]}\n")
        fp.write("\n## Distribuicao predita\n")
        cont_pred = Counter(r["classe_pred_num"] for r in rows)
        for classe in sorted(cont_pred):
            fp.write(f"- Classe {classe}: {cont_pred[classe]}\n")
        fp.write("\n## Distribuicao de triagem\n")
        cont_tri = Counter(r["triagem_sigla"] for r in rows)
        for tri in sorted(cont_tri):
            fp.write(f"- {tri}: {cont_tri[tri]}\n")


if __name__ == "__main__":
    main()
