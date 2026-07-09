from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import testar_percentual_gordura as offline


CLASS_MAP = {
    "01- Ausente": (1, "Ausente"),
    "02- Escassa": (2, "Escassa"),
    "03- Escassa Mais": (3, "Escassa Mais"),
    "04- Mediana": (4, "Mediana"),
    "05- Uniforme": (5, "Uniforme"),
    "06- Excessiva": (6, "Excessiva"),
    "07- Não Identificada": (7, "Nao Identificada"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manual-root",
        default="banco de dados/02-04-avaliados/02-04 - OK/Direcionamento da Classificação",
        help="Pasta raiz da base manual organizada por classe",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados/comparacao_manual_02_04",
        help="Pasta de saída para relatórios",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limita a quantidade total de imagens; 0 usa todas",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260413,
        help="Seed para amostragem quando --limit > 0",
    )
    parser.add_argument(
        "--somente-cecd",
        action="store_true",
        help="Mantém só imagens com sufixo -CE/-CD no nome",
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


def salvar_csv_rows(path: Path, headers: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    manual_root = Path(args.manual_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    itens = coletar_itens(manual_root, args.somente_cecd)
    itens = amostrar(itens, args.limit, args.seed)

    rows: list[dict] = []
    confusao: dict[int, Counter] = defaultdict(Counter)
    orient_vs_manual: dict[str, Counter] = defaultdict(Counter)
    tempos_ms: list[float] = []

    total = len(itens)
    t0_all = time.perf_counter()
    for idx, item in enumerate(itens, start=1):
        rgb_uint8 = np.asarray(Image.open(item["path"]).convert("RGB"), dtype=np.uint8)
        t0 = time.perf_counter()
        resultado = offline.analisar_rgb_numpy(item["arquivo"], rgb_uint8)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        tempos_ms.append(dt_ms)

        classe_pred_num = int(resultado["classe_num"])
        classe_pred_texto = str(resultado["classe_texto"])
        orientacao_sigla = str(resultado["orientacao_sigla"])

        rows.append(
            {
                "arquivo": item["arquivo"],
                "caminho": str(item["path"].resolve()),
                "sigla_nome": item["sigla_nome"],
                "classe_manual_num": item["classe_manual_num"],
                "classe_manual_texto": item["classe_manual_texto"],
                "classe_pred_num": classe_pred_num,
                "classe_pred_texto": classe_pred_texto,
                "orientacao_pred_sigla": orientacao_sigla,
                "gordura_total_int": int(resultado["gordura_total_int"]),
                "gordura_esquerda_int": int(resultado["gordura_esquerda_int"]),
                "gordura_direita_int": int(resultado["gordura_direita_int"]),
                "score_gordura": float(resultado["score_gordura"]),
                "tempo_analise_ms": round(dt_ms, 2),
                "acertou_classe": int(classe_pred_num == item["classe_manual_num"]),
            }
        )
        confusao[item["classe_manual_num"]][classe_pred_num] += 1
        orient_vs_manual[orientacao_sigla][item["classe_manual_num"]] += 1

        if idx % 100 == 0 or idx == total:
            print(f"[{idx}/{total}] {item['arquivo']} -> manual={item['classe_manual_num']} pred={classe_pred_num} tempo={dt_ms:.1f}ms")

    total_ms = (time.perf_counter() - t0_all) * 1000.0

    headers = [
        "arquivo",
        "caminho",
        "sigla_nome",
        "classe_manual_num",
        "classe_manual_texto",
        "classe_pred_num",
        "classe_pred_texto",
        "orientacao_pred_sigla",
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

    orient_rows: list[dict] = []
    for ori in sorted(orient_vs_manual):
        row = {"orientacao_pred_sigla": ori}
        for manual in classes_presentes:
            row[f"manual_{manual}"] = orient_vs_manual[ori][manual]
        orient_rows.append(row)
    salvar_csv_rows(
        output_dir / "orientacao_vs_manual.csv",
        ["orientacao_pred_sigla", *[f"manual_{x}" for x in classes_presentes]],
        orient_rows,
    )

    acertos = sum(int(r["acertou_classe"]) for r in rows)
    acc = (acertos / len(rows)) if rows else 0.0
    tempo_medio = float(np.mean(tempos_ms)) if tempos_ms else 0.0
    tempo_p95 = float(np.percentile(tempos_ms, 95)) if tempos_ms else 0.0
    tempo_max = float(np.max(tempos_ms)) if tempos_ms else 0.0

    with (output_dir / "README.md").open("w", encoding="utf-8") as fp:
        fp.write("# Comparacao Base Manual 02-04\n\n")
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


if __name__ == "__main__":
    main()
