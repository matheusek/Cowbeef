from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re

import pandas as pd


CLASS_MAP = {
    1: "Ausente",
    2: "Escassa",
    3: "Escassa Mais",
    4: "Mediana",
    5: "Uniforme",
    6: "Excessiva",
    7: "Não Identificada",
    8: "Sem Classificação",
}


@dataclass(frozen=True)
class ManualDay:
    day_tag: str
    root: Path


def class_from_folder(name: str) -> tuple[int, str]:
    m = re.match(r"^\s*(\d+)\s*-\s*(.+?)\s*$", name)
    if not m:
        raise ValueError(f"Classe inválida na pasta: {name}")
    return int(m.group(1)), m.group(2)


def collect_manual_rows(days: list[ManualDay]) -> pd.DataFrame:
    rows: list[dict] = []
    for day in days:
        for img in sorted(day.root.rglob("*.png")):
            rel = img.relative_to(day.root)
            top = rel.parts[0]
            cls_num, cls_text = class_from_folder(top)
            rows.append(
                {
                    "day_tag": day.day_tag,
                    "arquivo": img.name,
                    "path_manual": str(img.resolve()),
                    "classe_manual_num": cls_num,
                    "classe_manual_texto": cls_text,
                    "classe_manual_pasta": top,
                }
            )
    return pd.DataFrame(rows)


def build_old_runtime_rows(pred_path: Path) -> pd.DataFrame:
    pred = pd.read_csv(pred_path)
    keep_days = ["31-03 - OK", "01-04 - OK", "02-04 - OK"]
    pred = pred[pred["source_tag"].isin(keep_days)].copy()
    pred["algoritmo_fonte"] = "offline_rerun_runtime_atual"
    pred["algoritmo_versao_grupo"] = "runtime_atual_local"
    pred["match_arquivo"] = True
    pred["day_tag"] = pred["source_tag"]
    out = pd.DataFrame(
        {
            "day_tag": pred["day_tag"],
            "arquivo": pred["arquivo"],
            "path_manual": pred["path_real"],
            "classe_manual_num": pred["classe_manual_num"],
            "classe_manual_texto": pred["classe_manual_texto"],
            "classe_manual_pasta": pred["classe_manual_pasta"],
            "triagem_sigla": pred["triagem_sigla"],
            "triagem_int": pred["triagem_int"],
            "classe_pred_num": pred["classe_pred_num"],
            "classe_pred_texto": pred["classe_pred_texto"],
            "score_gordura": pred["score_gordura"],
            "gordura_total_int": pred["gordura_total_int"],
            "gordura_esquerda_int": pred["gordura_esquerda_int"],
            "gordura_direita_int": pred["gordura_direita_int"],
            "tempo_analise_ms": pred["tempo_analise_ms"],
            "algoritmo_fonte": pred["algoritmo_fonte"],
            "algoritmo_versao_grupo": pred["algoritmo_versao_grupo"],
            "match_arquivo": pred["match_arquivo"],
        }
    )
    out["classe_manual_num"] = pd.to_numeric(out["classe_manual_num"], errors="coerce").astype("Int64")
    out["classe_pred_num"] = pd.to_numeric(out["classe_pred_num"], errors="coerce").astype("Int64")
    out["classe_manual_texto"] = out["classe_manual_num"].map(CLASS_MAP).fillna(out["classe_manual_texto"])
    out["classe_pred_texto"] = out["classe_pred_num"].map(CLASS_MAP).fillna(out["classe_pred_texto"])
    return out


def build_new_runtime_rows(
    manual_days: list[ManualDay], csv_dir: Path, csv_days: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    manual = collect_manual_rows(manual_days)
    parts: list[pd.DataFrame] = []
    match_stats: list[dict] = []

    for day in csv_days:
        csv_name = f"2026-{day[3:5]}-{day[0:2]}-resultados.csv"
        csv_path = csv_dir / csv_name
        df = pd.read_csv(csv_path).copy()
        df["arquivo"] = df["arquivo_original"].astype(str)
        df["day_tag"] = f"{day} - OK"
        df["algoritmo_fonte"] = "csv_cvu300_operacional"
        df["algoritmo_versao_grupo"] = "deploy_cvu300_pos_2026-04-09"
        df["classe_pred_num"] = pd.to_numeric(df["classe_num"], errors="coerce")
        df["classe_pred_texto"] = df["classe_texto"]
        df["path_csv_original"] = df["caminho_original"]
        df = df[
            [
                "day_tag",
                "arquivo",
                "path_csv_original",
                "triagem_sigla",
                "triagem_int",
                "classe_pred_num",
                "classe_pred_texto",
                "score_gordura",
                "gordura_total_int",
                "gordura_esquerda_int",
                "gordura_direita_int",
                "tempo_analise_ms",
                "algoritmo_fonte",
                "algoritmo_versao_grupo",
            ]
        ].copy()

        mday = manual[manual["day_tag"] == f"{day} - OK"].copy()
        merged = mday.merge(df, on=["day_tag", "arquivo"], how="left", indicator=True)
        merged["match_arquivo"] = merged["_merge"].eq("both")
        merged["classe_manual_num"] = pd.to_numeric(merged["classe_manual_num"], errors="coerce").astype("Int64")
        merged["classe_pred_num"] = pd.to_numeric(merged["classe_pred_num"], errors="coerce").astype("Int64")
        merged["classe_manual_texto"] = merged["classe_manual_num"].map(CLASS_MAP).fillna(merged["classe_manual_texto"])
        merged["classe_pred_texto"] = merged["classe_pred_num"].map(CLASS_MAP).fillna(merged["classe_pred_texto"])
        parts.append(merged.drop(columns="_merge"))

        match_stats.append(
            {
                "day_tag": f"{day} - OK",
                "manual_total": int(len(mday)),
                "csv_total": int(len(df)),
                "match_total": int(merged["match_arquivo"].sum()),
                "manual_sem_match": int((~merged["match_arquivo"]).sum()),
            }
        )

    return pd.concat(parts, ignore_index=True), pd.DataFrame(match_stats)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        default="resultados/db_geral_frigorifico_runtime_2026-05-04",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    old_runtime = build_old_runtime_rows(
        Path("resultados/estudo_4dias_runtime_atual/predicoes.csv")
    )

    new_days = [
        ManualDay("21-04 - OK", Path("banco de dados/conferidos_abril_2026/21-04 - OK")),
        ManualDay("22-04 - OK", Path("banco de dados/conferidos_abril_2026/22-04 - OK")),
        ManualDay("25-04 - OK", Path("banco de dados/conferidos_abril_2026/25-04 - OK")),
        ManualDay("28-04 - OK", Path("banco de dados/conferidos_abril_2026/28-04 - OK")),
    ]
    new_runtime, match_stats = build_new_runtime_rows(
        new_days,
        Path("banco de dados/csv/pos_deploy_2026-04-10"),
        ["21-04", "22-04", "25-04", "28-04"],
    )

    full = pd.concat([old_runtime, new_runtime], ignore_index=True, sort=False)
    full["classe_pred_num"] = pd.to_numeric(full["classe_pred_num"], errors="coerce")
    full["classe_manual_num"] = pd.to_numeric(full["classe_manual_num"], errors="coerce")
    full["acerto_classe"] = full["classe_pred_num"].eq(full["classe_manual_num"])

    # unique manual catalog for the seven-day ground-truth set
    manual_7days = pd.concat(
        [
            full[["day_tag", "arquivo", "path_manual", "classe_manual_num", "classe_manual_texto", "classe_manual_pasta"]]
        ],
        ignore_index=True,
    ).drop_duplicates(["day_tag", "arquivo"])

    resumo_por_dia = (
        full.groupby(["day_tag", "algoritmo_fonte", "algoritmo_versao_grupo"], dropna=False)
        .agg(
            total=("arquivo", "size"),
            matches_csv=("match_arquivo", "sum"),
            acertos=("acerto_classe", "sum"),
            acc=("acerto_classe", "mean"),
        )
        .reset_index()
    )

    resumo_por_classe = (
        full.groupby(["classe_manual_num", "classe_manual_texto"], dropna=False)
        .agg(total=("arquivo", "size"), acertos=("acerto_classe", "sum"), acc=("acerto_classe", "mean"))
        .reset_index()
        .sort_values("classe_manual_num")
    )

    manual_7days.to_csv(out_dir / "catalogo_manual_7dias.csv", index=False)
    full.to_csv(out_dir / "db_geral_7dias_frigorifico_runtime.csv", index=False)
    resumo_por_dia.to_csv(out_dir / "resumo_por_dia.csv", index=False)
    resumo_por_classe.to_csv(out_dir / "resumo_por_classe.csv", index=False)
    match_stats.to_csv(out_dir / "match_stats_csv_conferidos_abril.csv", index=False)

    readme = out_dir / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# DB geral frigorifico x runtime",
                "",
                "Base consolidada em 2026-05-04.",
                "",
                "Conjunto manual unificado:",
                "- 31-03 - OK",
                "- 01-04 - OK",
                "- 02-04 - OK",
                "- 21-04 - OK",
                "- 22-04 - OK",
                "- 25-04 - OK",
                "- 28-04 - OK",
                "",
                "Procedencia do algoritmo:",
                "- 31-03 / 01-04 / 02-04: rerun offline com `runtime_atual_local`",
                "- 21-04 / 22-04 / 25-04 / 28-04: CSV operacional da CVU300 `deploy_cvu300_pos_2026-04-09`",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
