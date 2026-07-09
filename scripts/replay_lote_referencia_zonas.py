from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE_DIR = ROOT_DIR / "resultados/inspecao_20_random_cecd_2026-06-22"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "resultados/replay_inspecao_20_random_cecd_2026-06-22"
DEFAULT_PYTHON = Path("/Users/matheusknop/VISORA/.venv/bin/python")
ESTUDO_SCRIPT = ROOT_DIR / "scripts/estudar_zonas_dinamicas_carcaca.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reexecuta um lote de referencia de zonas dinamicas sem mudar a amostra nem o pipeline."
    )
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--top-diffs", type=int, default=8)
    parser.add_argument(
        "--refino-variant",
        choices=("atual", "anchor", "protecao", "sem_bloco"),
        default="anchor",
    )
    parser.add_argument("--anchor-ring", type=int, default=9)
    parser.add_argument("--skip-cv2-check", action="store_true")
    return parser.parse_args()


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def only_value(rows: list[dict[str, str]], column: str) -> str:
    values = {row[column] for row in rows}
    if len(values) != 1:
        raise SystemExit(f"Referencia tem valores diferentes em {column}: {sorted(values)}")
    return values.pop()


def check_cv2(python_exe: Path) -> None:
    result = subprocess.run(
        [str(python_exe), "-c", "import cv2; print(cv2.__version__)"],
        cwd=ROOT_DIR,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(
            "Python selecionado nao importa cv2. Use --python /Users/matheusknop/VISORA/.venv/bin/python "
            f"ou corrija o ambiente.\n{result.stderr.strip()}"
        )


def run_replay(args: argparse.Namespace, rows: list[dict[str, str]]) -> None:
    python_exe = args.python if args.python.exists() else Path(sys.executable)
    if not args.skip_cv2_check:
        check_cv2(python_exe)

    cmd = [
        str(python_exe),
        str(ESTUDO_SCRIPT),
        "--output-dir",
        str(args.output_dir),
        "--max-images",
        str(len(rows)),
        "--gordura-metodo",
        only_value(rows, "gordura_metodo"),
        "--gordura-refino",
        only_value(rows, "gordura_refino"),
        "--layout",
        only_value(rows, "layout"),
        "--coluna-side",
        only_value(rows, "coluna_side"),
        "--render-style",
        only_value(rows, "render_style"),
        "--contorno-refino",
        only_value(rows, "contorno_refino"),
        "--inputs",
    ]
    if only_value(rows, "auto_coluna_side") == "1":
        cmd.insert(-1, "--auto-coluna-side")
    cmd.extend(row["arquivo"] for row in rows)

    env = os.environ.copy()
    env["PRIMA_ZONAS_GORDURA_REFINO_VARIANT"] = args.refino_variant
    env["PRIMA_ZONAS_GORDURA_ANCHOR_RING"] = str(args.anchor_ring)
    result = subprocess.run(cmd, cwd=ROOT_DIR, text=True, check=False, env=env)
    if result.returncode != 0:
        raise SystemExit(f"Replay falhou com codigo {result.returncode}")


def overlay_path(base_dir: Path, arquivo: str, suffix: str) -> Path:
    stem = Path(arquivo).stem
    return base_dir / "overlays" / f"{stem}{suffix}"


def make_pair(left_path: Path, right_path: Path, left_label: str, right_label: str, output_path: Path) -> None:
    left = Image.open(left_path).convert("RGB")
    right = Image.open(right_path).convert("RGB")
    width = left.width + right.width
    height = max(left.height, right.height) + 38
    panel = Image.new("RGB", (width, height), (18, 18, 18))
    panel.paste(left, (0, 38))
    panel.paste(right, (left.width, 38))
    draw = ImageDraw.Draw(panel)
    draw.text((12, 12), left_label, fill=(245, 245, 245))
    draw.text((left.width + 12, 12), right_label, fill=(245, 245, 245))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(output_path, quality=95)


def compare_outputs(reference_dir: Path, output_dir: Path, top_diffs: int, refino_variant: str, anchor_ring: int) -> None:
    ref_rows = read_rows(reference_dir / "features_zonas_dinamicas.csv")
    new_rows = read_rows(output_dir / "features_zonas_dinamicas.csv")
    new_by_file = {row["arquivo"]: row for row in new_rows}

    comparison_rows: list[dict[str, str]] = []
    for ref in ref_rows:
        new = new_by_file.get(ref["arquivo"])
        if new is None:
            comparison_rows.append({"arquivo": ref["arquivo"], "status": "missing"})
            continue
        delta_gordura = float(new["gordura_pct"]) - float(ref["gordura_pct"])
        delta_carcaca = int(float(new["carcaca_px"])) - int(float(ref["carcaca_px"]))
        delta_gordura_px = int(float(new["gordura_px"])) - int(float(ref["gordura_px"]))
        comparison_rows.append(
            {
                "arquivo": ref["arquivo"],
                "status": "ok",
                "gordura_pct_ref": f"{float(ref['gordura_pct']):.4f}",
                "gordura_pct_replay": f"{float(new['gordura_pct']):.4f}",
                "delta_gordura_pct": f"{delta_gordura:.4f}",
                "delta_abs_gordura_pct": f"{abs(delta_gordura):.4f}",
                "carcaca_px_ref": ref["carcaca_px"],
                "carcaca_px_replay": new["carcaca_px"],
                "delta_carcaca_px": str(delta_carcaca),
                "gordura_px_ref": ref["gordura_px"],
                "gordura_px_replay": new["gordura_px"],
                "delta_gordura_px": str(delta_gordura_px),
            }
        )

    comparison_csv = output_dir / "comparacao_replay_vs_referencia.csv"
    with comparison_csv.open("w", encoding="utf-8", newline="") as fp:
        fieldnames = list(comparison_rows[0].keys()) if comparison_rows else ["arquivo"]
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(comparison_rows)

    ok_rows = [row for row in comparison_rows if row.get("status") == "ok"]
    sorted_rows = sorted(ok_rows, key=lambda row: float(row["delta_abs_gordura_pct"]), reverse=True)
    pair_dir = output_dir / "pairs_referencia_vs_replay"
    for idx, row in enumerate(sorted_rows[: max(1, top_diffs)], start=1):
        ref_overlay = overlay_path(reference_dir, row["arquivo"], "_zonas_dinamicas_gordura.jpg")
        replay_overlay = overlay_path(output_dir, row["arquivo"], "_zonas_dinamicas_gordura.jpg")
        if not ref_overlay.exists() or not replay_overlay.exists():
            continue
        make_pair(
            ref_overlay,
            replay_overlay,
            f"REF gordura={row['gordura_pct_ref']}%",
            f"REPLAY gordura={row['gordura_pct_replay']}% delta={row['delta_gordura_pct']}%",
            pair_dir / f"{idx:02d}_{Path(row['arquivo']).stem}.jpg",
        )

    abs_deltas = [float(row["delta_abs_gordura_pct"]) for row in ok_rows]
    readme = output_dir / "README_REPLAY.md"
    readme.write_text(
        "\n".join(
            [
                "# Replay do lote de referencia",
                "",
                f"- Referencia: `{reference_dir}`",
                f"- Saida: `{output_dir}`",
                f"- Imagens comparadas: `{len(ok_rows)}`",
                f"- Delta absoluto medio de gordura_pct: `{mean(abs_deltas) if abs_deltas else 0.0:.4f}`",
                f"- Maior delta absoluto de gordura_pct: `{max(abs_deltas) if abs_deltas else 0.0:.4f}`",
                f"- Variante do refino: `{refino_variant}`",
                f"- Anchor ring: `{anchor_ring}`",
                "",
                "Arquivos:",
                "- `features_zonas_dinamicas.csv`",
                "- `comparacao_replay_vs_referencia.csv`",
                "- `pairs_referencia_vs_replay/`",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    reference_csv = args.reference_dir / "features_zonas_dinamicas.csv"
    rows = read_rows(reference_csv)
    if not rows:
        raise SystemExit(f"Referencia vazia: {reference_csv}")
    run_replay(args, rows)
    compare_outputs(args.reference_dir, args.output_dir, args.top_diffs, args.refino_variant, args.anchor_ring)
    print(f"saida={args.output_dir}")
    print(f"comparacao={args.output_dir / 'comparacao_replay_vs_referencia.csv'}")
    print(f"pairs={args.output_dir / 'pairs_referencia_vs_replay'}")


if __name__ == "__main__":
    main()
