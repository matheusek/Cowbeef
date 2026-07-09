from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "rotulacao_manual_orientacao_15_2026-03-17" / "imagens"
OUTPUT_DIR = ROOT / "resultados_debug_carcaca_revisao_2026-03-24" / "espacos_cor_rotulacao_15"

THUMB_W = 210
THUMB_H = 300
CONTACT_COLS = 3


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def normalize_signed(channel: np.ndarray) -> np.ndarray:
    channel_f = channel.astype(np.float32)
    lo = float(channel_f.min())
    hi = float(channel_f.max())
    if hi <= lo + 1e-6:
        return np.zeros_like(channel, dtype=np.uint8)
    scaled = (channel_f - lo) / (hi - lo)
    return np.clip(np.round(scaled * 255.0), 0, 255).astype(np.uint8)


def image_from_channel(channel: np.ndarray, signed: bool = False) -> Image.Image:
    if signed:
        channel_u8 = normalize_signed(channel)
    else:
        channel_u8 = channel.astype(np.uint8)
    return Image.fromarray(channel_u8, mode="L").convert("RGB")


def tile_with_label(image: Image.Image, label: str) -> Image.Image:
    tile = Image.new("RGB", (THUMB_W, THUMB_H), (18, 18, 18))
    body = image.resize((THUMB_W, THUMB_H - 22))
    tile.paste(body, (0, 22))
    draw = ImageDraw.Draw(tile)
    draw.rectangle((0, 0, THUMB_W - 1, 21), fill=(0, 0, 0))
    draw.text((6, 4), label, fill=(245, 245, 245))
    return tile


def build_panel(path: Path) -> Image.Image:
    rgb = load_rgb(path)
    bgr = rgb[..., ::-1]
    ycbcr = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    panels = [
        ("RGB", Image.fromarray(rgb)),
        ("Y", image_from_channel(ycbcr[..., 0])),
        ("Cb", image_from_channel(ycbcr[..., 2])),
        ("Cr", image_from_channel(ycbcr[..., 1])),
        ("H", image_from_channel(hsv[..., 0])),
        ("S", image_from_channel(hsv[..., 1])),
        ("V", image_from_channel(hsv[..., 2])),
        ("L", image_from_channel(lab[..., 0])),
        ("a", image_from_channel(lab[..., 1], signed=True)),
        ("b", image_from_channel(lab[..., 2], signed=True)),
    ]

    cols = 2
    rows = math.ceil(len(panels) / cols)
    canvas = Image.new("RGB", (cols * THUMB_W, rows * THUMB_H), (12, 12, 12))
    for idx, (label, image) in enumerate(panels):
        tile = tile_with_label(image, label)
        x = (idx % cols) * THUMB_W
        y = (idx // cols) * THUMB_H
        canvas.paste(tile, (x, y))
    return canvas


def save_contact_sheet(items: list[tuple[str, Image.Image]], out_path: Path) -> None:
    rows = math.ceil(len(items) / CONTACT_COLS)
    sheet = Image.new("RGB", (CONTACT_COLS * THUMB_W, rows * THUMB_H), (15, 15, 15))
    for idx, (label, image) in enumerate(items):
        thumb = image.resize((THUMB_W, THUMB_H))
        draw = ImageDraw.Draw(thumb)
        draw.rectangle((0, 0, THUMB_W - 1, 21), fill=(0, 0, 0))
        draw.text((6, 4), label, fill=(245, 245, 245))
        x = (idx % CONTACT_COLS) * THUMB_W
        y = (idx // CONTACT_COLS) * THUMB_H
        sheet.paste(thumb, (x, y))
    sheet.save(out_path, quality=90)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    contact_items: list[tuple[str, Image.Image]] = []
    for path in sorted(INPUT_DIR.glob("*.jpg")):
        panel = build_panel(path)
        out_path = OUTPUT_DIR / f"{path.stem}__espacos_cor.png"
        panel.save(out_path)
        label = path.stem.split("_")[-1][:18]
        contact_items.append((label, panel))
    save_contact_sheet(contact_items, OUTPUT_DIR / "contato_espacos_cor.jpg")


if __name__ == "__main__":
    main()
