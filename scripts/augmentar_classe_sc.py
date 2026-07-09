from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


SC_DIR = Path("banco de dados/Separação de Carcaças - CE_CD_CV_SC/Carcaça SC")
VALID_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class AugRecipe:
    name: str
    brightness: float = 1.0
    contrast: float = 1.0
    color: float = 1.0
    gamma: float = 1.0
    shift_x: int = 0
    shift_y: int = 0
    blur_radius: float = 0.0
    noise_sigma: float = 0.0
    flip_x: bool = False


RECIPES: tuple[AugRecipe, ...] = (
    AugRecipe("bright_up", brightness=1.10, contrast=1.04),
    AugRecipe("bright_down", brightness=0.90, contrast=0.98),
    AugRecipe("contrast_up", brightness=1.02, contrast=1.12),
    AugRecipe("contrast_down", brightness=0.98, contrast=0.90),
    AugRecipe("gamma_up", gamma=1.12, brightness=1.02),
    AugRecipe("gamma_down", gamma=0.90, brightness=0.98),
    AugRecipe("warm_soft", brightness=1.03, color=1.08),
    AugRecipe("desat_soft", brightness=0.99, color=0.88),
    AugRecipe("shift_left", shift_x=-8),
    AugRecipe("shift_right", shift_x=8),
    AugRecipe("shift_up", shift_y=-12),
    AugRecipe("shift_down", shift_y=12),
    AugRecipe("blur_soft", blur_radius=0.8, brightness=1.01),
    AugRecipe("noise_soft", noise_sigma=2.5),
    AugRecipe("noise_contrast", noise_sigma=3.5, contrast=1.06),
    AugRecipe("flip_bright", flip_x=True, brightness=1.06, contrast=1.03),
)


def border_fill_color(rgb: np.ndarray) -> tuple[int, int, int]:
    top = rgb[:6, :, :]
    bottom = rgb[-6:, :, :]
    left = rgb[:, :6, :]
    right = rgb[:, -6:, :]
    border = np.concatenate(
        [
            top.reshape(-1, 3),
            bottom.reshape(-1, 3),
            left.reshape(-1, 3),
            right.reshape(-1, 3),
        ],
        axis=0,
    )
    return tuple(int(round(x)) for x in np.median(border, axis=0))


def apply_gamma(rgb: np.ndarray, gamma: float) -> np.ndarray:
    if abs(gamma - 1.0) < 1e-6:
        return rgb
    norm = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    corrected = np.power(norm, gamma)
    return np.clip(corrected * 255.0, 0.0, 255.0).astype(np.uint8)


def apply_noise(rgb: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    if sigma <= 0.0:
        return rgb
    rng = np.random.default_rng(seed)
    noisy = rgb.astype(np.float32) + rng.normal(0.0, sigma, size=rgb.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 255.0).astype(np.uint8)


def apply_shift(image: Image.Image, shift_x: int, shift_y: int) -> Image.Image:
    if shift_x == 0 and shift_y == 0:
        return image
    fill = border_fill_color(np.asarray(image, dtype=np.uint8))
    return image.transform(
        image.size,
        Image.AFFINE,
        (1, 0, shift_x, 0, 1, shift_y),
        resample=Image.Resampling.BICUBIC,
        fillcolor=fill,
    )


def augment_image(path: Path, recipe: AugRecipe, recipe_idx: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    if recipe.flip_x:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    image = apply_shift(image, recipe.shift_x, recipe.shift_y)
    image = ImageEnhance.Brightness(image).enhance(recipe.brightness)
    image = ImageEnhance.Contrast(image).enhance(recipe.contrast)
    image = ImageEnhance.Color(image).enhance(recipe.color)
    rgb = np.asarray(image, dtype=np.uint8)
    rgb = apply_gamma(rgb, recipe.gamma)
    rgb = apply_noise(rgb, recipe.noise_sigma, seed=(abs(hash((path.name, recipe_idx, recipe.name))) % (2**32)))
    image = Image.fromarray(rgb, mode="RGB")
    if recipe.blur_radius > 0.0:
        image = image.filter(ImageFilter.GaussianBlur(radius=recipe.blur_radius))
    return image


def main() -> None:
    if not SC_DIR.exists():
        raise FileNotFoundError(f"Pasta nao encontrada: {SC_DIR}")

    originals = sorted(
        p
        for p in SC_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() in VALID_SUFFIXES
        and "_AUG_SC_" not in p.name
    )
    generated = 0
    skipped = 0

    for path in originals:
        for idx, recipe in enumerate(RECIPES, start=1):
            out_name = f"{path.stem}_AUG_SC_{idx:02d}.png"
            out_path = SC_DIR / out_name
            if out_path.exists():
                skipped += 1
                continue
            aug = augment_image(path, recipe, idx)
            aug.save(out_path, format="PNG", compress_level=3)
            generated += 1

    total_images = len([p for p in SC_DIR.iterdir() if p.is_file() and p.suffix.lower() in VALID_SUFFIXES])
    print(f"originais={len(originals)}")
    print(f"geradas={generated}")
    print(f"puladas={skipped}")
    print(f"total_classe_sc={total_images}")


if __name__ == "__main__":
    main()
