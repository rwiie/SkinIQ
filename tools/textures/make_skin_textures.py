"""Draw the four skin-type backgrounds for the React home page (original, procedural art).

    python tools/textures/make_skin_textures.py

Writes web/src/assets/skin-{oily,dry,combination,normal}.jpg: macro views of skin, made here from
numbers (no photos, no templates). Each is a height field lit from the top left:
- the skin's fine furrows: the edges of a random cell pattern (Voronoi), as shallow grooves;
- pores: small round pits;
- soft fractal noise for unevenness.
The types differ in how these are mixed and how glossy the surface is:
- oily: wide pores and a wet, glossy sheen;
- dry: deep, sharp furrows (small raised plates, like the start of flaking) and a matte surface;
- combination: oily and pore-dotted on the left, fading to dry and matte on the right;
- normal: fine, even furrows, few pores, a soft satin sheen.
The images are kept darkish so white text on top stays readable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

W, H = 1800, 600
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "web" / "src" / "assets"
Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
U = X / W


def noise(rng: np.random.Generator, scales=(60, 20, 6), weights=(1, 0.5, 0.25)) -> np.ndarray:
    out = np.zeros((H, W), np.float32)
    for s, w in zip(scales, weights):
        n = gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), s)
        out += w * n / (n.std() + 1e-6)
    return out


def furrows(rng: np.random.Generator, cell: float, width: float) -> tuple[np.ndarray, np.ndarray]:
    """(grooves, corners) of a random cell pattern (Voronoi), the skin's network of fine lines.

    grooves: 1 on a line, falling to 0 within `width` px; the cells between are softly domed.
    corners: where three cells meet, where pores sit in real skin.
    """
    n = int(W * H / cell ** 2)
    pts = rng.uniform([-cell, -cell], [W + cell, H + cell], (n, 2))
    warp = noise(rng, (160,), (1,)) * cell * 0.4
    q = np.stack([X.ravel() + warp.ravel(), Y.ravel() * 1.3], 1)
    d, _ = cKDTree(pts * [1, 1.3]).query(q, k=3, workers=-1)
    edge = (d[:, 1] - d[:, 0]).reshape(H, W)
    corner = (d[:, 2] - d[:, 0]).reshape(H, W)
    dome = (d[:, 0].reshape(H, W) / cell) ** 2
    grooves = np.exp(-(edge / width) ** 2) + 0.35 * dome
    corners = np.exp(-(corner / (width * 1.6)) ** 2)
    return grooves, corners


def pores(rng: np.random.Generator, count: int, radius: tuple[float, float], where=None) -> np.ndarray:
    """Depth of round pits (0 elsewhere). `where` (H x W, 0..1) sets where pores are likely."""
    out = np.zeros((H, W), np.float32)
    xs, ys = rng.uniform(0, W, count * 3), rng.uniform(0, H, count * 3)
    if where is not None:
        keep = rng.uniform(0, 1, xs.size) < where[ys.astype(int), xs.astype(int)]
        xs, ys = xs[keep], ys[keep]
    xs, ys = xs[:count], ys[:count]
    for x, y in zip(xs, ys):
        r = rng.uniform(*radius)
        x0, x1, y0, y1 = int(max(x - 3 * r, 0)), int(min(x + 3 * r, W)), int(max(y - 3 * r, 0)), int(min(y + 3 * r, H))
        if x1 <= x0 or y1 <= y0:
            continue
        dx, dy = X[y0:y1, x0:x1] - x, (Y[y0:y1, x0:x1] - y) * 1.15
        out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], np.exp(-(dx ** 2 + dy ** 2) / (2 * (r * 0.6) ** 2)))
    return out


def shade(height: np.ndarray, color, gloss: np.ndarray | float, shine: float, relief: float, rng) -> Image.Image:
    gy, gx = np.gradient(gaussian_filter(height, 0.8) * relief)
    nz = 1 / np.sqrt(1 + gx ** 2 + gy ** 2)
    nx, ny = -gx * nz, -gy * nz
    light = np.array([-0.45, -0.55, 0.7]); light /= np.linalg.norm(light)
    diffuse = np.clip(nx * light[0] + ny * light[1] + nz * light[2], 0, 1)
    half = light + np.array([0, 0, 1.0]); half /= np.linalg.norm(half)
    spec = np.clip(nx * half[0] + ny * half[1] + nz * half[2], 0, 1) ** shine
    # Uneven tone: faint blotches of redness and shade, as in real skin
    tone = 1 + 0.05 * noise(rng, (140, 40), (1, 0.4))
    red = 0.012 * np.clip(noise(rng, (90,), (1,)), 0, None)
    base = np.array(color, np.float32)[None, None, :] / 255
    # Light scatters inside skin, so its shadows stay warm: blue and green fall off faster than red
    lit = 0.62 + 0.5 * diffuse
    vig = 1 - 0.22 * (((X / W - 0.45) * 1.4) ** 2 + ((Y / H - 0.5) * 1.6) ** 2)
    lit = lit * vig * tone
    rgb = base * np.stack([lit ** 0.8, lit ** 1.05, lit ** 1.3], -1)
    rgb[..., 0] += red
    rgb[..., 1] -= red * 0.3
    rgb = rgb + (np.asarray(gloss)[..., None] if np.ndim(gloss) else gloss) * spec[..., None] * np.array([1, 0.97, 0.94])
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype("uint8"))


def grain(rng) -> np.ndarray:
    return noise(rng, (3, 1.2), (1, 0.6))


def oily(rng) -> Image.Image:
    g, c = furrows(rng, 34, 1.6)
    g2, _ = furrows(rng, 12, 0.9)
    open_pores = pores(rng, 2600, (1.8, 3.6))
    h = -0.8 * g - 0.25 * g2 - 1.4 * open_pores - 0.4 * c + 0.06 * grain(rng)
    # Wet patches of oil: broad, uneven shine
    wet = np.clip(noise(rng, (70, 25), (1, 0.5)) * 0.35 + 0.55, 0.15, 1)
    return shade(h, (205, 158, 128), 0.8 * wet, 22, 2.8, rng)


def dry(rng) -> Image.Image:
    g, _ = furrows(rng, 52, 2.2)
    g2, _ = furrows(rng, 16, 1.1)
    # Lifted edges of tiny flakes along the deeper lines
    flakes = np.clip(noise(rng, (2.5,), (1,)), 0, None) * gaussian_filter(g, 2) * 0.25
    h = -1.2 * g - 0.5 * g2 + flakes + 0.08 * grain(rng) - 0.3 * pores(rng, 400, (1.0, 1.8))
    return shade(h, (196, 150, 118), 0.04, 10, 4.2, rng)


def combination(rng) -> Image.Image:
    left = np.clip(1.3 - 1.7 * U, 0, 1)          # oily T-zone side
    g, c = furrows(rng, 32, 1.6)
    g2, _ = furrows(rng, 13, 1.0)
    open_pores = pores(rng, 2600, (2.0, 4.2), where=0.08 + 0.92 * left)
    h = -(0.8 + 0.4 * (1 - left)) * g - 0.35 * g2 - 1.5 * open_pores + 0.07 * grain(rng)
    return shade(h, (198, 146, 122), 0.05 + 0.45 * left, 24, 2.8, rng)


def normal(rng) -> Image.Image:
    g, c = furrows(rng, 26, 1.3)
    g2, _ = furrows(rng, 10, 0.8)
    h = -0.6 * g - 0.25 * g2 - 0.6 * pores(rng, 900, (1.0, 1.8)) - 0.2 * c + 0.05 * grain(rng)
    return shade(h, (208, 164, 134), 0.14, 18, 2.4, rng)


def main() -> None:
    for name, draw in [("oily", oily), ("dry", dry), ("combination", combination), ("normal", normal)]:
        im = draw(np.random.default_rng(7)).filter(ImageFilter.GaussianBlur(0.4))
        im.save(OUT / f"skin-{name}.jpg", quality=82, optimize=True, progressive=True)
        print(name, (OUT / f"skin-{name}.jpg").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
