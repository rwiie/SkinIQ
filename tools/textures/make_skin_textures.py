"""Draw the four skin-type backgrounds for the React home page (original, procedural art).

    python tools/textures/make_skin_textures.py

Writes web/src/assets/skin-{normal,oily,dry,combination}.jpg. Each texture is an SVG made here
(no photos, no templates), rendered with Playwright's Chromium, then softened so ink text on top
stays readable:
- normal: smooth satin, evenly lit (balanced skin);
- oily: glossy beads of oil on a warm surface (shine);
- dry: fine cracks like parched clay (tightness, flaking);
- combination: the oily texture fading into the dry one across the frame.
"""

from __future__ import annotations

import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from scipy.spatial import Voronoi

W, H = 1600, 760
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "web" / "src" / "assets"
SHOOT = """
const { chromium } = require('playwright');
(async () => { const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: %d, height: %d } });
  await p.goto('file://' + process.argv[2]); await p.waitForTimeout(300);
  await p.screenshot({ path: process.argv[3], type: 'png' }); await b.close(); })();
""" % (W, H)


def page(svg: str) -> str:
    return f'<!doctype html><html><body style="margin:0">{svg}</body></html>'


def satin() -> Image.Image:
    """Soft folds of satin: a smooth height field of crossing waves, lit from the top left."""
    y, x = np.mgrid[0:H, 0:W].astype(float)
    u, v = x / W, y / H
    warp = 0.55 * np.sin(2 * np.pi * (0.7 * u + 0.35 * v) + 1.3) + 0.3 * np.sin(2 * np.pi * (1.6 * v - 0.4 * u))
    h = (np.sin(2 * np.pi * (2.2 * u + 0.9 * v + 0.35 * warp)) + 0.45 * np.sin(2 * np.pi * (3.4 * u - 1.1 * v + warp))
         + 0.25 * np.sin(2 * np.pi * (5.2 * u + 2.4 * v + 0.8 * warp)))
    gy, gx = np.gradient(h)
    nz = 1 / np.sqrt(1 + (gx * 60) ** 2 + (gy * 60) ** 2)
    nx, ny = -gx * 60 * nz, -gy * 60 * nz
    light = np.array([-0.5, -0.55, 0.67]); light /= np.linalg.norm(light)
    diffuse = np.clip(nx * light[0] + ny * light[1] + nz * light[2], 0, 1)
    half = light + np.array([0, 0, 1]); half /= np.linalg.norm(half)
    spec = np.clip(nx * half[0] + ny * half[1] + nz * half[2], 0, 1) ** 40
    base = np.array([205, 224, 224]) * (1 - 0.35 * u[..., None]) + np.array([214, 222, 239]) * 0.35 * u[..., None]
    rgb = base * (0.82 + 0.22 * diffuse[..., None]) + 255 * 0.25 * spec[..., None]
    return Image.fromarray(np.clip(rgb, 0, 255).astype("uint8"))


def droplets(seed: int = 3) -> str:
    rnd = random.Random(seed)
    drops, tries = [], 0
    while tries < 20000 and len(drops) < 260:
        tries += 1
        r = rnd.choice([rnd.uniform(5, 14)] * 6 + [rnd.uniform(14, 34)] * 3 + [rnd.uniform(34, 62)])
        x, y = rnd.uniform(-20, W + 20), rnd.uniform(-20, H + 20)
        if all((x - a) ** 2 + (y - b) ** 2 > (r + c + 6) ** 2 for a, b, c in drops):
            drops.append((x, y, r))
    parts = []
    for x, y, r in drops:
        rx, ry = r * rnd.uniform(1.0, 1.25), r
        parts.append(
            f'<ellipse cx="{x + r * .18:.1f}" cy="{y + r * .26:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" fill="url(#shadow)"/>'
            f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" fill="url(#body)"/>'
            f'<ellipse cx="{x - rx * .34:.1f}" cy="{y - ry * .38:.1f}" rx="{rx * .3:.1f}" ry="{ry * .2:.1f}" fill="#fff" opacity=".85"'
            f' transform="rotate(-28 {x - rx * .34:.1f} {y - ry * .38:.1f})"/>'
            f'<ellipse cx="{x + rx * .3:.1f}" cy="{y + ry * .46:.1f}" rx="{rx * .38:.1f}" ry="{ry * .12:.1f}" fill="#FFF6DF" opacity=".55"/>')
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#F6E9CF"/><stop offset="1" stop-color="#E9D2AC"/></linearGradient>
    <radialGradient id="body" cx=".42" cy=".38" r=".62"><stop offset="0" stop-color="#F9EBC9" stop-opacity=".35"/>
      <stop offset=".72" stop-color="#E1C089" stop-opacity=".45"/><stop offset="1" stop-color="#B98F4E" stop-opacity=".75"/></radialGradient>
    <radialGradient id="shadow" cx=".5" cy=".5" r=".5"><stop offset=".55" stop-color="#9C7742" stop-opacity=".32"/>
      <stop offset="1" stop-color="#9C7742" stop-opacity="0"/></radialGradient>
    <filter id="sheen" x="0" y="0" width="100%" height="100%"><feTurbulence type="fractalNoise" baseFrequency="0.002 0.006" seed="5" numOctaves="2"/>
      <feColorMatrix values="0 0 0 0 1  0 0 0 0 .97  0 0 0 0 .9  0 0 0 .55 -.12"/></filter>
  </defs>
  <rect width="{W}" height="{H}" fill="url(#bg)"/><rect width="{W}" height="{H}" filter="url(#sheen)"/>
  {''.join(parts)}</svg>"""


def cracks(seed: int = 11) -> str:
    rng = np.random.default_rng(seed)
    pts = rng.uniform([-200, -200], [W + 200, H + 200], size=(170, 2))
    vor = Voronoi(pts)
    rnd = random.Random(seed)
    cells, lines = [], []
    for region_i in vor.point_region:
        region = vor.regions[region_i]
        if -1 in region or not region:
            continue
        poly = " ".join(f"{vor.vertices[i][0]:.1f},{vor.vertices[i][1]:.1f}" for i in region)
        tone = rnd.uniform(-1, 1)
        fill = f"rgb({int(236 + 6 * tone)},{int(224 + 6 * tone)},{int(208 + 5 * tone)})"
        cells.append(f'<polygon points="{poly}" fill="{fill}"/>')
    for (a, b) in vor.ridge_vertices:
        if a < 0 or b < 0:
            continue
        (x1, y1), (x2, y2) = vor.vertices[a], vor.vertices[b]
        n = 6
        pts_line = []
        for k in range(n + 1):
            t = k / n
            jx = 0 if k in (0, n) else rnd.uniform(-5, 5)
            jy = 0 if k in (0, n) else rnd.uniform(-5, 5)
            pts_line.append(f"{x1 + (x2 - x1) * t + jx:.1f},{y1 + (y2 - y1) * t + jy:.1f}")
        w = rnd.uniform(1.4, 3.6)
        lines.append(f'<polyline points="{" ".join(pts_line)}" stroke="#8E6E55" stroke-opacity=".55" stroke-width="{w:.1f}"'
                     ' fill="none" stroke-linejoin="round" stroke-linecap="round"/>'
                     f'<polyline points="{" ".join(pts_line)}" stroke="#FFF8EE" stroke-opacity=".7" stroke-width="1"'
                     ' fill="none" transform="translate(1.6 1.8)"/>')
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">
  <defs><filter id="grain" x="0" y="0" width="100%" height="100%"><feTurbulence type="fractalNoise" baseFrequency=".9" numOctaves="2" seed="2"/>
    <feColorMatrix values="0 0 0 0 .45  0 0 0 0 .35  0 0 0 0 .28  0 0 0 .16 0"/></filter>
    <filter id="rough"><feTurbulence type="fractalNoise" baseFrequency=".035" numOctaves="2" seed="9" result="t"/>
      <feDisplacementMap in="SourceGraphic" in2="t" scale="7"/></filter></defs>
  <rect width="{W}" height="{H}" fill="#EADFCF"/>
  <g filter="url(#rough)">{''.join(cells)}{''.join(lines)}</g>
  <rect width="{W}" height="{H}" filter="url(#grain)"/></svg>"""


def render(svg: str, path: Path) -> Image.Image:
    with tempfile.TemporaryDirectory() as tmp:
        html, js = Path(tmp) / "t.html", Path(tmp) / "shoot.js"
        html.write_text(page(svg), encoding="utf-8")
        js.write_text(SHOOT, encoding="utf-8")
        subprocess.run(["node", str(js), str(html), str(path)], check=True, cwd=tmp)
        return Image.open(path).convert("RGB").copy()


def soften(im: Image.Image, wash: float, colour: tuple[int, int, int]) -> Image.Image:
    """Blend toward a pale colour so ink text on top keeps a high contrast."""
    return Image.blend(im, Image.new("RGB", im.size, colour), wash)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        normal = soften(satin(), 0.1, (240, 246, 246))
        oily = soften(render(droplets(), t / "o.png"), 0.18, (250, 243, 228))
        dry = soften(render(cracks(), t / "d.png"), 0.12, (246, 240, 232))
    # Combination: oily (T-zone shine) on the left fading into dry on the right
    x = np.linspace(0, 1, W)[None, :].repeat(H, 0)
    y = np.linspace(0, 1, H)[:, None].repeat(W, 1)
    mask = np.clip((x * 1.0 + (y - 0.5) * 0.25 - 0.38) / 0.28, 0, 1)
    mask_im = Image.fromarray((mask * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(8))
    combination = Image.composite(dry, oily, mask_im)
    for name, im in [("normal", normal), ("oily", oily), ("dry", dry), ("combination", combination)]:
        im = ImageEnhance.Contrast(im).enhance(0.95)
        im.save(OUT / f"skin-{name}.jpg", quality=80, optimize=True, progressive=True)
        print(name, (OUT / f"skin-{name}.jpg").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
