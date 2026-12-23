"""Make the saved cut-out shapes for product photos the automatic background removal gets wrong.

For every product in data/knowledge/photo_cutouts.csv (brand, product, method) this downloads its
INKEEDecoder photo, finds the product with a salient-object model and writes the shape as a
greyscale PNG (white = product) to data/knowledge/photo_cutouts/. The app then cuts the photo along
that shape (skiniq.product_images.cutout_mask); only the shape is stored, never the photo. The
models need 260 MB of memory or more, too much for the server, so they run here once.

Methods, chosen per product by reviewing the results by eye (no one model suits every photo):
  u2netp, silueta    U^2-Net (4.5 MB / 43 MB)
  isnet              IS-Net general use (178 MB): finer edges, but may miss low-contrast parts
  gc-u2netp, gc-isnet  the model's shape refined with GrabCut, which fits the edge to the photo's
                     colours (removes leftover shadows and black bars)
Run from the repository root:

    python tools/make_photo_cutouts.py           # shapes still missing
    python tools/make_photo_cutouts.py --redo    # all of them again
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from skiniq.product_images import CUTOUTS_CSV, CUTOUTS_DIR, cutout_name, product_image  # noqa: E402

RELEASES = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
U2NET = (320, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))  # input size, mean, std
MODELS = {"u2netp": U2NET, "silueta": U2NET, "isnet": (1024, (0.5, 0.5, 0.5), (1.0, 1.0, 1.0))}
FILES = {"u2netp": "u2netp.onnx", "silueta": "silueta.onnx", "isnet": "isnet-general-use.onnx"}
METHODS = set(MODELS) | {"gc-u2netp", "gc-isnet"}
CUT = 0.5                                  # the model's confidence that a pixel is product...
SOFT = 0.1                                 # ...made sharp: unsure pixels go fully in or out
_sessions: dict = {}


def session(model: str):
    """ONNX session for a model, downloaded to models/ (gitignored) on first use."""
    import onnxruntime as ort
    if model not in _sessions:
        path = ROOT / "models" / FILES[model]
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            r = requests.get(RELEASES + FILES[model], timeout=600)
            r.raise_for_status()
            path.write_bytes(r.content)
        _sessions[model] = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return _sessions[model]


def confidence(model: str, photo: Image.Image) -> np.ndarray:
    """The model's 0-1 confidence, per pixel at the photo's size, that the pixel is product."""
    sess = session(model)
    size, mean, std = MODELS[model]
    x = np.asarray(photo.resize((size, size), Image.LANCZOS)).astype(np.float32) / 255
    x = x / max(float(x.max()), 1e-6)
    x = ((x - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
    y = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    y = (y - y.min()) / (y.max() - y.min() + 1e-6)
    return np.asarray(Image.fromarray((y * 255).astype(np.uint8)).resize(photo.size, Image.LANCZOS)) / 255


def grabcut(photo: Image.Image, conf: np.ndarray) -> np.ndarray:
    """0/1 product mask: GrabCut seeded with the model's confidence, the photo's border as background."""
    import cv2
    m = np.full(conf.shape, cv2.GC_PR_BGD, np.uint8)
    m[conf > 0.35] = cv2.GC_PR_FGD
    m[conf > 0.85] = cv2.GC_FGD
    m[conf < 0.05] = cv2.GC_BGD
    m[:3, :] = m[-3:, :] = m[:, :3] = m[:, -3:] = cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2BGR), m, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    a = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(a, connectivity=8)
    if n > 1:  # drop specks far smaller than the product
        biggest = stats[1:, cv2.CC_STAT_AREA].max()
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] < 0.03 * biggest:
                a[lab == k] = 0
    return a.astype(np.float32)


def shape(photo: Image.Image, method: str = "u2netp") -> Image.Image:
    """Greyscale cut-out (white = product) at the photo's size."""
    import cv2
    photo = photo.convert("RGB")
    if method.startswith("gc-"):
        y = grabcut(photo, confidence(method[3:], photo))
    else:
        y = np.clip((confidence(method, photo) - CUT) / SOFT + 0.5, 0, 1)
    y = cv2.GaussianBlur(y.astype(np.float32), (3, 3), 0)  # soft edge, as for the automatic removal
    return Image.fromarray((y * 255).astype(np.uint8), "L")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--redo", action="store_true", help="make every shape again")
    args = ap.parse_args()
    with CUTOUTS_CSV.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    wanted = [(r["brand"], r["product"]) for r in rows]
    bad = {r["method"] for r in rows} - METHODS
    if bad:
        raise SystemExit(f"unknown method(s) {bad}; use one of {sorted(METHODS)}")
    CUTOUTS_DIR.mkdir(exist_ok=True)
    for (brand, name), row in zip(wanted, rows):
        photo = product_image(brand, name)
        if photo is None:
            print(f"no photo: {brand} {name}")
            continue
        out = CUTOUTS_DIR / cutout_name(photo["image_url"])
        if out.exists() and not args.redo:
            continue
        r = requests.get(photo["image_url"], timeout=30)
        r.raise_for_status()
        shape(Image.open(io.BytesIO(r.content)), row["method"]).save(out, optimize=True)
        print(f"{out.name}  {row['method']:9}  {brand} {name}")
    keep = {cutout_name(p["image_url"]) for b, n in wanted if (p := product_image(b, n))}
    for old in CUTOUTS_DIR.glob("*.png"):
        if old.name not in keep:  # product taken off the list, or its photo changed
            old.unlink()
            print(f"removed {old.name}")


if __name__ == "__main__":
    main()
