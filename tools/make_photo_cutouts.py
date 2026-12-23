"""Make the saved cut-out shapes for product photos the automatic background removal gets wrong.

For every product in data/knowledge/photo_cutouts.csv (brand, product) this downloads its
INKEEDecoder photo, finds the product with U^2-Net (u2netp, a 4.5 MB salient-object model) and
writes the shape as a greyscale PNG (white = product) to data/knowledge/photo_cutouts/. The app
then cuts the photo along that shape (skiniq.product_images.cutout_mask); only the shape is stored,
never the photo. The model needs about 260 MB of memory, too much for the server, so it runs here
once. Products are chosen by reviewing the photos by eye. Run from the repository root:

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

MODEL = ROOT / "models" / "u2netp.onnx"   # gitignored; downloaded on first use
MODEL_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx"
INPUT = 320                                # the model's input size
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CUT = 0.5                                  # the model's confidence that a pixel is product...
SOFT = 0.1                                 # ...made sharp: unsure pixels go fully in or out


def session():
    import onnxruntime as ort
    if not MODEL.exists():
        MODEL.parent.mkdir(exist_ok=True)
        r = requests.get(MODEL_URL, timeout=120)
        r.raise_for_status()
        MODEL.write_bytes(r.content)
    return ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])


def shape(sess, photo: Image.Image) -> Image.Image:
    """Greyscale cut-out (white = product) at the photo's size."""
    import cv2
    x = np.asarray(photo.convert("RGB").resize((INPUT, INPUT), Image.LANCZOS)).astype(np.float32) / 255
    x = x / max(float(x.max()), 1e-6)
    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    y = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    y = (y - y.min()) / (y.max() - y.min() + 1e-6)
    y = np.asarray(Image.fromarray((y * 255).astype(np.uint8)).resize(photo.size, Image.LANCZOS)) / 255
    y = np.clip((y - CUT) / SOFT + 0.5, 0, 1)
    y = cv2.GaussianBlur(y.astype(np.float32), (3, 3), 0)  # soft edge, as for the automatic removal
    return Image.fromarray((y * 255).astype(np.uint8), "L")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--redo", action="store_true", help="make every shape again")
    args = ap.parse_args()
    with CUTOUTS_CSV.open(newline="", encoding="utf-8") as f:
        wanted = [(r["brand"], r["product"]) for r in csv.DictReader(f)]
    CUTOUTS_DIR.mkdir(exist_ok=True)
    sess = None
    for brand, name in wanted:
        photo = product_image(brand, name)
        if photo is None:
            print(f"no photo: {brand} {name}")
            continue
        out = CUTOUTS_DIR / cutout_name(photo["image_url"])
        if out.exists() and not args.redo:
            continue
        sess = sess or session()
        r = requests.get(photo["image_url"], timeout=30)
        r.raise_for_status()
        shape(sess, Image.open(io.BytesIO(r.content))).save(out, optimize=True)
        print(f"{out.name}  {brand} {name}")
    keep = {cutout_name(p["image_url"]) for b, n in wanted if (p := product_image(b, n))}
    for old in CUTOUTS_DIR.glob("*.png"):
        if old.name not in keep:  # product taken off the list, or its photo changed
            old.unlink()
            print(f"removed {old.name}")


if __name__ == "__main__":
    main()
