"""Make the saved cut-out shapes for product photos the automatic background removal gets wrong.

For every product in data/knowledge/photo_cutouts.csv (brand, product, method) this downloads its
INKEEDecoder photo, finds the product with a salient-object model and writes the shape as a
greyscale PNG (white = product) to data/knowledge/photo_cutouts/. The app then cuts the photo along
that shape (skiniq.product_images.cutout_mask); only the shape is stored, never the photo. The
models need 260 MB of memory or more, too much for the server, so they run here once.

Methods, chosen per product by reviewing the results by eye (no one model suits every photo):
  u2netp, silueta    U^2-Net (4.5 MB / 43 MB)
  isnet              IS-Net general use (178 MB): finer edges, but may miss low-contrast parts
  birefnet           BiRefNet general, Swin-tiny (224 MB): the best all-round, removes black bars
  gc-u2netp, gc-isnet  the model's shape refined with GrabCut, which fits the edge to the photo's
                     colours (removes leftover shadows and black bars)
  white              no model: the photo's pure-white background (all channels >= 254) reached
                     from the border; for white products on white, which the models lose
  ...-filled         any of the above with holes inside the product filled
  ...-hull           any of the above made convex (for boxes, tubes and flat packs)
  ...-at-X-Y         keep only the part touching the point X% across, Y% down (when a photo shows
                     more than one item); the app then centres on that part
  ...-in(X:Y X:Y ...)  keep only what is inside this outline (points in % across:down), for an
                     item that touches another; where the outline crosses the product the cut
                     snaps to the nearest edge in the photo (GrabCut in a narrow band)
  ...-straight       stand a tilted product upright: the angle of the shape's long side is saved
                     in the PNG as a "rotate" note, and the app turns the photo by it
  ...-turn(N)        the same with a set angle, N degrees anticlockwise (negative: clockwise), when
                     the product's outline misleads -straight (an angled cap, a wide lid)
  hand               a shape cut by hand in an image editor, lined up on the photo and saved
                     as is; this tool never remakes it
Each PNG also notes the method it was made with, so a changed method in the list is remade.
Run from the repository root:

    python tools/make_photo_cutouts.py           # shapes still missing
    python tools/make_photo_cutouts.py --redo    # all of them again
"""

from __future__ import annotations

import argparse
import csv
import re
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
BIREFNET = "https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/"
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
# input size, mean, std, whether the output is a logit
MODELS = {"u2netp": (320, *IMAGENET, False), "silueta": (320, *IMAGENET, False),
          "isnet": (1024, (0.5, 0.5, 0.5), (1.0, 1.0, 1.0), False), "birefnet": (1024, *IMAGENET, True)}
FILES = {"u2netp": RELEASES + "u2netp.onnx", "silueta": RELEASES + "silueta.onnx",
         "isnet": RELEASES + "isnet-general-use.onnx",
         "birefnet": BIREFNET + "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx"}
BASES = set(MODELS) | {"gc-u2netp", "gc-isnet", "white"}
METHODS = BASES | {f"{b}-{f}" for b in BASES for f in ("filled", "hull")}
AT = re.compile(r"-at-(\d{1,2})-(\d{1,2})$")  # "...-at-28-55": the part at 28% across, 55% down
IN = re.compile(r"-in\(((?:\d{1,3}:\d{1,3} ?)+)\)$")  # "...-in(10:5 50:5 50:100 10:100)"
STRAIGHT = "-straight"
TURN = re.compile(r"-turn\((-?\d{1,3}(?:\.\d)?)\)$")  # "...-turn(-28)": 28 degrees clockwise
BAND = 0.03                                # how far (share of the photo) the cut may move to an edge
WHITE = 254                                # "pure white" background, every channel
CUT = 0.5                                  # the model's confidence that a pixel is product...
SOFT = 0.1                                 # ...made sharp: unsure pixels go fully in or out
_sessions: dict = {}


def session(model: str):
    """ONNX session for a model, downloaded to models/ (gitignored) on first use."""
    import onnxruntime as ort
    if model not in _sessions:
        path = ROOT / "models" / FILES[model].rsplit("/", 1)[1]
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            r = requests.get(FILES[model], timeout=600)
            r.raise_for_status()
            path.write_bytes(r.content)
        opts = ort.SessionOptions()
        opts.enable_cpu_mem_arena = False  # the big models otherwise hold several GB
        _sessions[model] = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    return _sessions[model]


def confidence(model: str, photo: Image.Image) -> np.ndarray:
    """The model's 0-1 confidence, per pixel at the photo's size, that the pixel is product."""
    sess = session(model)
    size, mean, std, logit = MODELS[model]
    if logit:  # BiRefNet: plain resize, final output is a logit
        x = np.asarray(photo.resize((size, size), Image.BILINEAR)).astype(np.float32) / 255
    else:
        x = np.asarray(photo.resize((size, size), Image.LANCZOS)).astype(np.float32) / 255
        x = x / max(float(x.max()), 1e-6)
    x = ((x - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
    if logit:
        y = 1 / (1 + np.exp(-sess.run(None, {sess.get_inputs()[0].name: x})[-1][0, 0]))
    else:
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


def white(photo: Image.Image) -> np.ndarray:
    """0/1 product mask: everything but the pure-white background connected to the photo's border."""
    import cv2
    plain = (np.asarray(photo).min(axis=2) >= WHITE).astype(np.uint8)
    _, lab = cv2.connectedComponents(plain, connectivity=4)
    edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    return (~np.isin(lab, edge[edge > 0])).astype(np.float32)


def fill_holes(a: np.ndarray) -> np.ndarray:
    """0/1 mask with enclosed gaps filled and specks far smaller than the product dropped."""
    import cv2
    m = (a > 0.5).astype(np.uint8)
    h, w = m.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    for k in range(1, n):
        x, y, bw, bh, _ = stats[k]
        if x > 0 and y > 0 and x + bw < w and y + bh < h:  # background not reaching the border
            m[lab == k] = 1
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        biggest = stats[1:, cv2.CC_STAT_AREA].max()
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] < 0.03 * biggest:
                m[lab == k] = 0
    return m.astype(np.float32)


def convex(a: np.ndarray) -> np.ndarray:
    """0/1 mask of the convex hull around the (hole-filled) product."""
    import cv2
    m = fill_holes(a)
    out = np.zeros(m.shape, np.uint8)
    pts = cv2.findNonZero(m.astype(np.uint8))
    if pts is not None:
        cv2.fillPoly(out, [cv2.convexHull(pts)], 1)
    return out.astype(np.float32)


def only_part(a: np.ndarray, fx: float, fy: float) -> np.ndarray:
    """0/1 mask of just the connected part of the product mask at (fx, fy) of the photo's size."""
    import cv2
    m = (a > 0.5).astype(np.uint8)
    _, lab = cv2.connectedComponents(m, connectivity=8)
    k = lab[int(fy * (m.shape[0] - 1)), int(fx * (m.shape[1] - 1))]
    if k == 0:
        raise ValueError(f"no product at {fx:.0%}, {fy:.0%}")
    return (lab == k).astype(np.float32)


def within(photo: Image.Image, a: np.ndarray, pts: list[tuple[float, float]]) -> np.ndarray:
    """0/1 mask of the product inside the outline pts (fractions across, down); GrabCut moves the cut
    to the photo's own edge within BAND of the outline."""
    import cv2
    h, w = a.shape
    m = (a > 0.5).astype(np.uint8)
    poly = np.zeros((h, w), np.uint8)
    cv2.fillPoly(poly, [np.round([(x * (w - 1), y * (h - 1)) for x, y in pts]).astype(np.int32)], 1)
    r = max(1, round(BAND * max(w, h)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    sure_in, near = cv2.erode(poly, k), cv2.dilate(poly, k)
    g = np.full((h, w), cv2.GC_BGD, np.uint8)  # outside the product or well outside the outline
    g[(m == 1) & (near == 1)] = cv2.GC_PR_BGD
    g[(m == 1) & (poly == 1)] = cv2.GC_PR_FGD
    g[(m == 1) & (sure_in == 1)] = cv2.GC_FGD
    if (g == cv2.GC_FGD).any() and (g == cv2.GC_BGD).any():
        bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
        cv2.grabCut(cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2BGR), g, None, bgd, fgd, 5,
                    cv2.GC_INIT_WITH_MASK)
    out = ((g == cv2.GC_FGD) | (g == cv2.GC_PR_FGD)) & (m == 1)
    return fill_holes(out.astype(np.float32))


def lean(a: np.ndarray) -> float:
    """Degrees anticlockwise that stand the product's long side upright (0 if it already is)."""
    import cv2
    pts = cv2.findNonZero((a > 0.5).astype(np.uint8))
    if pts is None:
        return 0.0
    box = cv2.boxPoints(cv2.minAreaRect(pts))
    sides = sorted((box[1] - box[0], box[2] - box[1]), key=lambda v: -np.hypot(*v))
    for dx, dy in sides:  # the long side, unless the product is nearly square and that turns it over
        if dy > 0:
            dx, dy = -dx, -dy  # point it up
        turn = float(np.degrees(np.arctan2(dx, -dy)))
        if abs(turn) <= 45 or np.hypot(*sides[0]) > 1.3 * np.hypot(*sides[1]):
            return round(turn, 1)
    return 0.0


def shape(photo: Image.Image, method: str = "u2netp") -> Image.Image:
    """Greyscale cut-out (white = product) at the photo's size; info["rotate"] when straightened."""
    import cv2
    photo = photo.convert("RGB")
    straight = method.endswith(STRAIGHT)
    method = method.removesuffix(STRAIGHT)
    turn = TURN.search(method)
    method = TURN.sub("", method)
    inside = IN.search(method)
    method = IN.sub("", method)
    at = AT.search(method)
    method = AT.sub("", method)
    finish = next((f for f in ("filled", "hull") if method.endswith("-" + f)), "")
    base = method[: -len(finish) - 1] if finish else method
    if base == "white":
        y = white(photo)
    elif base.startswith("gc-"):
        y = grabcut(photo, confidence(base[3:], photo))
    else:
        y = np.clip((confidence(base, photo) - CUT) / SOFT + 0.5, 0, 1)
    if finish == "filled":
        y = fill_holes(y)
    elif finish == "hull":
        y = convex(y)
    if at:
        y = only_part(y, int(at[1]) / 100, int(at[2]) / 100)
    if inside:
        pts = [tuple(int(v) / 100 for v in xy.split(":")) for xy in inside[1].split()]
        y = within(photo, y, pts)
    y = cv2.GaussianBlur(y.astype(np.float32), (3, 3), 0)  # soft edge, as for the automatic removal
    out = Image.fromarray((y * 255).astype(np.uint8), "L")
    if straight:
        out.info["rotate"] = str(lean(y))
    elif turn:
        out.info["rotate"] = turn[1]
    return out


def save(img: Image.Image, method: str, out: Path) -> None:
    """Write the shape with its notes: the method, and the turn if straightened."""
    from PIL import PngImagePlugin
    info = PngImagePlugin.PngInfo()
    info.add_text("method", method)
    if "rotate" in img.info:
        info.add_text("rotate", img.info["rotate"])
    img.save(out, optimize=True, pnginfo=info)


def made_with(path: Path) -> str | None:
    """The method a saved shape notes, or None for shapes saved before the note was added."""
    return Image.open(path).info.get("method")


HAND = "hand"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--redo", action="store_true", help="make every shape again")
    args = ap.parse_args()
    with CUTOUTS_CSV.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    wanted = [(r["brand"], r["product"]) for r in rows]
    bad = {r["method"] for r in rows if r["method"] != HAND
           and AT.sub("", IN.sub("", TURN.sub("", r["method"].removesuffix(STRAIGHT)))) not in METHODS}
    if bad:
        raise SystemExit(f"unknown method(s) {bad}; use one of {sorted(METHODS)}")
    CUTOUTS_DIR.mkdir(exist_ok=True)
    for (brand, name), row in zip(wanted, rows):
        photo = product_image(brand, name)
        if photo is None:
            print(f"no photo: {brand} {name}")
            continue
        out = CUTOUTS_DIR / cutout_name(photo["image_url"])
        if row["method"] == HAND:  # cut by hand: kept as saved, never made here
            if not out.exists():
                print(f"missing hand-cut shape {out.name}: {brand} {name}")
            continue
        if out.exists() and not args.redo and made_with(out) in (None, row["method"]):
            continue
        r = requests.get(photo["image_url"], timeout=30)
        r.raise_for_status()
        img = shape(Image.open(io.BytesIO(r.content)), row["method"])
        save(img, row["method"], out)
        turn = f"  turned {img.info['rotate']}°" if "rotate" in img.info else ""
        print(f"{out.name}  {row['method']:9}  {brand} {name}{turn}")
    keep = {cutout_name(p["image_url"]) for b, n in wanted if (p := product_image(b, n))}
    for old in CUTOUTS_DIR.glob("*.png"):
        if old.name not in keep:  # product taken off the list, or its photo changed
            old.unlink()
            print(f"removed {old.name}")


if __name__ == "__main__":
    main()
