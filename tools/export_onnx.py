"""Export the trained skin-concern model (PyTorch) to ONNX for the web server.

    python tools/export_onnx.py [model.pt] [model.onnx]

Defaults: models/skin_concerns/model.pt (downloaded if missing) -> models/skin_concerns/model.onnx,
plus model.onnx.json with the labels, image size, multi-label flag, thresholds and the checkpoint's
SHA-256. The Dockerfile runs this at build time, so the running server needs ONNX Runtime only.
Needs torch, timm and onnx (requirements.txt plus `pip install onnx`).

The export is checked before it is written: on a few random images the ONNX model must give the
same probabilities as the PyTorch model (to 1e-4).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from skiniq.vision.model import SkinClassifier  # noqa: E402
from skiniq.vision.onnx_classifier import SKIN_CONCERN_ONNX, OnnxSkinClassifier, meta_path  # noqa: E402
from skiniq.vision.weights import SKIN_CONCERN_MODEL, ensure_model, sha256  # noqa: E402


def export(pt: Path = SKIN_CONCERN_MODEL, out: Path = SKIN_CONCERN_ONNX) -> Path:
    if pt == SKIN_CONCERN_MODEL:
        ensure_model(pt)
    clf = SkinClassifier.load(pt, device="cpu")
    size = clf.image_size
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(clf.model, torch.zeros(1, 3, size, size), str(out), input_names=["image"],
                      output_names=["logits"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    meta = {"labels": clf.labels, "image_size": size, "multilabel": clf.multilabel,
            "thresholds": clf.thresholds, "source_sha256": sha256(pt)}
    meta_path(out).write_text(json.dumps(meta, indent=1), encoding="utf-8")

    # Same probabilities as PyTorch on random photos (both paths, with the mirror-image average)
    onnx = OnnxSkinClassifier.load(out)
    clf.tta = onnx.tta = True
    rng = np.random.default_rng(0)
    for _ in range(3):
        img = Image.fromarray(rng.integers(0, 256, (360, 300, 3), dtype=np.uint8))
        a, b = clf.predict(img), onnx.predict(img)
        diff = max(abs(a[k] - b[k]) for k in a)
        if diff > 1e-4:
            raise SystemExit(f"ONNX export differs from PyTorch by {diff:.2e}")
    print(f"exported {out} ({out.stat().st_size / 1e6:.0f} MB); matches PyTorch")
    return out


if __name__ == "__main__":
    args = [Path(a) for a in sys.argv[1:]]
    export(*args)
