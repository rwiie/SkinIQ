"""The skin-concern model run with ONNX Runtime, so the web server does not need PyTorch.

PyTorch, timm and torchvision take several hundred MB of memory just to run one trained model.
The same weights exported to ONNX (tools/export_onnx.py) run with ONNX Runtime, which the photo
check already uses, at a fraction of that. Training and evaluation still use PyTorch
(skiniq/vision/model.py); this module only reproduces its eval_transform and predict():
resize to image_size x image_size (bilinear), scale to [0, 1], normalize with the ImageNet mean
and std, and average the photo with its mirror image when tta is on.

The exported file sits next to a small JSON file with the checkpoint's labels, image size,
multi-label flag and thresholds, and the SHA-256 of the checkpoint it came from.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from skiniq.config import MODELS_DIR

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SKIN_CONCERN_ONNX = MODELS_DIR / "skin_concerns" / "model.onnx"


def meta_path(onnx_path: str | Path) -> Path:
    return Path(str(onnx_path) + ".json")


def preprocess(image: Image.Image, size: int) -> np.ndarray:
    """1 x 3 x size x size float32, as eval_transform: Resize((size, size)), ToTensor, Normalize."""
    x = np.asarray(image.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return x.transpose(2, 0, 1)[None]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


@dataclass
class OnnxSkinClassifier:
    """Same interface as SkinClassifier (labels, multilabel, thresholds, tta, predict)."""

    session: object                            # onnxruntime.InferenceSession
    labels: list[str]
    image_size: int
    multilabel: bool = False
    thresholds: dict[str, float] | None = None
    tta: bool = False
    source_sha256: str = ""                    # SHA-256 of the PyTorch checkpoint it was exported from

    @classmethod
    def load(cls, path: str | Path = SKIN_CONCERN_ONNX) -> "OnnxSkinClassifier":
        import onnxruntime as ort

        meta = json.loads(meta_path(path).read_text(encoding="utf-8"))
        # Memory over speed: basic graph optimization and no pre-packed weight copies hold the model in
        # about 90 MB instead of about 180 MB, for ~13 ms more per photo (measured)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        opts.add_session_config_entry("session.disable_prepacking", "1")
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        return cls(session=session, labels=list(meta["labels"]), image_size=int(meta["image_size"]),
                   multilabel=bool(meta.get("multilabel", False)), thresholds=meta.get("thresholds"),
                   source_sha256=meta.get("source_sha256", ""))

    def predict(self, image: Image.Image) -> dict[str, float]:
        """Return {label: probability}, highest first (sigmoid for multi-label, else softmax)."""
        image = image.convert("RGB")
        views = [image, image.transpose(Image.FLIP_LEFT_RIGHT)] if self.tta else [image]
        name = self.session.get_inputs()[0].name
        logits = np.concatenate([self.session.run(None, {name: preprocess(v, self.image_size)})[0] for v in views])
        probs = (_sigmoid(logits) if self.multilabel else _softmax(logits)).mean(axis=0).tolist()
        return dict(sorted(zip(self.labels, probs), key=lambda kv: kv[1], reverse=True))
