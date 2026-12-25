"""Download the trained skin concern model on first use.

Model weights (82 MB) are not stored in git. If models/skin_concerns/model.pt is
missing, it is downloaded from the project's shared Google Drive folder and checked
against its SHA-256 before use, so a partial or wrong file is never loaded.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import requests

from skiniq.config import MODELS_DIR

SKIN_CONCERN_MODEL = MODELS_DIR / "skin_concerns" / "model.pt"
# Multi-label skin concern model v2_author_recheck (training/results/skin_concerns_v2_author_recheck): v2's
# photos, trained on the author's labels after the wrinkle recheck (data/labels/v2_photos_author_rechecked.csv),
# learning rate 1e-4, the winner of the hyperparameter experiments (training/results/author_recheck_experiments/).
# Shared on Google Drive.
MODEL_URL = os.environ.get(
    "SKINIQ_MODEL_URL",
    "https://drive.usercontent.google.com/download?id=1yCbeLCvbf6XT1Os3pZ_c8ILqrO7oYiSQ&export=download&confirm=t",
)
MODEL_SHA256 = "7f0c5d1a5ab19fe3f9cb61ae7f5d27b3bd2084d886ead8906784faea24c79582"
# The model is run with test-time augmentation (the photo and its mirror image, averaged). Thresholds for
# that set-up were re-tuned on the validation photos with the rechecked labels (max F1 per concern), as in
# training; on the 237 test photos (rechecked labels) macro F1 is 0.637, against 0.631 without mirroring
# (training/results/author_recheck_experiments/final_model_comparison.csv).
TTA_THRESHOLDS = {"acne": 0.40, "blackheads": 0.55, "hyperpigmentation": 0.05, "redness": 0.25,
                  "enlarged_pores": 0.65, "wrinkles": 0.15}
TIMEOUT_S = 60


class ModelUnavailable(RuntimeError):
    """The model file is missing and could not be downloaded."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model(path: Path = SKIN_CONCERN_MODEL, url: str = MODEL_URL,
                 expected_sha256: str | None = MODEL_SHA256) -> Path:
    """Return the model path, downloading it first if it is missing."""
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=TIMEOUT_S) as resp:
            if resp.status_code != 200:
                raise ModelUnavailable(f"model download failed (HTTP {resp.status_code})")
            if "text/html" in resp.headers.get("Content-Type", ""):
                raise ModelUnavailable("model download returned a web page, not the model file")
            with open(part, "wb") as f:
                for chunk in resp.iter_content(1 << 20):
                    f.write(chunk)
    except requests.RequestException as e:
        part.unlink(missing_ok=True)
        raise ModelUnavailable(f"model download failed ({type(e).__name__}); check your internet connection") from None
    except ModelUnavailable:
        part.unlink(missing_ok=True)
        raise
    if expected_sha256 and sha256(part) != expected_sha256:
        part.unlink(missing_ok=True)
        raise ModelUnavailable("downloaded model file is corrupted (checksum mismatch)")
    os.replace(part, path)
    return path
