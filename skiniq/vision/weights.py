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
# Multi-label skin concern model v2_author_soft (training/results/skin_concerns_v2_author_soft): v2_author
# (the author's labels, before the wrinkle recheck) retrained with a soft "maybe" for redness (0.4) and
# hyperpigmentation (0.7) on acne close-ups instead of a weak "no". Shared on Google Drive.
MODEL_URL = os.environ.get(
    "SKINIQ_MODEL_URL",
    "https://drive.usercontent.google.com/download?id=1X6vyL3Bn4CjHB3Z2phqaSf1uY95TGikf&export=download&confirm=t",
)
MODEL_SHA256 = "4c526b2306fd0283ed595d08579d4272195e9f565811e72d4cd9388cc1b12776"
# The model is run on the photo alone (no mirror averaging), with its best-F1 thresholds from validation,
# as stored in the checkpoint; on the 237 test photos (author's labels) macro F1 is 0.654
# (training/results/v2_author_soft_comparison/comparison.csv, "v2_author_soft, single image").
USE_TTA = False
APP_THRESHOLDS = {"acne": 0.60, "blackheads": 0.50, "hyperpigmentation": 0.05, "redness": 0.20,
                  "enlarged_pores": 0.70, "wrinkles": 0.05}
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
