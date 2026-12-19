"""Camera with a head-and-shoulders guide and live face checks (in the browser).

The outline is red, with a hint, until the face passes the same checks as an uploaded photo
(skiniq.vision.quality): one face, framed head and shoulders inside the outline, head
straight and facing the camera, nothing covering it (no sunglasses, glasses, mask, hand or
hair over an eye or one side), and evenly lit. Only after three frames in a row pass does it
turn green and enable "Take photo". The thresholds come from quality.settings(), so the guide
and the server check agree; the captured photo is exactly the picture inside the frame and is
checked again on the server.

Face detection runs in the browser on the CPU with YuNet (the same detector as the server
check) and ONNX Runtime Web, bundled in app/static/facedetect and served by Streamlit static
serving. It needs no WebGL. If the detector cannot load, the guide stays grey, the photo can
still be taken (the status line says why), and the server check decides.

The browser code is app/static/facedetect/camera_guide.js, shared with the React app
(web/src/components/FaceCamera.tsx).

Result, kept in st.session_state[key]["photo"]: a JPEG data URL, or None after "Retake".
"""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

from skiniq.vision.quality import settings

STATIC_BASE = "app/static/facedetect/"

_HTML = """
<div class="cam">
  <div class="stage">
    <video playsinline muted></video>
    <img class="still" alt="Captured photo" hidden />
    <svg class="guide" viewBox="0 0 640 480" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      <defs>
        <mask id="cutout">
          <rect width="640" height="480" fill="white" />
          <ellipse cx="320" cy="205" rx="118" ry="152" fill="black" />
        </mask>
      </defs>
      <rect class="shade" width="640" height="480" mask="url(#cutout)" />
      <ellipse class="outline" cx="320" cy="205" rx="118" ry="152" />
      <path class="outline shoulders" d="M 150 480 C 160 405, 230 372, 268 360 M 372 360 C 410 372, 480 405, 490 480" />
    </svg>
    <div class="status">Starting camera…</div>
  </div>
  <div class="controls">
    <button type="button" class="shoot" disabled>Take photo</button>
    <button type="button" class="retake" hidden>Retake</button>
  </div>
</div>
"""

_CSS = """
.cam { font-family: var(--st-font); color: var(--st-text-color); }
.stage { position: relative; width: 100%; max-width: 560px; aspect-ratio: 4 / 3; margin: 0 auto;
         border-radius: var(--st-base-radius); overflow: hidden; background: #111; }
video, .still { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }
video { transform: scaleX(-1); }
.guide { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
.shade { fill: rgba(0, 0, 0, 0.45); }
.outline { fill: none; stroke: #9aa0a6; stroke-width: 5; stroke-dasharray: 14 9; transition: stroke 0.2s; }
.cam.red .outline { stroke: #e5484d; stroke-dasharray: none; }
.cam.green .outline { stroke: #30a46c; stroke-dasharray: none; }
.cam.captured .guide { display: none; }
.status { position: absolute; left: 0; right: 0; bottom: 0; padding: 0.5rem 0.75rem; text-align: center;
          font-size: 0.95rem; color: white; background: rgba(0, 0, 0, 0.55); }
.cam.red .status { background: rgba(160, 30, 35, 0.8); }
.cam.green .status { background: rgba(25, 110, 70, 0.85); }
.controls { display: flex; gap: 0.5rem; justify-content: center; margin-top: 0.75rem; }
button { font: inherit; padding: 0.45rem 1.1rem; border-radius: var(--st-base-radius); cursor: pointer;
         border: 1px solid var(--st-border-color); background: var(--st-secondary-background-color);
         color: var(--st-text-color); }
button.shoot:not(:disabled) { background: var(--st-primary-color); border-color: var(--st-primary-color); color: white; }
button:disabled { opacity: 0.5; cursor: not-allowed; }
"""

_JS = (Path(__file__).resolve().parent.parent / "static" / "facedetect" / "camera_guide.js").read_text(encoding="utf-8")

_CAMERA = st.components.v2.component("skiniq_camera", html=_HTML, css=_CSS, js=_JS)


def face_camera(key: str = "face_camera", initial: bytes | None = None) -> tuple[bytes | None, bool]:
    """Show the guided camera. Returns (captured JPEG bytes or None, retaken).

    `initial` is a photo accepted earlier: it is shown as the captured still (with "Retake") when the
    component has no photo of its own yet. `retaken` is True once "Retake" was pressed, so the caller can
    drop the earlier photo; the live camera then starts again straight away.
    """
    state = st.session_state.get(key) or {}
    retaken = "photo" in state and state["photo"] is None
    current = state.get("photo")
    if not current and initial and not retaken:
        current = "data:image/jpeg;base64," + base64.b64encode(initial).decode()
    parts_models = None
    try:
        from app.services import browser_model_files, browser_models

        if browser_models():
            parts_models = browser_model_files()
    except Exception:  # models unavailable: the camera uses its rule-based checks
        parts_models = None
    result = _CAMERA(key=key, data={"photo": current, "static_base": STATIC_BASE, "settings": settings(),
                                    "parts_models": parts_models},
                     on_photo_change=lambda: None)
    url = result.photo or current  # state persists across reruns; None after "Retake"
    if not url or "," not in url:
        return None, retaken
    return base64.b64decode(url.split(",", 1)[1]), retaken
