# Bundled browser face detector

Used by the camera guide for live face detection in the browser, in both front ends: the Streamlit app
(`app/components/camera.py`) and the React app (`web/src/components/FaceCamera.tsx`). The guide's code itself is
`camera_guide.js` (one copy, loaded by both).
It runs on the CPU (WebAssembly), so it works when WebGL / graphics acceleration is unavailable,
and it is the same detector as the server-side photo check (`skiniq/vision/quality.py`).

| File | Source | Licence |
|---|---|---|
| `camera_guide.js` | SkinIQ: the live checks, mirroring `skiniq/vision/quality.py` | (this project) |
| `ort.wasm.bundle.min.mjs`, `ort-wasm-simd-threaded.{mjs,wasm}` | npm `onnxruntime-web@1.22.0` (CPU/WebAssembly build) | MIT |
| `yunet_2023mar_dynamic.onnx` | OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`, same file as `skiniq/vision/assets/`) with the input height/width made dynamic (graph unchanged) | MIT |

Served at `app/static/facedetect/` by Streamlit static file serving (`server.enableStaticServing = true`) and by the
FastAPI server (`api/main.py`), which also serves the two face-part models at `app/static/photo_check/`.
Bundled (not loaded from a CDN) so the camera guide works offline and behind restrictive networks.
