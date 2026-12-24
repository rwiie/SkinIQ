"""FastAPI server for the SkinIQ React front end.

Endpoints (all under /api):
  GET  /questions       the questionnaire (sections A-D)
  POST /photo-check     photo quality check (face found, sharp, well lit, framed)
  POST /analyse         run skiniq.pipeline.analyse on answers + optional photo + location
  GET  /product-photo   a routine product's photo, background removed (INKEEDecoder hosts only)
  POST /report          the PDF report of a result
  GET  /camera-config   thresholds and model files for the live camera guide

The camera guide's browser code and detector (api/static/facedetect/) are served at /static/facedetect/,
and its two face-part models at /static/photo_check/.

The built React app in web/dist is served at / when present. Run with `fastapi dev` (see
[tool.fastapi] in pyproject.toml). The OpenWeatherMap key stays on the server
(OPENWEATHER_API_KEY env var); the browser never sees it.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import threading
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlparse

import requests
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from skiniq.environment import EnvironmentData, WeatherError, coordinates_label, fetch_weather_at
from skiniq.pipeline import analyse, load_classifier
from skiniq.product_images import SOURCE_NAME, cutout_mask, tidy_photo
from skiniq.questionnaire import QUESTIONS, SECTIONS
from skiniq.recommender import default_index
from skiniq.report import build_pdf
from skiniq.showcase import catalogue as product_catalogue
from skiniq.showcase import showcase as home_showcase

MAX_PHOTO_BYTES = 15 * 1024 * 1024
PHOTO_HOSTS = {"incidecoder-content.storage.googleapis.com", "inkeedecoder.com", "incidecoder.com"}
ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "web" / "dist"
FACEDETECT = ROOT / "api" / "static" / "facedetect"
BROWSER_MODELS = ("face_parsing", "palm")   # the camera guide's trained models (as app/services.py)

app = FastAPI(title="Skin Notes API", max_body_size=MAX_PHOTO_BYTES + 1024 * 1024)
app.add_middleware(  # the Vite dev server (npm run dev) runs on another port
    CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"], allow_headers=["*"],
)


# ---- cached resources ------------------------------------------------------------------------

_classifier: list = []


def get_classifier():
    """The skin-concern model, loaded once (None if it cannot be loaded; retried next time)."""
    if not _classifier:
        clf = load_classifier()
        if clf is None:
            return None
        _classifier.append(clf)
    return _classifier[0]


def openweather_key() -> str | None:
    return os.environ.get("OPENWEATHER_API_KEY") or None


@lru_cache(maxsize=500)
def _weather(lat: float, lon: float, place: str | None) -> EnvironmentData:
    return fetch_weather_at(lat, lon, place, openweather_key())


def weather_at(lat: float, lon: float, place: str | None = None) -> EnvironmentData:
    """Cached on a ~100 m grid, but the exact position is reported."""
    w = _weather(round(lat, 3), round(lon, 3), place)
    location = w.location if place or w.location != coordinates_label(round(lat, 3), round(lon, 3)) \
        else coordinates_label(lat, lon)
    return replace(w, latitude=round(lat, 5), longitude=round(lon, 5), location=location)


@lru_cache(maxsize=256)   # tidied 600 px PNGs, a few hundred KB each
def product_photo_bytes(url: str) -> bytes | None:
    try:
        r = requests.get(url, timeout=8)
        if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image/"):
            return None
        return tidy_photo(r.content, mask=cutout_mask(url))
    except (requests.RequestException, ValueError):
        return None


def read_photo(data: bytes) -> Image.Image:
    if len(data) > MAX_PHOTO_BYTES:
        raise HTTPException(413, "The photo is too large (15 MB at most).")
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(422, "That file is not an image we can read.")


# ---- questionnaire ---------------------------------------------------------------------------

class QuestionOut(BaseModel):
    id: str
    section: str
    number: str
    text: str
    options: list[dict[str, str]]
    multi: bool
    required: bool
    help: str
    other_id: str
    shown_if: dict[str, str] | None = None


class QuestionnaireOut(BaseModel):
    sections: list[str]
    questions: list[QuestionOut]


@app.get("/api/health")
def health() -> dict[str, str]:
    """For the host's health check (Render): the server is up and answering."""
    return {"status": "ok"}


@app.get("/api/questions")
def questions() -> QuestionnaireOut:
    return QuestionnaireOut(
        sections=list(SECTIONS),
        questions=[QuestionOut(id=q.id, section=q.section, number=q.number, text=q.text,
                               options=[{"key": k, "label": v} for k, v in q.options.items()],
                               multi=q.multi, required=q.needs_answer, help=q.help, other_id=q.other_id,
                               shown_if={"gender": "female"} if q.id == "pregnant" else None)
                   for q in QUESTIONS],
    )


@app.get("/api/showcase")
def showcase() -> dict[str, Any]:
    """Home page content: skin types, routine steps and some catalogue products with photos."""
    return home_showcase()


@lru_cache(maxsize=1)
def _catalogue_body() -> tuple[bytes, str]:
    body = json.dumps(list(product_catalogue()), ensure_ascii=False, separators=(",", ":")).encode()
    return body, '"' + hashlib.sha256(body).hexdigest()[:20] + '"'


@app.get("/api/catalogue")
def catalogue(request: Request) -> Response:
    """Every catalogue product for the products page; the page filters by brand and category itself.

    The browser checks for a newer list on every visit (no-cache + ETag), so a deploy that changes
    the catalogue shows at once; an unchanged list costs only a 304.
    """
    body, etag = _catalogue_body()
    headers = {"Cache-Control": "no-cache", "ETag": etag}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    return Response(body, media_type="application/json", headers=headers)


def clean_answers(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate answers against QUESTIONS and fill the defaults for optional questions."""
    out: dict[str, Any] = {}
    missing = []
    for q in QUESTIONS:
        v = raw.get(q.id)
        if q.id == "pregnant" and raw.get("gender") != "female":
            out[q.id] = "no"
            continue
        if q.multi:
            v = [x for x in (v or []) if x in q.options]
            if "none" in v and len(v) > 1:  # "None known" with a condition: keep the condition
                v = [x for x in v if x != "none"]
            if q.required and not v:
                missing.append(q.number)
            out[q.id] = v
        else:
            if v not in q.options:
                missing.append(q.number or "the pregnancy question")
            out[q.id] = v
        if q.other_id:
            out[q.other_id] = str(raw.get(q.other_id) or "").strip()[:200]
    if missing:
        raise HTTPException(422, f"Please answer question {', '.join(missing)}.")
    return out


# ---- photo check -----------------------------------------------------------------------------

class PhotoCheckOut(BaseModel):
    ok: bool
    problems: list[str]


@app.post("/api/photo-check")
def photo_check(photo: Annotated[UploadFile, File()],
                source: Annotated[str, Form(pattern="^(camera|upload)$")] = "upload") -> PhotoCheckOut:
    from skiniq.vision.quality import check_photo

    report = check_photo(read_photo(photo.file.read()), source=source)
    return PhotoCheckOut(ok=report.ok, problems=report.problems)


# ---- analysis --------------------------------------------------------------------------------

class WeatherOut(BaseModel):
    location: str            # place name, or the coordinates when no name was found
    coordinates: str         # e.g. "3.0733° N, 101.5185° E"
    date_label: str          # e.g. "Monday, 21 December 2026"
    temperature_c: float     # today's average
    humidity_pct: float      # today's average
    uv_index: float | None   # today's average over daylight hours
    uv_max: float | None     # today's peak
    source: str
    period: str = "today"    # hours the averages and peak cover: "today" or "next_24h"


@app.get("/api/weather")
def weather(lat: Annotated[float, Query(ge=-90, le=90)], lon: Annotated[float, Query(ge=-180, le=180)],
            place: Annotated[str | None, Query(max_length=120)] = None) -> WeatherOut:
    """Today's weather at the viewer's location, shown on the weather page before the analysis."""
    try:
        w = weather_at(lat, lon, place or None)
    except WeatherError as e:
        raise HTTPException(502, f"Today's weather could not be fetched ({e}).")
    return WeatherOut(location=w.location, coordinates=coordinates_label(lat, lon), date_label=w.date_label,
                      temperature_c=w.temperature_c, humidity_pct=w.humidity_pct, uv_index=w.uv_index,
                      uv_max=w.uv_max, source=w.source, period=w.period)


@app.post("/api/analyse")
def run_analysis(answers: Annotated[str, Form(description="JSON object of answers keyed by question id")],
                 photo: Annotated[UploadFile | None, File()] = None,
                 lat: Annotated[float | None, Form(ge=-90, le=90)] = None,
                 lon: Annotated[float | None, Form(ge=-180, le=180)] = None,
                 place: Annotated[str | None, Form(max_length=120)] = None) -> dict[str, Any]:
    try:
        raw = json.loads(answers)
    except json.JSONDecodeError:
        raise HTTPException(422, "answers must be JSON")
    if not isinstance(raw, dict):
        raise HTTPException(422, "answers must be a JSON object")
    clean = clean_answers(raw)

    environment = None
    if lat is not None and lon is not None:
        try:
            environment = weather_at(lat, lon, place or None)
        except WeatherError:
            pass  # analysed without weather; the weather section says it was unavailable

    image = read_photo(photo.file.read()) if photo is not None else None
    default_index()
    result = analyse(clean, image=image, environment=environment,
                     classifier=get_classifier() if image is not None else None)
    # no separate note when the weather is missing: the weather section already says so
    result["notes"] = [n for n in result["notes"] if not n.startswith("Weather data")]
    result["photo_source_name"] = SOURCE_NAME
    return result


@app.get("/api/product-photo")
def product_photo(url: Annotated[str, Query(max_length=500)]) -> Response:
    u = urlparse(url)
    if u.scheme != "https" or u.hostname not in PHOTO_HOSTS:
        raise HTTPException(400, "Only INKEEDecoder product photos can be loaded.")
    data = product_photo_bytes(url)
    if data is None:
        raise HTTPException(404, "Photo unavailable.")
    return Response(data, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


class ReportIn(BaseModel):
    result: dict[str, Any]
    photo_base64: str | None = None
    answers: dict[str, Any] | None = None   # the questionnaire answers, for the "Your Responses" page


@app.post("/api/report")
def report(body: ReportIn) -> Response:
    photo = base64.b64decode(body.photo_base64) if body.photo_base64 else None
    steps = [s for part in ("morning", "evening") for s in body.result.get("routine", {}).get(part, [])]
    photos = {}
    for s in steps:
        url = s.get("product", {}).get("image_url")
        if url and (urlparse(url).hostname in PHOTO_HOSTS):
            data = product_photo_bytes(url)
            if data:
                photos[s["product"]["product"]] = data
    try:
        pdf = build_pdf(body.result, photo, product_photos=photos, answers=body.answers)
    except (KeyError, TypeError) as e:
        raise HTTPException(422, f"Not a Skin Notes result ({e}).")
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="SkinNotes_report.pdf"'})


# ---- live camera guide ----------------------------------------------------------------------

_models_lock = threading.Lock()


def _browser_model_paths(download: bool) -> dict[str, Path] | None:
    from skiniq.vision import face_models

    try:
        paths = {name: face_models.model_path(name, download=download) for name in BROWSER_MODELS}
    except face_models.ModelsUnavailable:
        return None
    return paths if all(p.is_file() for p in paths.values()) else None


def _download_models() -> None:
    if _models_lock.acquire(blocking=False):  # one download at a time
        try:
            _browser_model_paths(download=True)
        finally:
            _models_lock.release()


class CameraConfigOut(BaseModel):
    static_base: str
    settings: dict[str, Any]
    parts_models: dict[str, str] | None


@app.get("/api/camera-config")
def camera_config() -> CameraConfigOut:
    """Settings for the camera guide. Without the face-part models (about 60 MB, downloaded in the
    background on first use) the guide uses its rule-based checks; the server check still decides."""
    from skiniq.vision.quality import settings

    paths = _browser_model_paths(download=False)
    if paths is None:
        threading.Thread(target=_download_models, daemon=True).start()
    return CameraConfigOut(static_base="static/facedetect/", settings=settings(),
                           parts_models={k: p.name for k, p in paths.items()} if paths else None)


@app.get("/static/photo_check/{filename}", include_in_schema=False)
def browser_model(filename: str) -> FileResponse:
    paths = _browser_model_paths(download=False) or {}
    for p in paths.values():
        if p.name == filename:
            return FileResponse(p, media_type="application/octet-stream",
                                headers={"Cache-Control": "public, max-age=604800"})
    raise HTTPException(404, "Not found.")


@app.get("/static/facedetect/{name}.wasm", include_in_schema=False)
def browser_runtime(name: str, request: Request) -> FileResponse:
    """ONNX Runtime's WebAssembly engine (11 MB): sent gzipped (about 2 MB) when the Dockerfile made a .gz
    copy and the browser accepts it, and cached for a month (the file changes only with an ONNX Runtime update)."""
    path = FACEDETECT / f"{name}.wasm"
    if path.parent != FACEDETECT or not path.is_file():
        raise HTTPException(404, "Not found.")
    headers = {"Cache-Control": "public, max-age=2592000", "Vary": "Accept-Encoding"}
    packed = path.with_name(path.name + ".gz")
    if packed.is_file() and "gzip" in request.headers.get("accept-encoding", ""):
        return FileResponse(packed, media_type="application/wasm", headers={**headers, "Content-Encoding": "gzip"})
    return FileResponse(path, media_type="application/wasm", headers=headers)


app.mount("/static/facedetect", StaticFiles(directory=FACEDETECT), name="facedetect")


# ---- built front end -------------------------------------------------------------------------

if DIST.is_dir():
    app.frontend("/", directory=str(DIST))
