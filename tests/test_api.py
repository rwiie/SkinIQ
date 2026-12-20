"""HTTP API used by the React front end (api/main.py)."""

import io
import json

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import api.main as api  # noqa: E402
from skiniq.environment import EnvironmentData, WeatherError  # noqa: E402

client = TestClient(api.app)

BASE = {"age_group": "18_25", "gender": "male", "known_conditions": ["none"], "sensitivity": "not",
        "reacts_to_products": "no", "tightness": "rarely", "oiliness": "very_oily", "oil_location": "all_over",
        "flakiness": "no", "breakouts": "frequently", "goals": ["acne_control"], "avoid_ingredients": ["none"]}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    api._weather.cache_clear()
    monkeypatch.setattr(api, "fetch_weather_at", lambda lat, lon, place=None, key=None: EnvironmentData(
        temperature_c=32, humidity_pct=78, uv_index=10, location=place or "Shah Alam"))


def post(answers, **form):
    return client.post("/api/analyse", data={"answers": json.dumps(answers), **form})


def test_questions_match_questionnaire():
    body = client.get("/api/questions").json()
    assert len(body["sections"]) == 4
    ids = [q["id"] for q in body["questions"]]
    assert ids[:3] == ["age_group", "gender", "pregnant"]
    preg = body["questions"][2]
    assert preg["shown_if"] == {"gender": "female"}
    assert {"key": "female", "label": "Female"} in body["questions"][1]["options"]


def test_analyse_returns_routine_with_weather():
    r = post(BASE, lat="3.07", lon="101.52", place="Shah Alam")
    assert r.status_code == 200
    body = r.json()
    assert body["routine"]["morning"] and body["routine"]["evening"]
    assert "Shah Alam" in body["skin_analysis"]["environment_text"]
    assert not any(n.startswith("Weather") for n in body["notes"])


def test_analyse_missing_answer_is_rejected():
    r = post({k: v for k, v in BASE.items() if k != "oiliness"})
    assert r.status_code == 422
    assert "7" in r.json()["detail"]


def test_pregnancy_defaults_to_no_for_men_and_is_required_for_women():
    assert post({**BASE, "pregnant": "yes"}).json()["usce"]["pregnant"] is False
    r = post({**BASE, "gender": "female"})
    assert r.status_code == 422 and "pregnancy" in r.json()["detail"]
    assert post({**BASE, "gender": "female", "pregnant": "yes"}).json()["usce"]["pregnant"] is True


def test_unknown_options_dropped_and_none_defaults():
    out = api.clean_answers({**BASE, "known_conditions": ["made_up"], "avoid_ingredients": ["none", "retinol"],
                             "goals": None, "avoid_other": "  x  "})
    assert out["known_conditions"] == ["none"]
    assert out["avoid_ingredients"] == ["retinol"]
    assert out["goals"] == [] and out["avoid_other"] == "x" and out["pregnant"] == "no"


@pytest.mark.parametrize("form,reason", [
    ({}, "your location could not be detected"),
    ({"location_status": "denied"}, "location access was not available"),
])
def test_weather_note_without_location(form, reason):
    notes = post(BASE, **form).json()["notes"]
    assert notes[0] == f"Weather unavailable ({reason}), so no weather adjustments were made."


def test_weather_error_reason_is_shown(monkeypatch):
    def fail(*a, **k):
        raise WeatherError("Open-Meteo: timeout")
    monkeypatch.setattr(api, "fetch_weather_at", fail)
    notes = post(BASE, lat="3.07", lon="101.52").json()["notes"]
    assert notes[0].startswith("Weather unavailable (Open-Meteo: timeout)")


def test_bad_inputs():
    assert client.post("/api/analyse", data={"answers": "not json"}).status_code == 422
    assert post(BASE, lat="200", lon="0").status_code == 422
    r = client.post("/api/analyse", data={"answers": json.dumps(BASE)},
                    files={"photo": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 422


def test_photo_check_reports_problems_for_blank_image():
    buf = io.BytesIO()
    Image.new("RGB", (400, 400), "white").save(buf, "JPEG")
    r = client.post("/api/photo-check", data={"source": "upload"},
                    files={"photo": ("p.jpg", buf.getvalue(), "image/jpeg")})
    assert r.status_code == 200
    assert r.json()["ok"] is False and r.json()["problems"]


def test_product_photo_only_from_inkeedecoder():
    assert client.get("/api/product-photo", params={"url": "https://evil.example/x.png"}).status_code == 400
    assert client.get("/api/product-photo", params={"url": "http://inkeedecoder.com/x.png"}).status_code == 400


def test_report_pdf(monkeypatch):
    monkeypatch.setattr(api, "product_photo_bytes", lambda url: None)
    result = post(BASE).json()
    r = client.post("/api/report", json={"result": result})
    assert r.status_code == 200 and r.content[:4] == b"%PDF"
    assert client.post("/api/report", json={"result": {"x": 1}}).status_code == 422


def test_camera_config_shares_the_photo_check_thresholds(monkeypatch):
    from skiniq.vision.quality import settings

    monkeypatch.setattr(api, "_browser_model_paths", lambda download: None)
    monkeypatch.setattr(api, "_download_models", lambda: None)
    body = client.get("/api/camera-config").json()
    assert body["settings"] == json.loads(json.dumps(settings()))
    assert body["parts_models"] is None and body["static_base"] == "app/static/facedetect/"


def test_camera_guide_files_are_served():
    r = client.get("/app/static/facedetect/camera_guide.js")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    assert "export default function" in r.text
    assert client.get("/app/static/facedetect/ort-wasm-simd-threaded.wasm").headers["content-type"] == "application/wasm"


def test_only_browser_models_are_served(tmp_path, monkeypatch):
    model = tmp_path / "palm.onnx"
    model.write_bytes(b"x")
    monkeypatch.setattr(api, "_browser_model_paths", lambda download: {"palm": model})
    assert client.get("/app/static/photo_check/palm.onnx").content == b"x"
    assert client.get("/app/static/photo_check/clip.onnx").status_code == 404
    assert client.get("/app/static/photo_check/..%2Fapi.log").status_code == 404


def test_showcase_endpoint():
    r = client.get("/api/showcase")
    assert r.status_code == 200
    body = r.json()
    assert len(body["skin_types"]) == 4
    assert body["products"] and body["routine"]["morning"]


def test_health_endpoint():
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_catalogue_endpoint():
    r = client.get("/api/catalogue")
    assert r.status_code == 200
    body = r.json()
    assert len(body) > 1000
    assert {"brand", "name", "category", "key_ingredients", "photo_url"} <= set(body[0])


def test_preferred_ingredients_default_to_none_and_keep_typed_text():
    base = {q.id: next(iter(q.options)) for q in api.QUESTIONS if not q.multi}
    out = api.clean_answers({**base, "prefer_ingredients": ["other", "bogus"], "prefer_other": "  mugwort  "})
    assert out["prefer_ingredients"] == ["other"] and out["prefer_other"] == "mugwort"
    assert api.clean_answers(base)["prefer_ingredients"] == ["none"]
