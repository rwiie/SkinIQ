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


def test_unknown_options_dropped_and_empty_defaults():
    out = api.clean_answers({**BASE, "known_conditions": ["made_up", "none"], "avoid_ingredients": ["none", "retinol"],
                             "goals": None, "avoid_other": "  x  "})
    assert out["known_conditions"] == ["none"]
    assert out["avoid_ingredients"] == ["retinol"]
    assert out["goals"] == [] and out["avoid_other"] == "x" and out["pregnant"] == "no"


def test_only_unknown_conditions_count_as_unanswered():
    with pytest.raises(api.HTTPException, match="question 3"):
        api.clean_answers({**BASE, "known_conditions": ["made_up"]})


@pytest.mark.parametrize("form", [{}, {"location_status": "denied"}])
def test_no_weather_note_without_location(form):
    body = post(BASE, **form).json()
    assert not any("eather" in n for n in body["notes"])
    assert body["skin_analysis"]["environment_text"].startswith("Weather data unavailable")


def test_weather_endpoint_returns_place_coordinates_and_readings():
    body = client.get("/api/weather", params={"lat": 3.0733, "lon": 101.5185, "place": "Shah Alam, Selangor"}).json()
    assert body["location"] == "Shah Alam, Selangor" and body["coordinates"] == "3.0733° N, 101.5185° E"
    assert (body["temperature_c"], body["humidity_pct"], body["uv_index"]) == (32, 78, 10)
    assert body["period"] == "today"


def test_weather_endpoint_reports_a_failed_fetch(monkeypatch):
    def fail(*a, **k):
        raise WeatherError("weather service unreachable (Timeout)")
    monkeypatch.setattr(api, "fetch_weather_at", fail)
    r = client.get("/api/weather", params={"lat": 3.07, "lon": 101.52})
    assert r.status_code == 502 and "unreachable" in r.json()["detail"]
    assert client.get("/api/weather", params={"lat": 95, "lon": 0}).status_code == 422


def test_failed_weather_fetch_adds_no_note(monkeypatch):
    def fail(*a, **k):
        raise WeatherError("Open-Meteo: timeout")
    monkeypatch.setattr(api, "fetch_weather_at", fail)
    body = post(BASE, lat="3.07", lon="101.52").json()
    assert body["usce"]["environment"] is None
    assert not any("eather" in n for n in body["notes"])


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
    assert body["parts_models"] is None and body["static_base"] == "static/facedetect/"


def test_camera_guide_files_are_served():
    r = client.get("/static/facedetect/camera_guide.js")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    assert "export default function" in r.text
    assert client.get("/static/facedetect/ort-wasm-simd-threaded.wasm").headers["content-type"] == "application/wasm"


def test_face_part_worker_is_served():
    """The face-part models run in a worker so they do not freeze the page; the guide loads it by name."""
    r = client.get("/static/facedetect/parts_worker.js")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    assert "self.onmessage" in r.text
    assert "parts_worker.js" in client.get("/static/facedetect/camera_guide.js").text


def test_only_browser_models_are_served(tmp_path, monkeypatch):
    model = tmp_path / "palm.onnx"
    model.write_bytes(b"x")
    monkeypatch.setattr(api, "_browser_model_paths", lambda download: {"palm": model})
    assert client.get("/static/photo_check/palm.onnx").content == b"x"
    assert client.get("/static/photo_check/clip.onnx").status_code == 404
    assert client.get("/static/photo_check/..%2Fapi.log").status_code == 404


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


def test_catalogue_is_rechecked_on_every_visit():
    # no-cache + ETag: after a deploy the products page gets the new list at once, unchanged lists cost a 304
    r = client.get("/api/catalogue")
    assert r.headers["cache-control"] == "no-cache" and r.headers["etag"]
    assert client.get("/api/catalogue", headers={"If-None-Match": r.headers["etag"]}).status_code == 304
    anua = next(p for p in r.json() if p["name"] == "Heartleaf Gentle Facial Cleanser")  # page without a photo
    assert anua["photo_url"] is None and anua["page_url"].startswith("https://inkeedecoder.com/")


def test_preferred_ingredients_default_to_empty_and_keep_typed_text():
    base = {q.id: next(iter(q.options)) for q in api.QUESTIONS if not q.multi} | {"known_conditions": ["none"]}
    out = api.clean_answers({**base, "prefer_ingredients": ["other", "bogus"], "prefer_other": "  mugwort  "})
    assert out["prefer_ingredients"] == ["other"] and out["prefer_other"] == "mugwort"
    assert api.clean_answers(base)["prefer_ingredients"] == []
    assert api.clean_answers(base)["avoid_ingredients"] == []


def test_known_conditions_is_required():
    base = {q.id: next(iter(q.options)) for q in api.QUESTIONS if not q.multi}
    with pytest.raises(api.HTTPException, match="question 3"):
        api.clean_answers(base)
    assert api.clean_answers({**base, "known_conditions": ["none"]})["known_conditions"] == ["none"]
    assert api.clean_answers({**base, "known_conditions": ["none", "eczema"]})["known_conditions"] == ["eczema"]


def test_questions_endpoint_marks_required_questions():
    qs = {q["id"]: q for q in client.get("/api/questions").json()["questions"]}
    assert qs["known_conditions"]["required"] and qs["age_group"]["required"]
    assert not qs["goals"]["required"] and not qs["avoid_ingredients"]["required"]


def test_ingredient_questions_have_no_none_option_or_help_text():
    qs = {q.id: q for q in api.QUESTIONS}
    assert "none" not in qs["prefer_ingredients"].options and "none" not in qs["avoid_ingredients"].options
    assert qs["prefer_ingredients"].help == ""


def test_browser_runtime_is_sent_gzipped_and_cached(tmp_path, monkeypatch):
    import gzip

    (tmp_path / "engine.wasm").write_bytes(b"\0asm" + b"x" * 1000)
    (tmp_path / "engine.wasm.gz").write_bytes(gzip.compress((tmp_path / "engine.wasm").read_bytes()))
    monkeypatch.setattr(api, "FACEDETECT", tmp_path)
    r = client.get("/static/facedetect/engine.wasm", headers={"Accept-Encoding": "gzip"})
    assert r.status_code == 200 and r.headers["content-encoding"] == "gzip"
    assert r.headers["content-type"] == "application/wasm" and "max-age" in r.headers["cache-control"]
    assert r.content.startswith(b"\0asm")   # the client unpacks it


def test_browser_runtime_without_gzip_copy_or_support(tmp_path, monkeypatch):
    (tmp_path / "engine.wasm").write_bytes(b"\0asm")
    monkeypatch.setattr(api, "FACEDETECT", tmp_path)
    r = client.get("/static/facedetect/engine.wasm", headers={"Accept-Encoding": "identity"})
    assert r.status_code == 200 and "content-encoding" not in r.headers and r.content == b"\0asm"
    assert client.get("/static/facedetect/missing.wasm").status_code == 404
