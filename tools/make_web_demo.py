"""Data for the React app's static preview (web/, `npm run build:demo`).

The preview runs without the Python server, so this precomputes, with the real pipeline, the
results of a set of sample profiles (questionnaire answers + a fixed day's weather, no photo) and
the tidied product photos they show. The preview answers with the closest sample profile.

    python tools/make_web_demo.py path/to/profiles.json

profiles.json: a list of {"id", "title", "answers", "environment"} (environment = EnvironmentData
fields). Writes web/demo/samples.json, web/demo/showcase.json, web/demo/questions.json and web/demo/photos/*.png.
samples.json also holds the real skin-type result (type, text, reasons) for every combination of
the skin-type questions (Q6-9), so the preview shows the viewer's own skin type and picks a sample
with that type.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.main import product_photo_bytes, questions  # noqa: E402
from skiniq.showcase import showcase  # noqa: E402
from skiniq.environment import EnvironmentData  # noqa: E402
from skiniq.explain import explain_skin_analysis  # noqa: E402
from skiniq.fusion import build_usce  # noqa: E402
from skiniq.questionnaire import QUESTIONS_BY_ID, SKIN_TYPE_EVIDENCE  # noqa: E402
from skiniq.pipeline import analyse  # noqa: E402
from skiniq.product_images import SOURCE_NAME  # noqa: E402

OUT = ROOT / "web" / "demo"


SKIN_KEYS = list(SKIN_TYPE_EVIDENCE)


def skin_type_table(base: dict) -> dict[str, dict]:
    """'tightness|oiliness|...' -> the pipeline's skin_type, skin_type_text and skin_type_reasons."""
    from itertools import product

    table = {}
    for combo in product(*(QUESTIONS_BY_ID[k].options for k in SKIN_KEYS)):
        sa = explain_skin_analysis(build_usce({**base, **dict(zip(SKIN_KEYS, combo))}))
        table["|".join(combo)] = {k: sa[k] for k in ("skin_type", "skin_type_text", "skin_type_reasons")}
    return table


def save_photo(url: str | None, photos: dict) -> None:
    """Tidy and save one product photo once, recording its file name (None if it failed)."""
    if url and url not in photos:
        data = product_photo_bytes(url)
        name = hashlib.sha1(url.encode()).hexdigest()[:16] + ".png"
        if data:
            (OUT / "photos" / name).write_bytes(data)
        photos[url] = name if data else None


def main(profiles_path: str) -> None:
    profiles = json.loads(Path(profiles_path).read_text(encoding="utf-8"))
    (OUT / "photos").mkdir(parents=True, exist_ok=True)
    samples, photos = [], {}
    for p in profiles:
        env = EnvironmentData(**p["environment"]) if p.get("environment") else None
        result = analyse(p["answers"], image=None, environment=env)
        # The PDF report reads the weather from usce.environment; keep only that part
        result["usce"] = {"environment": (result.get("usce") or {}).get("environment")}
        result["photo_source_name"] = SOURCE_NAME
        for part in ("morning", "evening"):
            for s in result["routine"][part]:
                save_photo(s["product"].get("image_url"), photos)
        samples.append({"id": p["id"], "title": p["title"], "answers": p["answers"], "result": result})
        print(p["id"], p["title"])
    home = showcase()
    for prod in home["products"]:
        save_photo(prod["photo_url"], photos)
    (OUT / "showcase.json").write_text(json.dumps(home, ensure_ascii=False), encoding="utf-8")
    skin_types = skin_type_table(profiles[0]["answers"])
    print(len(skin_types), "skin-type answer combinations")
    (OUT / "samples.json").write_text(json.dumps({"samples": samples, "photos": photos, "skin_type_keys": SKIN_KEYS,
                                                  "skin_types": skin_types}, ensure_ascii=False),
                                      encoding="utf-8")
    (OUT / "questions.json").write_text(questions().model_dump_json(), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
