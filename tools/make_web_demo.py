"""Data for the React app's static preview (web/, `npm run build:demo`).

The preview runs without the Python server, so this precomputes, with the real pipeline, the
results of a set of sample profiles (questionnaire answers + a fixed day's weather, no photo) and
the tidied product photos they show. The preview answers with the closest sample profile.

    python tools/make_web_demo.py path/to/profiles.json
    python tools/make_web_demo.py --catalogue        # only the products tab's data

profiles.json: a list of {"id", "title", "answers", "environment"} (environment = EnvironmentData
fields). Writes web/demo/samples.json, web/demo/showcase.json, web/demo/questions.json and web/demo/photos/*.png,
plus web/demo/catalogue.json and web/demo/catalogue/sheet-N.webp for the products tab: the catalogue's
~1,300 photos as thumbnails, 16 to a sprite sheet, so the preview needs a few files, not thousands.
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
from skiniq.showcase import catalogue, showcase  # noqa: E402
from skiniq.environment import EnvironmentData  # noqa: E402
from skiniq.explain import explain_skin_analysis  # noqa: E402
from skiniq.fusion import build_usce  # noqa: E402
from skiniq.questionnaire import QUESTIONS_BY_ID, SKIN_TYPE_EVIDENCE  # noqa: E402
from skiniq.pipeline import analyse  # noqa: E402
from skiniq.product_images import SOURCE_NAME  # noqa: E402

OUT = ROOT / "web" / "demo"
TILE = 440          # thumbnail px: cards are up to ~230 css px, so ~460 px on high-density screens
SHEET = 4           # tiles per row and column of a sprite sheet (16 a sheet, so a page of products
                    # loads a few small sheets rather than huge ones)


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


def write_catalogue() -> None:
    """catalogue.json (every product) and the thumbnail sprite sheets; each entry with a photo gets
    "sprite": [sheet, cell]."""
    import io
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    rows = [dict(r) for r in catalogue()]
    urls = [r["photo_url"] for r in rows if r["photo_url"]]
    with ThreadPoolExecutor(16) as pool:
        data = dict(zip(urls, pool.map(product_photo_bytes, urls)))
    folder = OUT / "catalogue"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("sheet-*.webp"):
        old.unlink()
    per = SHEET * SHEET
    sheet, n = None, 0
    for r in rows:
        png = data.get(r["photo_url"]) if r["photo_url"] else None
        if not png:
            r["photo_url"] = None
            continue
        if n % per == 0:
            if sheet:
                sheet.save(folder / f"sheet-{n // per - 1}.webp", quality=85, method=6)
            # On white, not transparent: browsers blend the colour of transparent pixels into the
            # edges when they scale a sprite, which drew dark fringes round the products
            sheet = Image.new("RGB", (TILE * SHEET, TILE * SHEET), "white")
        cell = n % per
        thumb = Image.open(io.BytesIO(png)).convert("RGBA").resize((TILE, TILE), Image.LANCZOS)
        sheet.paste(thumb, ((cell % SHEET) * TILE, (cell // SHEET) * TILE), thumb)
        r["sprite"] = [n // per, cell]
        n += 1
    if sheet:
        sheet.save(folder / f"sheet-{(n - 1) // per}.webp", quality=85, method=6)
    (OUT / "catalogue.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(len(rows), "products,", n, "thumbnails,", (n + per - 1) // per, "sheets")


if __name__ == "__main__":
    if sys.argv[1] == "--catalogue":
        write_catalogue()
    else:
        main(sys.argv[1])
        write_catalogue()
