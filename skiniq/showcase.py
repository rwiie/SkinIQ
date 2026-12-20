"""Content for the home page: the skin types, the routine steps and some catalogue products.

Everything here comes from the knowledge bases the pipeline already uses, so the home page
and the results never disagree.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache

from skiniq.config import SKIN_TYPES
from skiniq.explain import STEP_PURPOSE, step_label
from skiniq.recommender import FORMULATION_FUNCTIONS
from skiniq.pipeline import EVENING, FREQUENCY, MORNING
from skiniq.product_images import SOURCE_NAME, product_image
from skiniq.products import ingredient_info, load_products
from skiniq.questionnaire import SKIN_TYPE_MEANING, SKIN_TYPE_SUMMARY


# Order of the home page's bands: from the oiliest to the most balanced
SKIN_TYPE_ORDER = ("oily", "dry", "combination", "normal")


def skin_types() -> list[dict]:
    """Each skin type with a one-line summary and what it means for a routine."""
    return [{"key": k, "label": k.capitalize(), "summary": SKIN_TYPE_SUMMARY[k], "text": SKIN_TYPE_MEANING[k]}
            for k in SKIN_TYPE_ORDER]


def routine_steps(routine: str) -> list[dict]:
    """The steps of the morning or evening routine, in order, with what each is for."""
    steps = {"morning": MORNING, "evening": EVENING}[routine]
    return [{"step": s, "label": step_label(routine, s), "purpose": STEP_PURPOSE[s], "frequency": FREQUENCY[(routine, s)]}
            for s in steps]


def _shuffle_key(title: str) -> str:
    # A fixed pseudo-random order, so the same products show every time without favouring a brand.
    return hashlib.sha1(title.encode("utf-8")).hexdigest()


@lru_cache(maxsize=4)
def sample_products(per_step: int = 2, steps: tuple[str, ...] = MORNING) -> tuple[dict, ...]:
    """A few catalogue products with photos for each step, from different brands."""
    out: list[dict] = []
    brands: set[str] = set()
    for step in steps:
        candidates = sorted((p for p in load_products() if p.step == step), key=lambda p: _shuffle_key(p.title))
        picked = 0
        for p in candidates:
            if picked == per_step:
                break
            image = product_image(p.brand, p.name)
            if not image or p.brand in brands:
                continue
            brands.add(p.brand)
            out.append({"brand": p.brand, "name": p.name, "step": step, "step_label": step_label("morning", step),
                        "photo_url": image["image_url"], "page_url": image["page_url"]})
            picked += 1
    return tuple(out)


# The dataset's categories (data/raw/products.csv) in plain words, in routine order
CATEGORY_LABELS = {
    "First-based Cleansing Product": "Oil cleanser",
    "Second-based Cleansing Product": "Cleanser",
    "Exfoliation": "Exfoliator",
    "Wash-off Mask": "Wash-off mask",
    "Hydrating & Soothing Toner": "Toner",
    "Essence": "Essence",
    "Serum, Ampoules, Spot Treatment": "Serum / ampoule",
    "Sheet Mask": "Sheet mask",
    "Eye Mask": "Eye mask",
    "Moisturizer": "Moisturizer",
    "SPF": "Sunscreen",
    "Sleeping Mask": "Sleeping mask",
}


# Base ingredients nearly every product has; they say little about what a product is for
BASE_FUNCTIONS = FORMULATION_FUNCTIONS | {"humectant", "emollient", "occlusive"}
BASE_INGREDIENTS = {"Glycerin"}


def _actives(ingredients: tuple[str, ...], limit: int = 3) -> list[str]:
    """The first few ingredients that do something for the skin (not the base: water, glycols, oils,
    thickeners, preservatives), in label order."""
    out = []
    for name in ingredients:
        if name in BASE_INGREDIENTS:
            continue
        for row in ingredient_info(name):
            if any(f not in BASE_FUNCTIONS for f in row.functions) and name not in out:
                out.append(name)
                break
        if len(out) == limit:
            break
    return out


@lru_cache(maxsize=1)
def catalogue() -> tuple[dict, ...]:
    """Every catalogue product for the products page, in routine order, then by brand and name."""
    order = {c: i for i, c in enumerate(CATEGORY_LABELS)}
    rows = []
    for p in sorted(load_products(), key=lambda p: (order.get(p.category, 99), p.brand.lower(), p.name.lower())):
        image = product_image(p.brand, p.name) or {}
        rows.append({"id": p.id, "brand": p.brand, "name": p.name,
                     "category": CATEGORY_LABELS.get(p.category, p.category), "step": p.step,
                     "key_ingredients": _actives(p.ingredients),
                     "photo_url": image.get("image_url"), "page_url": image.get("page_url")})
    return tuple(rows)


def showcase() -> dict:
    """Everything the home page shows, as JSON-ready data."""
    return {
        "skin_types": skin_types(),
        "routine": {"morning": routine_steps("morning"), "evening": routine_steps("evening")},
        "products": list(sample_products()),
        "categories": list(CATEGORY_LABELS.values()),
        "photo_source_name": SOURCE_NAME,
    }
