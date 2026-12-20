"""Content for the home page: the skin types, the routine steps and some catalogue products.

Everything here comes from the knowledge bases the pipeline already uses, so the home page
and the results never disagree.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache

from skiniq.config import SKIN_TYPES
from skiniq.explain import STEP_PURPOSE, step_label
from skiniq.pipeline import EVENING, FREQUENCY, MORNING
from skiniq.product_images import product_image
from skiniq.products import load_products
from skiniq.questionnaire import SKIN_TYPE_MEANING


def skin_types() -> list[dict]:
    """Each skin type with what it means for a routine."""
    return [{"key": k, "label": k.capitalize(), "text": SKIN_TYPE_MEANING[k]} for k in SKIN_TYPES]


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


def showcase() -> dict:
    """Everything the home page shows, as JSON-ready data."""
    return {
        "skin_types": skin_types(),
        "routine": {"morning": routine_steps("morning"), "evening": routine_steps("evening")},
        "products": list(sample_products()),
    }
