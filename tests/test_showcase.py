"""Home page content (skiniq.showcase)."""

from skiniq.config import SKIN_TYPES
from skiniq.explain import STEP_LABELS, STEP_PURPOSE
from skiniq.pipeline import EVENING, MORNING
from skiniq.showcase import routine_steps, sample_products, showcase, skin_types


def test_every_skin_type_has_text():
    types = skin_types()
    assert [t["key"] for t in types] == list(SKIN_TYPES)
    assert all(t["text"] and t["label"] for t in types)


def test_every_step_has_a_purpose():
    assert set(STEP_PURPOSE) == set(STEP_LABELS)


def test_routine_steps_follow_the_pipeline_order():
    assert [s["step"] for s in routine_steps("morning")] == list(MORNING)
    assert [s["step"] for s in routine_steps("evening")] == list(EVENING)
    assert all(s["frequency"] for s in routine_steps("evening"))


def test_sample_products_have_photos_and_distinct_brands():
    products = sample_products()
    assert products, "the catalogue should have products with photos"
    assert all(p["photo_url"].startswith("https://") for p in products)
    brands = [p["brand"] for p in products]
    assert len(brands) == len(set(brands))
    assert {p["step"] for p in products} <= set(MORNING)
    assert sample_products() == products  # same products every time


def test_showcase_shape():
    s = showcase()
    assert set(s) == {"skin_types", "routine", "products"}
    assert set(s["routine"]) == {"morning", "evening"}
