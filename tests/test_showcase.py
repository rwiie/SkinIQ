"""Home page content (skiniq.showcase)."""

from skiniq.config import SKIN_TYPES
from skiniq.explain import STEP_LABELS, STEP_PURPOSE
from skiniq.pipeline import EVENING, MORNING
from skiniq.products import ROUTINE_STEP, load_products
from skiniq.showcase import BASE_INGREDIENTS, CATEGORY_LABELS, catalogue, routine_steps, sample_products, showcase, skin_types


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
    assert set(s) == {"skin_types", "routine", "products", "categories", "photo_source_name"}
    assert s["categories"] == list(CATEGORY_LABELS.values())
    assert set(s["routine"]) == {"morning", "evening"}


def test_every_dataset_category_has_a_label():
    assert set(CATEGORY_LABELS) == set(ROUTINE_STEP)


def test_catalogue_lists_every_product_in_routine_order():
    rows = catalogue()
    assert len(rows) == len(load_products())
    order = list(CATEGORY_LABELS.values())
    positions = [order.index(r["category"]) for r in rows]
    assert positions == sorted(positions)
    assert len({r["id"] for r in rows}) == len(rows)


def test_catalogue_key_ingredients_skip_the_base():
    rows = catalogue()
    assert all(len(r["key_ingredients"]) <= 3 for r in rows)
    assert not any(i in BASE_INGREDIENTS or i.endswith(" Glycol") for r in rows for i in r["key_ingredients"])
    assert sum(1 for r in rows if r["key_ingredients"]) > 0.9 * len(rows)


def test_catalogue_photos_are_links_or_missing():
    rows = catalogue()
    assert all(r["photo_url"] is None or r["photo_url"].startswith("https://") for r in rows)
    assert sum(1 for r in rows if r["photo_url"]) > 1000


def test_brand_band_has_one_product_with_a_photo_per_brand():
    from skiniq.product_images import product_image
    from skiniq.products import load_products
    from skiniq.showcase import brand_band
    band = brand_band()
    brands = [p["brand"] for p in band]
    assert len(brands) == len(set(brands))                          # one product per brand
    with_photo = {p.brand for p in load_products() if product_image(p.brand, p.name)}
    assert set(brands) == with_photo                                  # every brand that has a photo
    assert brands == sorted(brands, key=str.lower)                    # alphabetical
    assert all(p["photo_url"] and p["category"] in CATEGORY_LABELS.values() for p in band)
    assert showcase()["products"] == list(band)


def test_brand_band_picks_name_real_products_with_photos():
    from skiniq.product_images import product_image
    from skiniq.products import load_products
    from skiniq.showcase import BRAND_BAND_PICKS, brand_band
    names = {(p.brand, p.name) for p in load_products()}
    for brand, name in BRAND_BAND_PICKS.items():
        assert (brand, name) in names, (brand, name)
        assert product_image(brand, name), (brand, name)
    shown = {p["brand"]: p["name"] for p in brand_band()}
    assert all(shown[b] == n for b, n in BRAND_BAND_PICKS.items())
