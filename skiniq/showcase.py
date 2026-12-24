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
from skiniq.product_images import SOURCE_NAME, product_image, product_page
from skiniq.products import ingredient_info, load_products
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


# The moving band of product photos on the home page shows one product from every brand that has a photo.
# The client picks which product stands for each brand (brand -> exact product name, as in the catalogue);
# a brand with no pick here shows its first product with a photo, in a fixed shuffled order.
BRAND_BAND_PICKS: dict[str, str] = {
    "A'Pieu": "Pure Pine Bud Cleansing Water",
    "Abib": "Sedum Hyaluron Crème Hydrating Pot",
    "Acwell": "Real Aqua Balancing Ampoule",
    "AHC Beauty": "Hyaluronic Dewy Radiance Toner",
    "AMOREPACIFIC": "Moisture Plumping Nectar Cream",
    "AMPLE:N": "Purifying Shot Toner",
    "Anua": "Heartleaf 77% Clear Pad",
    "APLB": "Aloe Propolis Soothing Gel Moisture Cream",
    "ATOPALM": "Real Barrier Extreme Cream Mask",
    "Banila Co": "Dear Hydration Boosting Cream",
    "Beauty of Joseon": "Glow Deep Serum: Rice + Arbutin",
    "Benton": "Deep Green Tea Cleansing Foam",
    "Bonajour": "Green Tea Water Bomb",
    "By WishTrend": "Green Tea & Enzyme Powder Wash",
    "Celimax": "Baking Soda Deep Pore Foam Cleansing",
    "Cell Fusion C": "Moisture Gel Oint",
    "CNP Laboratory": "Cleansing Perfecta",
    "Cos De BAHA": "Arbutin Niacinamide",
    "COSRX": "Hyaluronic Acid Intensive Cream",
    "D'Alba": "Peptide No Sebum Mild Gel Cleanser",
    "Dear, Klairs": "Daily Skin Softening Water",
    "DEWYTREE": "Cica 100 Essence",
    "Donginbi": "Red Ginseng Daily Defense Essence EX",
    "Dr. Althea": "Natural Brightening Velvet Mask",
    "Dr. Jart+": "Vital Hydra Solution™ Biome Water Cream",
    "Dr.Ceuracle": "New Vegan Kombucha Tea Gel Cream",
    "Espoir": "Water Splash Sun Cream SPF50+PA+++",
    "Etude House": "Moistfull Collagen Toner",
    "Face Republic": "AHA/BHA Toner",
    "Goodal": "Apple AHA Clearing Toner Pads",
    "Haruharu Wonder": "Black Rice Hyaluronic Toner",
    "Hera": "Sun Mate Airy Sun Milk SPF 50+ / PA++++",
    "Holika Holika": "Aloe Soothing Essence 80% Moist Cream",
    "I'm from": "Licorice Soothing Ampoule",
    "innisfree": "Green Tea Balancing Cream",
    "Iope": "Bio Essence Intensive Conditioning",
    "Isa Knox": "LXNEW Platinum Sculpting Oil Serum",
    "Isntree": "Real Mugwort Clay Mask",
    "iUNIK": "Centella Calming Gel Cream",
    "JUMISO": "All Day Vitamin Pure C 5.5 Glow Serum",
    "KAHI": "Wrinkle Bounce Collagen Mist Ampoule",
    "KAINE": "Green Calm Aqua Cream",
    "Krave Beauty": "Great Barrier Relief",
    "Laneige": "Glowy Makeup Serum",
    "Mamonde": "Probiotics Ceramide Skin Softener",
    "Mary & May": "6 Peptide Complex Serum",
    "MEDI-PEEL": "Bakuchiol Miracle Firming Ampoule",
    "Mediheal": "Tea Tree Biome Blemish Cica Cream",
    "Missha": "Time Revolution Night Repair Ampoule 5x",
    "Mixsoon": "Master Gentle Recipe Foam Cleanser",
    "Mizon": "Cicaluronic Non-Nano Sunblock SPF 50+ PA+++",
    "Nature Republic": "Good Skin AHA Peeling Ampoule",
    "Neogen": "Sur.Medic+ Azulene Soothing pH Cleanser",
    "Numbuzin": "Toner Makeup Boosting",
    "Papa Recipe": "Eggplant Clearing Mud Cream Mask",
    "Peach & Lily": "Peptide Pro Firming Moisturizer",
    "PURITO": "DermHA-3 Liquid",
    "Pyunkang Yul": "Black Tea Time Reverse Eye Patch",
    "Real Barrier": "Extreme Essence Toner",
    "Round Lab": "1025 Dokdo Cleanser",
    "Rovectin": "Cica Care Clearing Ampoule",
    "Sioris": "Cleanse Me Softly Milk Cleanser",
    "Skin&Lab": "Red Serum",
    "SKIN1004": "Hyalu-Cica First Ampoule",
    "Skinfood": "Carrot Carotene Calming Water Pad",
    "Some By Mi": "AHA, BHA, PHA, Calming Truecica Micellar Cleansing Water",
    "Sulwhasoo": "First Care Activating Serum",
    "The History of Whoo": "Cheongidan Radiant Cleansing Foam",
    "Tocobo": "Cotton Soft Sun Stick SPF50+ PA++++",
    "Torriden": "Balanceful Cica Cream",
}


@lru_cache(maxsize=1)
def brand_band() -> tuple[dict, ...]:
    """One product with a photo per brand, brands in alphabetical order, for the home page's moving band."""
    by_brand: dict[str, list] = {}
    for p in sorted(load_products(), key=lambda p: _shuffle_key(p.title)):
        by_brand.setdefault(p.brand, []).append(p)
    out: list[dict] = []
    for brand in sorted(by_brand, key=str.lower):
        products = by_brand[brand]
        pick = BRAND_BAND_PICKS.get(brand)
        ordered = sorted(products, key=lambda p: p.name != pick) if pick else products
        for p in ordered:
            image = product_image(p.brand, p.name)
            if image:
                out.append({"brand": p.brand, "name": p.name, "step": p.step, "step_label": step_label("morning", p.step),
                            "category": CATEGORY_LABELS.get(p.category, p.category),
                            "photo_url": image["image_url"], "page_url": image["page_url"]})
                break
    return tuple(out)


# The dataset's categories (data/raw/products.csv) in plain words, in routine order
CATEGORY_LABELS = {
    "First-based Cleansing Product": "First cleanser",
    "Second-based Cleansing Product": "Second cleanser",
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
                     "photo_url": image.get("image_url"), "page_url": product_page(p.brand, p.name)})
    return tuple(rows)


def showcase() -> dict:
    """Everything the home page shows, as JSON-ready data."""
    return {
        "skin_types": skin_types(),
        "routine": {"morning": routine_steps("morning"), "evening": routine_steps("evening")},
        "products": list(brand_band()),
        "categories": list(CATEGORY_LABELS.values()),
        "photo_source_name": SOURCE_NAME,
    }
