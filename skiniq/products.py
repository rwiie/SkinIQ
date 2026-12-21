"""Korean skincare product catalogue: cleaning and ingredient detection.

Source: data/raw/products.csv (brand, product, category, ingredients, afterUse).
Cleaning: drop products without ingredients, exact duplicates and the empty column.

Ingredient groups are detected per ingredient (not by substring of the whole list), so
"citric acid" (a pH adjuster in most formulas) is not counted as an exfoliating acid
and plant carrier oils are not counted as essential oils.

The afterUse tags come from an ingredient checker: positive tags (e.g. "Acne Fighting")
and warnings (e.g. "Acne Trigger", "Irritating", and "Rosacea"/"Eczema" meaning "may
aggravate") are triggered by single ingredients, so they are used as soft signals.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import csv

from skiniq.config import DATA_DIR

PRODUCTS_CSV = DATA_DIR / "raw" / "products.csv"

# Dataset category -> routine step (the author's categories, data/raw/products.csv)
ROUTINE_STEP = {
    "First-based Cleansing Product": "first_cleanser",   # oil / balm cleanser: removes makeup, night only
    "Second-based Cleansing Product": "cleanser",        # water-based cleanser: morning and night
    "Exfoliation": "exfoliator",
    "Hydrating & Soothing Toner": "toner",
    "Essence": "essence",
    "Serum, Ampoules, Spot Treatment": "treatment",
    "Moisturizer": "moisturizer",
    "SPF": "sunscreen",
    "Sheet Mask": "sheet_mask",
    "Eye Mask": "eye_mask",
    "Wash-off Mask": "exfoliator",                      # one night step: exfoliation / wash-off mask
    "Sleeping Mask": "sleeping_mask",
}

KNOWLEDGE_DIR = DATA_DIR / "knowledge"
ALIASES_CSV = KNOWLEDGE_DIR / "ingredient_aliases.csv"
FUNCTIONS_CSV = KNOWLEDGE_DIR / "ingredient_functions.csv"
_PERCENT = re.compile(r"\s*\d+(\.\d+)?\s*%.*$")


@dataclass(frozen=True)
class IngredientRule:
    """One row of the ingredient-function mapping table (proposal Table 3.5.2.2)."""

    ingredient: str
    pattern: re.Pattern
    group: str
    functions: tuple[str, ...]
    concerns: tuple[str, ...]
    source: str


def read_csv(path: str | Path) -> list[dict[str, str]]:
    """Rows of a CSV file as dicts of strings (empty cells are ""). The standard library's csv module
    rather than pandas: the server only reads three small tables, and pandas alone costs ~80 MB."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=1)
def load_aliases(path: str | Path = ALIASES_CSV) -> dict[str, str]:
    return {r["variant"].strip().lower(): r["standard_name"].strip() for r in read_csv(path)}


@lru_cache(maxsize=1)
def load_ingredient_table(path: str | Path = FUNCTIONS_CSV) -> tuple[IngredientRule, ...]:
    return tuple(
        IngredientRule(r["ingredient"], re.compile(r["pattern"]), r["group"],
                       tuple(f for f in r["functions"].split("|") if f), tuple(c for c in r["concerns"].split("|") if c),
                       r["source"])
        for r in read_csv(path)
    )


def standardize(name: str) -> str:
    """Standard ingredient name (proposal Table 3.5.2.1): strip concentrations and map
    common or non-INCI names to their INCI name, e.g. 'Vitamin C' -> 'Ascorbic Acid',
    'Salicylic Acid 2%' -> 'Salicylic Acid', 'Aqua' -> 'Water'."""
    clean = _PERCENT.sub("", name).strip(" .*")
    clean = re.sub(r"\s+", " ", clean)
    aliases = load_aliases()
    key = clean.lower()
    if key in aliases:
        return aliases[key]
    if "(" in key:  # e.g. "Fragrance (Parfum)", "Water (Aqua)"
        outer, inner = key.split("(", 1)
        standards = {s.lower(): s for s in aliases.values()}
        for part in (outer.strip(), inner.strip(" )")):
            if part in aliases:
                return aliases[part]
            if part in standards:
                return standards[part]
    return clean


def ingredient_info(name: str) -> list[IngredientRule]:
    """Rows of the mapping table that match one (standardized) ingredient."""
    low = name.lower()
    return [r for r in load_ingredient_table() if r.pattern.search(low)]


def _group_patterns() -> dict[str, list[re.Pattern]]:
    groups: dict[str, list[re.Pattern]] = {}
    for r in load_ingredient_table():
        if r.group:
            groups.setdefault(r.group, []).append(r.pattern)
    return groups


EXFOLIANT_GROUPS = ("aha", "bha", "pha")
# Physical scrubs are named as such; peeling gels (cellulose roll-off) and clay masks are gentler
_SCRUB_NAME = re.compile(r"\b(scrub|polish(er)?|crunch)\b", re.IGNORECASE)


def exfoliation_strength(product: "Product") -> tuple[str, str]:
    """('strong' | 'gentle', what makes it so) for an exfoliating product.

    Strong: an AHA or BHA (exfoliating acids that penetrate deeper and irritate more) or a
    physical scrub. Gentle: PHA only (larger molecules, less irritating), or no exfoliating
    acid (peeling gels, enzyme and clay products). Concentrations are rarely listed, so this
    is a rough guide, not a measurement.
    """
    acids = [g for g in ("aha", "bha") if g in product.groups]
    if acids:
        names = [n for g in acids for n in product.matching(g)]
        return "strong", "exfoliating acid: " + ", ".join(dict.fromkeys(names))
    if _SCRUB_NAME.search(product.name):
        return "strong", "physical scrub"
    if "pha" in product.groups:
        return "gentle", "PHA: " + ", ".join(product.matching("pha"))
    return "gentle", "no exfoliating acid, e.g. a clay, enzyme or peeling-gel product"


@dataclass(frozen=True)
class Product:
    id: int
    brand: str
    name: str
    category: str
    step: str
    ingredients: tuple[str, ...]
    tags: frozenset[str]
    groups: frozenset[str] = field(default_factory=frozenset)
    functions: frozenset[str] = field(default_factory=frozenset)
    concerns: frozenset[str] = field(default_factory=frozenset)  # concerns its ingredients address

    def has(self, group: str) -> bool:
        return group in self.groups

    def matching(self, group: str) -> list[str]:
        """Ingredients of this product in a group (for explanations)."""
        patterns = _group_patterns()[group]
        return [i for i in self.ingredients if any(rx.search(i.lower()) for rx in patterns)]

    def with_function(self, function: str) -> list[str]:
        """Ingredients of this product with a function, e.g. 'humectant' (for explanations)."""
        return [i for i in self.ingredients if any(function in r.functions for r in ingredient_info(i))]

    def containing(self, term: str) -> list[str]:
        """Ingredients whose (standardised) name contains `term`, e.g. 'paraben' -> 'Methylparaben'."""
        t = standardize(term).lower()
        if not t:
            return []
        forms = {t, t[:-1]} if t.endswith("s") and len(t) > 4 else {t}  # "parabens" -> "paraben"
        return [i for i in self.ingredients if any(f in i.lower() for f in forms)]

    @property
    def exfoliants(self) -> list[str]:
        return [g for g in EXFOLIANT_GROUPS if g in self.groups]

    @property
    def title(self) -> str:
        return f"{self.brand} {self.name}"


def split_ingredients(text: str) -> tuple[str, ...]:
    """Split on commas (keeping '1,2-Hexanediol' whole) and standardize each name."""
    parts = re.split(r"(?<!\d),|,(?!\d)", text)  # keep "1,2-Hexanediol" whole
    names = (standardize(p) for p in parts if p.strip())
    return tuple(dict.fromkeys(n for n in names if n))  # drop duplicates, keep order


def ingredient_groups(ingredients: tuple[str, ...]) -> frozenset[str]:
    return frozenset(r.group for i in ingredients for r in ingredient_info(standardize(i)) if r.group)


def ingredient_functions(ingredients: tuple[str, ...]) -> tuple[frozenset[str], frozenset[str]]:
    """(functions, concerns) of a product's ingredients from the mapping table."""
    rows = [r for i in ingredients for r in ingredient_info(standardize(i))]
    return frozenset(f for r in rows for f in r.functions), frozenset(c for r in rows for c in r.concerns)


def clean_catalogue(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Catalogue rows with brand, product and category trimmed, without rows that have no
    ingredients, and without repeated brand + product pairs (the first one is kept)."""
    out, seen = [], set()
    for r in rows:
        r = {k: v for k, v in r.items() if k and not k.startswith("Unnamed")}
        for col in ("brand", "product", "category"):
            r[col] = r[col].strip()
        if not r["ingredients"].strip() or (r["brand"], r["product"]) in seen:
            continue
        seen.add((r["brand"], r["product"]))
        out.append(r)
    return out


@lru_cache(maxsize=4)
def load_products(path: str | Path = PRODUCTS_CSV) -> tuple[Product, ...]:
    products = []
    for i, r in enumerate(clean_catalogue(read_csv(path))):
        ingredients = split_ingredients(r["ingredients"])
        functions, concerns = ingredient_functions(ingredients)
        products.append(Product(
            id=i,
            brand=r["brand"],
            name=r["product"],
            category=r["category"],
            step=ROUTINE_STEP.get(r["category"], "other"),
            ingredients=ingredients,
            tags=frozenset(t.strip() for t in r["afterUse"].split(",") if t.strip()),
            groups=ingredient_groups(ingredients),
            functions=functions,
            concerns=concerns,
        ))
    return tuple(products)
