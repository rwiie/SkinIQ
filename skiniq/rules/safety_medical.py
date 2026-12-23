"""Safety & Medical Constraint KB (proposal Table 3.6.3).

Hard exclusions for pregnancy, ingredients the user asked to avoid, and known medical
skin conditions; cautions for sensitive skin. The S2 rules follow questionnaire Section D
(ingredient preferences & restrictions): avoided ingredients are excluded, preferred ones
only raise a product's score, so a safety exclusion always wins over a preference.
"""

from __future__ import annotations

from skiniq.rules.base import Action, Rule, ingredient_list

KB = "safety_medical"

# Questionnaire Q13 option -> ingredient group
AVOID_GROUPS = {
    "fragrance": "fragrance",
    "alcohol": "drying_alcohol",
    "essential_oils": "essential_oil",
    "retinol": "retinoid",
    "salicylic_acid": "bha",
    "chemical_sunscreens": "chemical_filter",
}
AVOID_LABELS = {
    "fragrance": "fragrance", "alcohol": "drying alcohol", "essential_oils": "essential oils",
    "retinol": "retinoids", "salicylic_acid": "salicylic acid / BHA", "chemical_sunscreens": "chemical UV filters",
}
# Questionnaire Q12 option -> ingredient names (matched within each ingredient, after standardizing)
PREFER_TERMS = {
    "niacinamide": ("niacinamide",),
    "hyaluronic_acid": ("hyaluron",),
    "centella": ("centella", "madecassoside", "asiaticoside"),
    "ceramides": ("ceramide",),
    "vitamin_c": ("ascorbic acid", "ascorbyl", "ascorbate"),
    "snail_mucin": ("snail secretion filtrate", "snail mucin"),
    "green_tea": ("camellia sinensis leaf", "green tea"),
    "panthenol": ("panthenol",),
    "propolis": ("propolis",),
}
PREFER_LABELS = {
    "niacinamide": "niacinamide", "hyaluronic_acid": "hyaluronic acid", "centella": "centella asiatica (cica)",
    "ceramides": "ceramides", "vitamin_c": "vitamin C", "snail_mucin": "snail mucin", "green_tea": "green tea",
    "panthenol": "panthenol", "propolis": "propolis",
}
PREFERENCE_REASON = ": your ingredient preferences"   # explain.py merges these into one bullet
PREFER_WEIGHT = 0.25  # per preferred ingredient found; adds 0.125 to the ranking score (RULE_SCORE_WEIGHT 0.5)
ECZEMA_LIKE = ("eczema", "dermatitis", "seborrheic_dermatitis", "psoriasis")


def _avoid_rule(option: str) -> Rule:
    group = AVOID_GROUPS[option]
    return Rule(
        id=f"S2_avoid_{option}",
        kb=KB,
        description=f"User avoids {AVOID_LABELS[option]} -> exclude products containing it",
        applies=lambda u, o=option: o in u.avoid_ingredients,
        matches=lambda p, u, g=group: p.has(g),
        action=Action.EXCLUDE,
        source="User preference (questionnaire Q13)",
        reason=lambda p, u, o=option, g=group: (
            f"Contains {AVOID_LABELS[o]} ({ingredient_list(p, g)}), which you asked to avoid"),
    )


_IRRITANTS = (("fragrance", "fragrance"), ("essential_oil", "essential oils"), ("drying_alcohol", "drying alcohol"))


def _irritants(p) -> str:
    """Name only the irritant groups the product contains, e.g. "fragrance and drying alcohol"."""
    names = [name for group, name in _IRRITANTS if p.has(group)]
    if len(names) <= 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def _aggravated(p, u) -> list[str]:
    """The user's conditions this product is flagged for: its "Rosacea" tag covers rosacea, its
    "Eczema" tag the eczema-like conditions (e.g. ["eczema", "seborrheic dermatitis"])."""
    return [c.replace("_", " ") for c in u.medical_conditions
            if (c == "rosacea" and "Rosacea" in p.tags) or (c in ECZEMA_LIKE and "Eczema" in p.tags)]


def and_list(items: list[str]) -> str:
    """"a", "a and b", "a, b and c"."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _soothing(p) -> str:
    """Name what the product has: centella soothes, ceramides repair the barrier."""
    if p.has("centella") and p.has("ceramide"):
        return "Contains centella asiatica (cica) to soothe and ceramides to repair the skin barrier"
    if p.has("centella"):
        return "Contains centella asiatica (cica), which soothes the skin"
    if p.has("ceramide"):
        return "Contains ceramides, which repair the skin barrier"
    return "Contains ingredients that reduce irritation"


def _found(p, terms) -> list[str]:
    return list(dict.fromkeys(i for t in terms for i in p.containing(t)))


def _prefer_rule(option: str) -> Rule:
    terms = PREFER_TERMS[option]
    return Rule(
        id=f"S2_prefer_{option}",
        kb=KB,
        description=f"User prefers {PREFER_LABELS[option]} -> rank products containing it higher",
        applies=lambda u, o=option: o in u.prefer_ingredients,
        matches=lambda p, u, t=terms: bool(_found(p, t)),
        action=Action.PREFER, weight=PREFER_WEIGHT,
        source="User preference (questionnaire Q12)",
        reason=lambda p, u, o=option: f"Contains {_cap(PREFER_LABELS[o])}{PREFERENCE_REASON}",
    )


RULES: list[Rule] = [
    Rule(
        "S1_pregnancy_retinoid", KB,
        "Pregnant or breastfeeding -> exclude retinoids",
        applies=lambda u: u.pregnant,
        matches=lambda p, u: p.has("retinoid"),
        action=Action.EXCLUDE,
         source="Bozzo et al. (2011); Kaplan et al. (2015)",
        reason=lambda p, u: f"Contains a retinoid ({ingredient_list(p, 'retinoid')}), not advised during pregnancy or breastfeeding",
    ),
    Rule(
        "S1_pregnancy_hydroquinone", KB,
        "Pregnant or breastfeeding -> exclude hydroquinone",
        applies=lambda u: u.pregnant,
        matches=lambda p, u: p.has("hydroquinone"),
        action=Action.EXCLUDE,
         source="Bozzo et al. (2011)",
        reason="Contains hydroquinone, not advised during pregnancy or breastfeeding",
    ),
    Rule(
        "S1_pregnancy_bha", KB,
        "Pregnant or breastfeeding -> caution for salicylic acid / BHA",
        applies=lambda u: u.pregnant,
        matches=lambda p, u: p.has("bha"),
        action=Action.CAUTION, weight=-0.15,
         source="Precaution (Bialas et al., 2023; Vinardell, 2015)",
        reason=lambda p, u: f"Contains {ingredient_list(p, 'bha')}; check with your doctor before using BHA during pregnancy",
    ),
    *[_avoid_rule(o) for o in AVOID_GROUPS],
    Rule(
        "S2_avoid_custom", KB,
        "User typed other ingredients to avoid (Q13 'Other') -> exclude products containing them",
        applies=lambda u: bool(u.avoid_custom),
        matches=lambda p, u: any(p.containing(t) for t in u.avoid_custom),
        action=Action.EXCLUDE,
        source="User preference (questionnaire Q13, 'Other'); names standardized with the ingredient alias table",
        reason=lambda p, u: "Contains " + ", ".join(
            dict.fromkeys(i for t in u.avoid_custom for i in p.containing(t))) + ", which you asked to avoid",
    ),
    *[_prefer_rule(o) for o in PREFER_TERMS],
    Rule(
        "S2_prefer_custom", KB,
        "User typed ingredients they prefer (Q12 'Other') -> rank products containing them higher",
        applies=lambda u: bool(u.prefer_custom),
        matches=lambda p, u: bool(_found(p, u.prefer_custom)),
        action=Action.PREFER, weight=PREFER_WEIGHT,
        source="User preference (questionnaire Q12, 'Other'); names standardized with the ingredient alias table",
        reason=lambda p, u: f"Contains {and_list([t for t in u.prefer_custom if p.containing(t)])}{PREFERENCE_REASON}",
    ),
    Rule(
        "S3_medical_fragrance", KB,
        "Rosacea, eczema, psoriasis, dermatitis or another reported condition -> exclude fragrance and essential oils",
        applies=lambda u: bool(u.medical_conditions),
        matches=lambda p, u: p.has("fragrance") or p.has("essential_oil"),
        action=Action.EXCLUDE,
         source="Hakulinen (2025); Schachner et al. (2023)",
        reason=lambda p, u: (
            "Contains fragrance or essential oils, a common trigger for "
            + ", ".join(c.replace("_", " ") for c in u.medical_conditions)),
    ),
    Rule(
        "S3_medical_aggravates", KB,
        "Rosacea or eczema-type condition -> caution for products flagged as aggravating it",
        applies=lambda u: bool(u.medical_conditions),
        matches=lambda p, u: bool(_aggravated(p, u)),
        action=Action.CAUTION, weight=-0.25,
         source="Product dataset tags",
        reason=lambda p, u: f"Contains ingredients flagged as possibly aggravating {and_list(_aggravated(p, u))}",
    ),
    Rule(
        "S4_sensitive_irritating", KB,
        "Sensitive skin -> caution for products flagged as irritating",
        applies=lambda u: u.is_sensitive,
        matches=lambda p, u: "Irritating" in p.tags,
        action=Action.CAUTION, weight=-0.2,
         source="Product dataset tags",
        reason="Contains ingredients flagged as potentially irritating for sensitive skin",
    ),
    Rule(
        "S4_sensitive_fragrance", KB,
        "Sensitive skin -> caution for fragrance, essential oils and drying alcohol",
        applies=lambda u: u.is_sensitive and not u.medical_conditions,
        matches=lambda p, u: p.has("fragrance") or p.has("essential_oil") or p.has("drying_alcohol"),
        action=Action.CAUTION, weight=-0.15,
         source="Hakulinen (2025); Schachner et al. (2023)",
        reason=lambda p, u: f"Contains {_irritants(p)}, which can irritate sensitive skin",
    ),
    Rule(
        "S4_sensitive_soothing", KB,
        "Sensitive skin -> prefer soothing, barrier-repairing products",
        applies=lambda u: u.is_sensitive,
        matches=lambda p, u: "Reduces Irritation" in p.tags or p.has("centella") or p.has("ceramide"),
        action=Action.PREFER, weight=0.1,
         source="Schachner et al. (2023); product dataset tags",
        reason=lambda p, u: _soothing(p),
    ),
]
