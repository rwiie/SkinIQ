"""Explanations (XAI) for the skin analysis and every recommended product (proposal 3.6.5).

All text is built from the data that produced the decision, so each explanation is
faithful to the system: questionnaire answers behind the skin type, the photo or
questionnaire evidence behind each concern, the ingredients and functions behind each
product match, and the knowledge-base rules that fired.
"""

from __future__ import annotations

from skiniq.age_guidance import age_guidance
from skiniq.fusion import KNOWN_CONDITION_SCORE, USCE
from skiniq.product_images import product_image, product_page
from skiniq.products import Product, ingredient_info
from skiniq.recommender import CONCERN_EXTRA, FORMULATION_FUNCTIONS, Recommendation, query_terms
from skiniq.questionnaire import QUESTIONS_BY_ID
from skiniq.rules.safety_medical import CONDITION_AVOID, CONDITION_EXCLUDE_ITEMS, PREFERENCE_REASON, and_list

CONCERN_LABELS = {
    "acne": "acne", "blackheads": "blackheads", "hyperpigmentation": "dark spots / hyperpigmentation",
    "redness": "redness", "enlarged_pores": "enlarged pores", "wrinkles": "fine lines and wrinkles",
    "dryness": "dryness", "oiliness": "oiliness", "sensitivity": "sensitivity", "sun_damage": "sun damage",
}
FUNCTION_LABELS = {
    "exfoliant": "exfoliates", "gentle_exfoliant": "gently exfoliates", "acne_control": "fights acne",
    "pore_clearing": "clears pores", "anti_aging": "anti-aging", "brightening": "brightens",
    "hydration": "hydrates", "humectant": "draws in moisture", "barrier_repair": "repairs the skin barrier",
    "soothing": "soothes", "anti_inflammatory": "calms inflammation", "sebum_regulation": "controls oil",
    "antioxidant": "antioxidant", "collagen_support": "supports collagen", "emollient": "softens",
    "occlusive": "locks in moisture", "uv_filter": "UV protection", "oil_absorbing": "absorbs oil",
    "plumping": "plumps", "repair": "repairs",
}
STEP_LABELS = {
    "first_cleanser": "First cleanser", "cleanser": "Second cleanser", "exfoliator": "Exfoliator / wash-off mask",
    "toner": "Toner", "essence": "Essence", "treatment": "Serum / ampoule / spot treatment",
    "moisturizer": "Moisturizer", "sunscreen": "Sunscreen", "sheet_mask": "Sheet mask", "eye_mask": "Eye mask",
    "sleeping_mask": "Sleeping mask",
}
# What each routine step is for (general skincare guidance, shown on the home page).
STEP_PURPOSE = {
    "first_cleanser": "An oil or balm cleanser that melts away sunscreen, makeup and excess oil.",
    "cleanser": "A gentle water-based cleanser that washes off sweat, oil and what the first cleanser loosened.",
    "exfoliator": "Clears dead skin cells so pores stay clear and the next steps absorb evenly.",
    "toner": "Rebalances the skin after cleansing and adds a first light layer of hydration.",
    "essence": "A thin, hydrating layer that preps the skin for the treatment step.",
    "treatment": "A concentrated serum, ampoule or spot treatment aimed at your main concerns.",
    "sheet_mask": "A soaked sheet that gives an extra boost of hydration on selected nights.",
    "eye_mask": "Patches that hydrate the thin skin under the eyes.",
    "moisturizer": "Locks in the layers underneath and supports the skin barrier.",
    "sunscreen": "Protects against UV rays, which cause sunburn, dark spots and early lines.",
    "sleeping_mask": "A final overnight layer that seals in moisture while you sleep.",
}
# Labels that differ by routine: the morning has only one cleanser
ROUTINE_STEP_LABELS = {("morning", "cleanser"): "Cleanser"}

# Steps added for one concern only, and explained by that concern alone (pipeline.analyse)
STEP_FOCUS = {"eye_mask": "wrinkles"}  # eye masks only when wrinkles are detected
FOCUS_TEXT = {"wrinkles": "eye patches hydrate and smooth the thin skin under the eyes, where fine lines show first"}


def step_label(routine: str, step: str) -> str:
    """'Cleanser' in the morning (the only cleanse), 'Second cleanser' at night (after the oil cleanser)."""
    return ROUTINE_STEP_LABELS.get((routine, step), STEP_LABELS[step])


DISCLAIMER = ("Skin Notes gives general skincare guidance, not a medical diagnosis. For persistent or severe "
              "skin problems, or before using new actives while pregnant, consult a dermatologist.")


def _label(concern: str) -> str:
    return CONCERN_LABELS.get(concern, concern.replace("_", " "))


# ---- skin analysis ------------------------------------------------------------------------

def explain_skin_analysis(usce: USCE) -> dict:
    """Section 1: skin type, concerns and environment, each with its evidence."""
    concerns = []
    for name, c in sorted(usce.concerns.items(), key=lambda kv: -kv[1].score):
        if c.status == "none":
            continue
        evidence = []
        if "photo" in c.sources and c.photo is not None:
            evidence.append(f"photo analysis {c.photo:.0%}")
        if "questionnaire" in c.sources:
            evidence.append("your questionnaire answers")
        seen = ', '.join(l.replace('_', ' ') for l in c.locations)
        where = f" (seen on: {seen})" if c.locations else ""
        basis = f"based on {' and '.join(evidence)}"
        concerns.append({
            "concern": name,
            "label": _label(name),
            "status": c.status,
            "confidence": c.score,
            "text": f"{'Detected' if c.status == 'detected' else 'Possible'}: {_label(name)}{where}, {basis}.",
            "basis": f"seen on {seen}, {basis}" if c.locations else basis,  # the text without status and name
        })

    env = usce.environment
    if env:
        env_text = env.summary()
    else:
        env_text = "Weather data unavailable, so no environmental adjustments were made."

    return {
        "skin_type": usce.skin_type,
        "skin_type_text": usce.skin_type_text or f"Your skin type is {usce.skin_type}, based on your answers.",
        "skin_type_reasons": usce.skin_type_reasons,  # every answer behind the type, as named in skin_type_text
        "concerns": concerns,
        "no_concerns_text": None if concerns else "No skin concerns were detected.",
        "sensitive": usce.is_sensitive,
        "environment_text": env_text,
        "location": ({"place": env.location, "latitude": env.latitude, "longitude": env.longitude,
                      "weather_source": env.source, "date": env.date, "date_label": env.date_label}
                     if env else None),
        "age_guidance": age_guidance(usce.age_group),
        "photo_used": usce.has_photo,
    }


# ---- advice -------------------------------------------------------------------------------

def _dark_spot_tip(c) -> str:
    """Name where the dark spots came from: melasma reported (Q3), the photo, or both."""
    reported = c.self_reported >= KNOWN_CONDITION_SCORE   # only a melasma answer sets this
    seen = c.photo_status == "detected"
    if reported and seen:
        return ("You reported melasma, and your photo also showed signs of hyperpigmentation. Both can darken "
                "with sun exposure, so daily sunscreen is essential to keep them from getting worse.")
    if reported:
        return ("You reported melasma, a type of hyperpigmentation that can persist and darken with sun "
                "exposure, so daily sunscreen is essential to keep it from getting worse.")
    return ("Your photo showed signs of hyperpigmentation. Dark spots take time to fade and can darken with "
            "sun exposure, so daily sunscreen and a consistent routine are important.")


def _condition_tip(usce: USCE) -> str | None:
    """What was left out and what is cautioned for the skin conditions reported in Q3 (melasma included).
    Up to two conditions (and six cautioned ingredients) are named in full; more would make the tip too
    long, and each product's caution names its ingredients anyway."""
    order = list(QUESTIONS_BY_ID["known_conditions"].options)
    listed = sorted((c for c in usce.known_conditions if c in CONDITION_AVOID), key=order.index)
    names = [c.replace("_", " ") for c in listed] + list(usce.other_conditions)
    if not names:
        return None
    one = len(names) == 1
    it, worse = ("it", f"make {names[0]} worse") if one else ("they", "make these conditions worse")
    flare = f"See a dermatologist if {it} flare{'s' if one else ''}."
    items = [i for c in listed for i in CONDITION_AVOID[c][0]]
    if len(names) > 2 or len(set(items) - CONDITION_EXCLUDE_ITEMS) > 6:
        return (f"For your {and_list(names)}: fragrance, essential oils and other ingredients that "
                f"can trigger these conditions were excluded, and others that may {worse} are marked with a "
                f"caution naming the ingredient. {flare}")
    removed = (["fragrance", "essential oils"] if usce.medical_conditions else []) + \
        [i for i in dict.fromkeys(items) if i in CONDITION_EXCLUDE_ITEMS]
    cautioned = [i.replace("a physical scrub", "physical scrubs") for i in dict.fromkeys(items)
                 if i not in CONDITION_EXCLUDE_ITEMS]
    parts = []
    if removed:
        parts.append(f"{and_list(removed)} {'was' if len(removed) == 1 else 'were'} excluded")
    if cautioned:
        verb, they = ("is", "it") if len(cautioned) == 1 else ("are", "they")
        parts.append(f"{and_list(cautioned)} {verb} marked with a caution, as {they} can {worse}")
    return f"For your {and_list(names)}: {', and '.join(parts)}. {flare}"


def simple_routine(usce: USCE) -> bool:
    """Sensitive skin (Q4/Q5), a medical skin condition or pregnancy: advise a short routine."""
    return usce.is_sensitive or usce.pregnant


def _simple_routine_tip(usce: USCE) -> str | None:
    if not simple_routine(usce):
        return None
    has = (["sensitive skin"] if usce.sensitivity >= 2 / 3 else []) + \
        [c.replace("_", " ") for c in usce.medical_conditions]
    if not has:   # only through the sensitivity answers rounding (kept for safety)
        has = ["sensitive skin"]
    reason = f"have {and_list(has)}" if usce.is_sensitive else ""
    if usce.pregnant:
        reason = f"{reason}, and are pregnant or breastfeeding" if reason else "are pregnant or breastfeeding"
    return (f"Since you {reason}, it is advised to keep your daily routine simple with 3–4 essential steps: "
            "Cleanser → Serum (optional) → Moisturizer → Sunscreen (AM). You can still explore the full 10-step "
            "Korean skincare routine, but focus on gentle, suitable products that meet your skin's needs.")


def _age_tip(age_group: str | None) -> str | None:
    """'Ages 18–25: common concerns include hormonal acne, ... Focus on ...' from the Q1 age group."""
    try:
        g = age_guidance(age_group)
    except KeyError:   # unanswered or unknown
        return None
    concerns = g["common_concerns"]
    return f"{g['label']}: common concerns include {concerns[:1].lower()}{concerns[1:]} {g['care_focus']}"


def personalised_advice(usce: USCE) -> list[str]:
    """Section 2: short, rule-based skincare advice for this user: sun and weather first, then skin type
    and concerns, then conditions and exclusions, then sensitivity, pregnancy and the routine length."""
    tips = []
    flags = usce.env_flags
    if flags.get("high_uv"):
        tips.append(f"UV peaks at {usce.environment.uv_peak:g} today: apply sunscreen every morning and reapply "
                    "every 4 hours outdoors.")
    else:
        tips.append("Use sunscreen every morning, even on cloudy days.")
    detected = set(usce.detected_conditions)
    if "hyperpigmentation" in detected:   # sun protection matters most for dark spots
        tips.append(_dark_spot_tip(usce.concerns["hyperpigmentation"]))
    if flags.get("humid") or flags.get("hot"):
        tips.append("Hot, humid weather: choose light gel or lotion textures and cleanse gently twice a day.")
    if flags.get("dry_air") or flags.get("cold"):
        tips.append("Dry or cold air: layer a hydrating toner or serum under your moisturizer.")
    if usce.skin_type == "dry":
        tips.append("Dry skin: use lukewarm water and apply moisturizer to slightly damp skin.")
    if usce.skin_type in ("oily", "combination"):
        tips.append("Oily areas still need moisturizer: skipping it can increase oil production.")
    if "acne" in detected:
        tips.append("Acne: avoid picking, change pillowcases often, and give a new routine 6–8 weeks.")
    condition_tip = _condition_tip(usce)
    if condition_tip:
        tips.append(condition_tip)
    if usce.other_conditions:
        tips.append("Skin Notes has no specific rules for " + ", ".join(usce.other_conditions)
                    + ", so gentle products were chosen. Check with a dermatologist before starting new actives.")
    if usce.avoid_custom:
        tips.append("Products containing " + ", ".join(usce.avoid_custom) + " were left out, as you asked.")
    if usce.is_sensitive:
        tips.append("Sensitive skin: patch-test new products on your jaw for 2–3 days and introduce one at a time.")
    if usce.pregnant:
        tips.append("Pregnancy or breastfeeding: retinoids and hydroquinone were excluded; check new actives "
                    "with your doctor.")
    age_tip = _age_tip(usce.age_group)
    if age_tip:
        tips.append(age_tip)
    routine_tip = _simple_routine_tip(usce)
    if routine_tip:
        tips.append(routine_tip)
    return tips


# ---- products ------------------------------------------------------------------------------

def key_ingredients(product: Product, usce: USCE, limit: int = 3, focus: str | None = None) -> list[dict]:
    """Active ingredients of this product that serve this user's needs, most relevant first.

    Relevance = sum of the user's query weights for the ingredient's functions and concerns,
    scaled by list position (earlier = higher concentration), as in the ranking. With `focus`
    (a concern), only what addresses that concern counts.
    """
    needs = {f"concern:{focus}": 1.0, **CONCERN_EXTRA.get(focus, {})} if focus else query_terms(usce)
    found, seen = [], set()
    for pos, ingredient in enumerate(product.ingredients):
        for row in ingredient_info(ingredient):
            functions = [f for f in row.functions if f not in FORMULATION_FUNCTIONS]
            useful_f = [f for f in functions if f"fn:{f}" in needs]
            useful_c = [c for c in row.concerns if f"concern:{c}" in needs]
            if (useful_f or useful_c) and row.ingredient not in seen:
                seen.add(row.ingredient)
                weight = sum(needs[f"fn:{f}"] for f in useful_f) + sum(needs[f"concern:{c}"] for c in useful_c)
                relevance = weight / (1.0 + pos / 10.0)
                found.append((relevance, pos, {"ingredient": ingredient, "functions": useful_f or functions[:2],
                                               "helps_with": useful_c}))
    found.sort(key=lambda t: (-t[0], t[1]))
    return [item for _, _, item in found[:limit]]


def _merge_preferences(benefits: list[str]) -> list[str]:
    """The ingredient-preference reasons as one bullet: "Contains Hyaluronic acid and Ceramides: your ingredient
    preferences", in the place of the first one."""
    prefs = [b.removeprefix("Contains ").removesuffix(PREFERENCE_REASON) for b in benefits if b.endswith(PREFERENCE_REASON)]
    if len(prefs) < 2:
        return list(benefits)
    out, done = [], False
    for b in benefits:
        if not b.endswith(PREFERENCE_REASON):
            out.append(b)
        elif not done:
            out.append(f"Contains {and_list(prefs)}{PREFERENCE_REASON}")
            done = True
    return out


def explain_product(rec: Recommendation, usce: USCE) -> dict:
    """Section 4: why this product, with its key ingredients, rule reasons and cautions."""
    focus = STEP_FOCUS.get(rec.product.step)
    keys = key_ingredients(rec.product, usce, focus=focus)
    reasons = []
    for k in keys:
        does = ", ".join(FUNCTION_LABELS.get(f, f.replace("_", " ")) for f in k["functions"])
        helps = f" — helps with {', '.join(_label(c) for c in k['helps_with'])}" if k["helps_with"] else ""
        reasons.append(f"{k['ingredient']}: {does}{helps}")
    benefits = _merge_preferences(rec.assessment.benefits)
    photo = product_image(rec.product.brand, rec.product.name) or {}
    return {
        "product": rec.product.title,
        "brand": rec.product.brand,
        "name": rec.product.name,
        "category": rec.product.category,
        "step": rec.product.step,
        "score": rec.score,
        "match": rec.similarity,
        "rule_score": rec.rule_score,
        "summary": _focus_summary(keys, focus) if focus else _summary(keys, benefits),
        "key_ingredients": reasons,
        "why": benefits,
        "cautions": rec.assessment.cautions,
        "image_url": photo.get("image_url"),   # INKEEDecoder product photo (None if not found)
        "image_source": product_page(rec.product.brand, rec.product.name),   # also for a page without a photo
    }


def _focus_summary(keys: list[dict], focus: str) -> str:
    """Why a single-concern step (the eye mask) was added: that concern, never the others."""
    helping = [k["ingredient"] for k in keys if focus in k["helps_with"]] or [k["ingredient"] for k in keys]
    if helping:
        return f"Chosen for your {_label(focus)}, mainly thanks to {', '.join(helping[:2])}."
    return f"Added because {_label(focus)} were detected: {FOCUS_TEXT[focus]}."


def _summary(keys: list[dict], benefits: list[str]) -> str:
    concerns = []
    for k in keys:
        for c in k["helps_with"]:
            if c not in concerns:
                concerns.append(c)
    if concerns:
        names = ", ".join(k["ingredient"] for k in keys[:2])
        return f"Chosen for your {', '.join(_label(c) for c in concerns[:3])}, mainly thanks to {names}."
    if benefits:
        return benefits[0] + "."
    return "A gentle, well-matched option for this step of your routine."
