"""End-to-end pipeline and explanations (proposal 3.6.5, 3.8 XAI checks)."""

import json

import pytest
from PIL import Image

from skiniq import pipeline
from skiniq.config import SKIN_CONDITIONS
from skiniq.environment import EnvironmentData
from skiniq.explain import key_ingredients
from skiniq.fusion import build_usce
from skiniq.pipeline import analyse, build_routine
from skiniq.products import Product, ingredient_functions, ingredient_groups
from skiniq.recommender import Recommendation
from skiniq.rules.base import ProductAssessment


class FakeClassifier:
    multilabel = True
    thresholds = {c: 0.5 for c in SKIN_CONDITIONS}

    def __init__(self, **probs):
        self.probs = {c: probs.get(c, 0.05) for c in SKIN_CONDITIONS}

    def predict(self, image):
        return self.probs


@pytest.fixture
def selfie():
    return Image.new("RGB", (224, 224), (210, 160, 130))


def walk_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from walk_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_strings(v)


# ---- full pipeline -----------------------------------------------------------------------

def test_full_result_has_the_four_sections_and_is_json(answers, selfie, kl_afternoon):
    r = analyse(answers(breakouts="frequently"), selfie, kl_afternoon, classifier=FakeClassifier(acne=0.9))
    json.dumps(r)
    assert {"skin_analysis", "advice", "routine", "disclaimer", "usce", "notes"} <= set(r)
    assert r["skin_analysis"]["concerns"][0]["concern"] == "acne"
    assert "photo analysis 90%" in r["skin_analysis"]["concerns"][0]["text"]
    assert [s["step"] for s in r["routine"]["morning"]] == ["cleanser", "toner", "essence", "treatment",
                                                           "moisturizer", "sunscreen"]
    assert [s["step"] for s in r["routine"]["evening"]] == ["first_cleanser", "cleanser", "exfoliator", "toner",
                                                           "essence", "treatment", "sheet_mask", "moisturizer",
                                                           "sleeping_mask"]
    assert any("UV peaks at 10" in a for a in r["advice"])
    assert r["notes"] == []


def test_every_recommended_product_is_explained(answers, selfie, kl_afternoon):
    r = analyse(answers(goals=["brightening"]), selfie, kl_afternoon, classifier=FakeClassifier())
    for step in r["routine"]["morning"] + r["routine"]["evening"]:
        p = step["product"]
        assert p["summary"] and (p["key_ingredients"] or p["why"])


def test_morning_routine_has_no_retinoid_or_aha(answers, kl_afternoon):
    r = analyse(answers(goals=["anti_aging"], age_group="36_49"), environment=kl_afternoon)
    from skiniq.products import load_products

    by_title = {p.title: p for p in load_products()}
    for step in r["routine"]["morning"]:
        p = by_title[step["product"]["product"]]
        assert not (p.has("retinoid") or p.has("aha"))


def test_without_photo_or_weather_still_works_with_notes(answers):
    r = analyse(answers(known_conditions=["melasma"]))
    assert any("Weather data" in n for n in r["notes"])
    assert r["skin_analysis"]["photo_used"] is False
    assert r["skin_analysis"]["concerns"][0]["concern"] == "hyperpigmentation"
    assert "your questionnaire answers" in r["skin_analysis"]["concerns"][0]["text"]
    # the short form the results page shows beside the status and the concern name
    assert r["skin_analysis"]["concerns"][0]["basis"] == "based on your questionnaire answers"


def test_missing_model_skips_photo_with_note(answers, selfie, monkeypatch):
    monkeypatch.setattr(pipeline, "load_classifier", lambda *a: None)
    r = analyse(answers(), selfie, EnvironmentData(25, 50, 3))
    assert any("could not be analyzed" in n for n in r["notes"])
    assert r["skin_analysis"]["photo_used"] is False


def test_clear_skin_gets_no_concerns_text(answers, selfie):
    r = analyse(answers(), selfie, EnvironmentData(25, 50, 3), classifier=FakeClassifier())
    assert r["skin_analysis"]["concerns"] == []
    assert r["skin_analysis"]["no_concerns_text"] == "No skin concerns were detected."


def test_safety_rules_hold_end_to_end(answers):
    """Pregnant user avoiding fragrance: no retinoid, hydroquinone or fragrance anywhere."""
    from skiniq.products import load_products

    r = analyse(answers(pregnant="yes", avoid_ingredients=["fragrance"], goals=["anti_aging", "brightening"]))
    by_title = {p.title: p for p in load_products()}
    picked = [s["product"]["product"] for s in r["routine"]["morning"] + r["routine"]["evening"]]
    for title in picked:
        p = by_title[title]
        assert not (p.has("retinoid") or p.has("hydroquinone") or p.has("fragrance")), title
    assert any("Pregnancy" in a for a in r["advice"])


def test_night_only_steps_and_morning_only_sunscreen(answers, kl_afternoon):
    r = analyse(answers(), environment=kl_afternoon)
    morning = [s["step"] for s in r["routine"]["morning"]]
    evening = [s["step"] for s in r["routine"]["evening"]]
    assert evening[0] == "first_cleanser" and evening[-1] == "sleeping_mask"
    assert morning[-1] == "sunscreen" and "sunscreen" not in evening
    assert not {"first_cleanser", "exfoliator", "sheet_mask", "eye_mask", "sleeping_mask"} & set(morning)


def test_every_step_says_how_often(answers, kl_afternoon):
    r = analyse(answers(), environment=kl_afternoon)
    freq = {(part, s["step"]): s["frequency"] for part in ("morning", "evening") for s in r["routine"][part]}
    assert freq[("evening", "sheet_mask")] == "Selected nights: 1–3 times a week"
    assert freq[("evening", "sleeping_mask")] == "Selected nights: 1–3 times a week, as the final step"
    assert freq[("evening", "exfoliator")].startswith("Daily or 1–3 times a week")
    assert freq[("morning", "sunscreen")] == "Every morning; reapply every 4 hours"
    assert freq[("morning", "moisturizer")] == "Daily"


def test_wash_off_masks_share_the_exfoliation_step():
    from skiniq.products import load_products
    steps = {p.step for p in load_products() if p.category == "Wash-off Mask"}
    assert steps == {"exfoliator"}


def test_exfoliator_notes_strength_and_sensitive_skin_warning(answers, kl_afternoon):
    normal = analyse(answers(), environment=kl_afternoon)
    sensitive = analyse(answers(sensitivity="highly"), environment=kl_afternoon)
    for r, warning in ((normal, ["If your skin becomes irritated"]), (sensitive, [])):
        ex = [s for s in r["routine"]["evening"] if s["step"] == "exfoliator"]
        assert len(ex) == 1
        assert ex[0]["notes"][0].startswith(("Strong exfoliator", "Gentle exfoliator"))
        assert [n[:30] for n in ex[0]["notes"][1:]] == warning   # sensitive: "How often" says it, no repeat
    assert ex[0]["notes"][0].startswith("Gentle exfoliator")      # sensitive skin gets a gentle one
    assert ex[0]["frequency"].startswith("1–3 times a week (not daily")
    assert all(s["notes"] == [] for s in normal["routine"]["morning"])


@pytest.mark.parametrize("ingredients, name, expected", [
    (("Water", "Glycolic Acid"), "AHA Toner", "strong"),
    (("Water", "Salicylic Acid"), "Pad", "strong"),
    (("Sucrose", "Glycerin"), "Black Sugar Scrub", "strong"),
    (("Water", "Gluconolactone"), "PHA Peeling Gel", "gentle"),
    (("Water", "Kaolin"), "Clay Mask", "gentle"),
    (("Water", "Cellulose", "Carbomer"), "Peeling Gel", "gentle"),
])
def test_exfoliation_strength(ingredients, name, expected):
    from skiniq.products import exfoliation_strength, ingredient_groups
    p = Product(id=0, brand="B", name=name, category="Exfoliation", step="exfoliator", ingredients=ingredients,
                tags=frozenset(), groups=ingredient_groups(ingredients))
    assert exfoliation_strength(p)[0] == expected


def test_explanations_never_mention_the_wrong_skin_type(answers):
    r = analyse(answers(oiliness="dry", tightness="often", flakiness="yes"))
    text = " ".join(walk_strings(r["skin_analysis"]))
    assert "point to dry skin" in text and "oily" not in r["skin_analysis"]["skin_type_text"]


# ---- routine assembly --------------------------------------------------------------------

def product(pid, step, *ingredients):
    ings = tuple(ingredients)
    f, c = ingredient_functions(ings)
    return Product(id=pid, brand="B", name=f"P{pid}", category="X", step=step, ingredients=ings,
                   tags=frozenset(), groups=ingredient_groups(ings), functions=f, concerns=c)


def rec(p, score):
    return Recommendation(p, score, 0.0, score, [], ProductAssessment(p))


def test_routine_avoids_conflicts_by_taking_the_next_best():
    ranked = {
        "toner": [rec(product(1, "toner", "Glycolic Acid"), 0.9)],
        "treatment": [rec(product(2, "treatment", "Retinol"), 0.9), rec(product(3, "treatment", "Niacinamide"), 0.5)],
    }
    steps, conflicts = build_routine(ranked, ("toner", "treatment"), "evening")
    assert [s.pick.product.id for s in steps] == [1, 3]   # retinol + AHA avoided
    assert conflicts == []


def test_unavoidable_conflict_is_reported_with_advice():
    ranked = {
        "toner": [rec(product(1, "toner", "Salicylic Acid"), 0.9)],
        "treatment": [rec(product(2, "treatment", "Retinol"), 0.9)],
    }
    _, conflicts = build_routine(ranked, ("toner", "treatment"), "evening")
    assert conflicts and conflicts[0]["advice"] == "Use them on alternate nights"


def test_morning_drops_photosensitising_products():
    ranked = {"treatment": [rec(product(2, "treatment", "Retinol"), 0.9), rec(product(3, "treatment", "Niacinamide"), 0.4)]}
    steps, _ = build_routine(ranked, ("treatment",), "morning")
    assert steps[0].pick.product.id == 3 and steps[0].alternatives == []


# ---- explanations ------------------------------------------------------------------------

def test_key_ingredients_match_user_needs(answers):
    u = build_usce(answers(goals=["acne_control"]))
    p = product(1, "treatment", "Water", "Glycerin", "Salicylic Acid", "Xanthan Gum")
    keys = key_ingredients(p, u)
    assert keys[0]["ingredient"] == "Salicylic Acid" and "acne_control" in keys[0]["functions"]
    assert all(k["ingredient"] not in ("Water", "Xanthan Gum") for k in keys)


@pytest.mark.parametrize("age", ["18_25", "26_35", "36_49", "50_plus"])
def test_results_include_guidance_for_the_age_group(answers, age):
    g = analyse(answers(age_group=age))["skin_analysis"]["age_guidance"]
    assert g["age_group"] == age and g["care_focus"] and g["common_concerns"] and g["skin_changes"]


def test_typed_avoid_ingredient_never_reaches_the_routine(answers):
    r = analyse(answers(avoid_ingredients=["other"], avoid_other="niacinamide"))
    picks = [s["product"] for part in ("morning", "evening") for s in r["routine"][part]]
    from skiniq.products import load_products
    by_title = {p.title: p for p in load_products()}
    assert all(not by_title[p["product"]].containing("niacinamide") for p in picks)
    assert any("Niacinamide" in tip for tip in r["advice"])


def test_results_pdf_has_every_section(answers, kl_afternoon):
    import io

    from skiniq.report import build_pdf

    PdfReader = pytest.importorskip("pypdf").PdfReader

    r = analyse(answers(known_conditions=["other"], known_conditions_other="Perioral dermatitis"),
                environment=kl_afternoon)
    pdf = build_pdf(r)
    assert pdf.startswith(b"%PDF")
    text = " ".join(page.extract_text() for page in PdfReader(io.BytesIO(pdf)).pages)
    for heading in ["Your Personalized Skincare Advice", "Your skin type", "Skin concerns", "Today's weather",
                    "Advice for you", "Your routine", "Morning AM", "Evening PM", "not a medical diagnosis"]:
        assert heading in text, heading
    assert "Which age group do you belong to?" not in text   # the responses come only with the answers


def test_results_pdf_starts_with_the_responses(answers, kl_afternoon):
    import io

    from skiniq.report import build_pdf

    PdfReader = pytest.importorskip("pypdf").PdfReader
    given = answers(known_conditions=["other"], known_conditions_other="Perioral dermatitis")
    pdf = build_pdf(analyse(given, environment=kl_afternoon), answers=given)
    pages = [page.extract_text() for page in PdfReader(io.BytesIO(pdf)).pages]
    assert "Other: Perioral dermatitis" in pages[0]
    assert "Which age group do you belong to?" in pages[0] and "Your skin type" not in pages[0]
    assert "Your skin type" in pages[1]   # the results start on the next page


@pytest.mark.parametrize("extra", [{}, {"avoid_ingredients": ["other"], "avoid_other": "niacinamide"},
                                   {"known_conditions": ["other"], "known_conditions_other": "Perioral dermatitis",
                                    "avoid_ingredients": ["other"], "avoid_other": "niacinamide"}])
def test_acne_routines_do_not_stack_exfoliants(answers, extra):
    # Regression: with a short candidate list every acne pick was a BHA product (up to 12 conflicts)
    r = analyse(answers(age_group="26_35", sensitivity="slightly", reacts_to_products="sometimes",
                        oiliness="very_oily", oil_location="t_zone", breakouts="frequently",
                        goals=["acne_control"], **extra))
    assert r["routine"]["conflicts"] == []


def test_eye_mask_only_when_wrinkles_detected(answers, selfie, kl_afternoon):
    def steps(r):
        return [s["step"] for s in r["routine"]["evening"]]
    assert "eye_mask" not in steps(analyse(answers(), selfie, kl_afternoon, classifier=FakeClassifier()))
    assert "eye_mask" not in steps(analyse(answers(), selfie, kl_afternoon, classifier=FakeClassifier(wrinkles=0.35)))
    wrinkles = steps(analyse(answers(age_group="26_35"), selfie, kl_afternoon, classifier=FakeClassifier(wrinkles=0.9)))
    assert wrinkles.index("sheet_mask") < wrinkles.index("eye_mask") < wrinkles.index("moisturizer")


def test_no_eye_mask_under_26_even_if_the_photo_shows_wrinkles(answers, selfie, kl_afternoon):
    r = analyse(answers(age_group="18_25"), selfie, kl_afternoon, classifier=FakeClassifier(wrinkles=0.9))
    assert "eye_mask" not in [s["step"] for s in r["routine"]["evening"]]
    assert "wrinkles" not in [c["concern"] for c in r["skin_analysis"]["concerns"]]


def test_cleanser_is_named_for_its_routine(answers, kl_afternoon):
    r = analyse(answers(), environment=kl_afternoon)
    label = {(part, s["step"]): s["label"] for part in ("morning", "evening") for s in r["routine"][part]}
    assert label[("morning", "cleanser")] == "Cleanser"          # the only cleanse of the morning
    assert label[("evening", "cleanser")] == "Second cleanser"   # after the oil cleanser at night


def test_eye_mask_is_explained_by_wrinkles_only(answers, selfie, kl_afternoon):
    r = analyse(answers(age_group="26_35"), image=selfie, environment=kl_afternoon,
                classifier=FakeClassifier(acne=0.9, redness=0.8, wrinkles=0.9))
    eye = [s for s in r["routine"]["evening"] if s["step"] == "eye_mask"]
    assert len(eye) == 1
    summary = eye[0]["product"]["summary"]
    assert "wrinkles" in summary and "acne" not in summary and "redness" not in summary
    from skiniq.pipeline import addresses_wrinkles
    from skiniq.products import load_products
    chosen = next(p for p in load_products() if p.title == eye[0]["product"]["product"])
    assert addresses_wrinkles(chosen)   # an eye mask with an anti-wrinkle ingredient comes first


def test_no_eye_mask_without_wrinkles(answers, selfie, kl_afternoon):
    r = analyse(answers(), image=selfie, environment=kl_afternoon, classifier=FakeClassifier(acne=0.9))
    assert "eye_mask" not in {s["step"] for s in r["routine"]["evening"]}


def test_preferred_ingredient_moves_up_the_routine(answers, kl_afternoon):
    def snail_steps(r):
        from skiniq.products import load_products
        by_title = {p.title: p for p in load_products()}
        return sum(bool(by_title[s["product"]["product"]].containing("Snail Secretion Filtrate"))
                   for part in ("morning", "evening") for s in r["routine"][part])
    plain = analyse(answers(), environment=kl_afternoon)
    typed = analyse(answers(prefer_ingredients=["other"], prefer_other="snail mucin"), environment=kl_afternoon)
    assert snail_steps(typed) > snail_steps(plain)
    assert not any("ranked higher" in tip for tip in typed["advice"])   # the routine shows it; no advice line


def test_ingredient_preferences_are_one_short_bullet(answers, kl_afternoon):
    r = analyse(answers(prefer_ingredients=["hyaluronic_acid", "centella", "ceramides"]), environment=kl_afternoon)
    whys = [s["product"]["why"] for part in ("morning", "evening") for s in r["routine"][part]]
    prefs = [[w for w in why if "ingredient preferences" in w] for why in whys]
    assert any(prefs) and all(len(p) <= 1 for p in prefs)          # never more than one bullet per product
    assert not any("you asked for" in w or "e.g." in w for why in whys for w in why)
    two = next(p[0] for p in prefs if p and " and " in p[0])
    assert two.startswith("Contains ") and two.endswith(": your ingredient preferences")
    assert "Sodium Hyaluronate" not in two                          # the preference's name, not the INCI list


def test_results_pdf_lists_several_cautions_as_bullets(answers, kl_afternoon):
    import io
    import re

    from skiniq.report import build_pdf

    PdfReader = pytest.importorskip("pypdf").PdfReader
    result = analyse(answers(), environment=kl_afternoon)
    product = result["routine"]["morning"][0]["product"]
    product["cautions"] = ["First caution text", "Second caution text"]
    text = " ".join(p.extract_text() for p in PdfReader(io.BytesIO(build_pdf(result))).pages)
    assert re.search(r"•\s*First caution text", text) and re.search(r"•\s*Second caution text", text)
    assert "First caution text Second caution text" not in text   # no longer run together in one line
    product["cautions"] = ["Only caution"]
    text = " ".join(p.extract_text() for p in PdfReader(io.BytesIO(build_pdf(result))).pages)
    assert "Caution: Only caution" in text


@pytest.mark.parametrize("given", [{}, {"sensitivity": "highly"}, {"pregnant": "yes"}])
def test_every_step_is_tagged_essential_or_optional(answers, given):
    r = analyse(answers(**given))["routine"]
    tags = {part: {s["step"]: s["tag"] for s in r[part]} for part in ("morning", "evening")}
    assert {k for k, v in tags["morning"].items() if v == "essential"} == {"moisturizer", "sunscreen"}
    assert {k for k, v in tags["evening"].items() if v == "essential"} == {"cleanser", "moisturizer"}
    assert tags["morning"]["cleanser"] == tags["evening"]["first_cleanser"] == "optional"
    assert all(v in ("essential", "optional") for part in tags.values() for v in part.values())


def test_results_pdf_tags_every_step(answers, kl_afternoon):
    import io

    from skiniq.report import build_pdf

    PdfReader = pytest.importorskip("pypdf").PdfReader
    r = analyse(answers(), environment=kl_afternoon)
    text = " ".join(p.extract_text() for p in PdfReader(io.BytesIO(build_pdf(r))).pages)
    steps = [s for part in ("morning", "evening") for s in r["routine"][part]]
    assert text.count("Essential") == sum(s["tag"] == "essential" for s in steps) == 4
    assert text.count("Optional") == sum(s["tag"] == "optional" for s in steps)


def test_results_pdf_keeps_the_arrow(answers, kl_afternoon):
    import io

    from skiniq.report import build_pdf

    PdfReader = pytest.importorskip("pypdf").PdfReader
    r = analyse(answers(sensitivity="highly"), environment=kl_afternoon)
    text = " ".join(p.extract_text() for p in PdfReader(io.BytesIO(build_pdf(r))).pages)
    assert "Cleanser → Serum" in text and "->" not in text


def test_eye_mask_is_tagged_optional(answers, selfie, kl_afternoon):
    r = analyse(answers(age_group="26_35"), selfie, kl_afternoon, classifier=FakeClassifier(wrinkles=0.9))
    eye = [s for s in r["routine"]["evening"] if s["step"] == "eye_mask"]
    assert eye and eye[0]["tag"] == "optional"


def test_results_pdf_says_not_answered_for_a_skipped_question(answers, kl_afternoon):
    # The PDF writes "Not answered" (as the website's My Responses panel does), not a bare hyphen
    import io

    from skiniq.report import build_pdf

    PdfReader = pytest.importorskip("pypdf").PdfReader
    given = {k: v for k, v in answers().items() if k != "prefer_ingredients"}
    pdf = build_pdf(analyse(given, environment=kl_afternoon), answers=given)
    first = PdfReader(io.BytesIO(pdf)).pages[0].extract_text()
    from skiniq.questionnaire import QUESTIONS
    asked = next(q.text for q in QUESTIONS if q.id == "prefer_ingredients")
    assert asked.split("?")[0][:30] in " ".join(first.split())
    assert "Not answered" in first
