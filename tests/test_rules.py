"""Knowledge-base rules (proposal 3.6.3, 3.8 rule validation).

Each rule has at least one test that fires it (and checks its action) and the suite
fails if a rule is added without one (test_every_rule_is_tested).
"""

import pytest

from skiniq.environment import EnvironmentData
from skiniq.fusion import ImageAnalysis, build_usce
from skiniq.products import Product, clean_catalogue, ingredient_groups, load_products, split_ingredients
from skiniq.rules import ALL_RULES, Action, apply_rules, check_routine
from skiniq.rules.base import assess
from skiniq.rules.safety_medical import PREFER_LABELS

TESTED: set[str] = set()


def product(*ingredients, tags=(), step="moisturizer", name="Test"):
    ings = tuple(ingredients) or ("Water", "Glycerin")
    return Product(id=0, brand="Brand", name=name, category="X", step=step, ingredients=ings,
                   tags=frozenset(tags), groups=ingredient_groups(ings))


def fired(usce, prod, rule_id):
    """Return the finding of `rule_id` (or None), and record the rule as tested."""
    TESTED.add(rule_id)
    rules = [r for r in ALL_RULES if r.id == rule_id]
    assert rules, f"unknown rule {rule_id}"
    found = assess(prod, usce, rules).findings
    return found[0] if found else None


@pytest.fixture
def user(answers):
    def make(image=None, environment=None, **overrides):
        return build_usce(answers(**overrides), image=image, environment=environment)
    return make


# ---- ingredient detection -------------------------------------------------------------

def test_split_keeps_numbered_ingredients_together():
    assert split_ingredients("Water,1,2-Hexanediol,Glycerin") == ("Water", "1,2-Hexanediol", "Glycerin")


@pytest.mark.parametrize("ingredient, group", [
    ("Retinol", "retinoid"), ("Retinyl Palmitate", "retinoid"), ("Glycolic Acid", "aha"),
    ("Salicylic Acid 2%", "bha"), ("Betaine Salicylate", "bha"), ("Gluconolactone", "pha"),
    ("Ascorbic Acid", "pure_vitamin_c"), ("Sodium Ascorbate", "vitamin_c"), ("Tetrahexyldecyl Ascorbate", "vitamin_c"),
    ("Parfum", "fragrance"), ("Alcohol Denat.", "drying_alcohol"),
    ("Lavandula Angustifolia Oil", "essential_oil"), ("Citrus Aurantium Bergamia Fruit Oil", "essential_oil"),
    ("Citrus Aurantium Dulcis Peel Oil", "essential_oil"), ("Citrus Limon Peel Oil", "essential_oil"),
    ("Rosa Damascena Flower Oil", "essential_oil"), ("Anthemis Nobilis Flower Oil", "essential_oil"),
    ("Salvia Officinalis Oil", "essential_oil"), ("Litsea Cubeba Fruit Oil", "essential_oil"),
    ("Geranium Macrorrhizum Flower/Leaf/Stem Oil", "essential_oil"), ("Elettaria Cardamomum Seed Oil", "essential_oil"),
    ("Ethylhexyl Methoxycinnamate", "chemical_filter"), ("Zinc Oxide", "mineral_filter"),
])
def test_ingredient_groups_detected(ingredient, group):
    assert group in ingredient_groups((ingredient,))


@pytest.mark.parametrize("ingredient, not_group", [
    ("Citric Acid", "aha"),                    # pH adjuster
    ("Helianthus Annuus Seed Oil", "essential_oil"),  # carrier oil
    ("Citrus Junos Seed Oil", "essential_oil"),       # carrier oil from a citrus seed
    ("Salvia Hispanica Seed Oil", "essential_oil"),   # chia seed oil
    ("Pinus Koraiensis Seed Oil", "essential_oil"),   # pine nut oil
    ("Rosa Canina Fruit Oil", "essential_oil"),       # rosehip oil
    ("Olive Oil Peg-7 Esters", "essential_oil"),      # emollient ester
    ("Orange Roughy Oil", "essential_oil"),           # fish oil
    ("Cetearyl Alcohol", "drying_alcohol"),     # fatty alcohol, not drying
    ("Bakuchiol", "retinoid"),                  # retinol alternative
    ("Phloretin", "retinoid"),
])
def test_lookalike_ingredients_not_misdetected(ingredient, not_group):
    assert not_group not in ingredient_groups((ingredient,))


def test_catalogue_cleaning_drops_empty_and_duplicates():
    # rows as csv.DictReader gives them: every cell a string, empty cells ""
    raw = [{"brand": b, "product": p, "category": "Toner", "ingredients": i, "afterUse": a, "Unnamed: 5": ""}
           for b, p, i, a in [(" A", "X ", "Water", ""), ("A", "X", "Water", ""), ("B", "Y", " ", "Drying")]]
    rows = clean_catalogue(raw)
    assert len(rows) == 1 and "Unnamed: 5" not in rows[0] and rows[0]["afterUse"] == ""
    assert (rows[0]["brand"], rows[0]["product"]) == ("A", "X")


def test_real_catalogue_loads():
    products = load_products()
    assert len(products) > 1600
    assert {p.step for p in products} >= {"cleanser", "toner", "treatment", "moisturizer", "sunscreen"}


def test_every_catalogue_category_maps_to_a_routine_step():
    from skiniq.products import ROUTINE_STEP
    products = load_products()
    assert "other" not in {p.step for p in products}
    assert set(ROUTINE_STEP.values()) == {p.step for p in products}  # every step has products


# ---- safety & medical -----------------------------------------------------------------

def test_pregnancy_excludes_retinoid(user):
    f = fired(user(pregnant="yes"), product("Water", "Retinol"), "S1_pregnancy_retinoid")
    assert f.action is Action.EXCLUDE and "Retinol" in f.reason


def test_pregnancy_does_not_exclude_bakuchiol(user):
    assert fired(user(pregnant="yes"), product("Bakuchiol"), "S1_pregnancy_retinoid") is None


def test_not_pregnant_retinoid_allowed(user):
    assert fired(user(), product("Retinol"), "S1_pregnancy_retinoid") is None


def test_pregnancy_excludes_hydroquinone(user):
    assert fired(user(pregnant="yes"), product("Hydroquinone"), "S1_pregnancy_hydroquinone").action is Action.EXCLUDE


def test_pregnancy_cautions_bha(user):
    f = fired(user(pregnant="yes"), product("Salicylic Acid"), "S1_pregnancy_bha")
    assert f.action is Action.CAUTION and f.weight < 0


@pytest.mark.parametrize("option, ingredient", [
    ("fragrance", "Parfum"), ("alcohol", "Alcohol Denat."), ("essential_oils", "Lavandula Angustifolia Oil"),
    ("retinol", "Retinal"), ("salicylic_acid", "Salicylic Acid"), ("chemical_sunscreens", "Octocrylene"),
])
def test_avoided_ingredient_excludes_product(user, option, ingredient):
    f = fired(user(avoid_ingredients=[option]), product("Water", ingredient), f"S2_avoid_{option}")
    assert f.action is Action.EXCLUDE and "asked to avoid" in f.reason


@pytest.mark.parametrize("typed, ingredient", [
    ("niacinamide", "Niacinamide"),
    ("Vitamin C", "Ascorbic Acid"),          # common name standardised with the alias table
    ("parabens, shea butter", "Methylparaben"),
])
def test_typed_other_ingredient_excludes_product(user, typed, ingredient):
    u = user(avoid_ingredients=["other"], avoid_other=typed)
    f = fired(u, product("Water", ingredient), "S2_avoid_custom")
    assert f.action is Action.EXCLUDE and ingredient in f.reason and "asked to avoid" in f.reason
    assert fired(u, product("Water", "Glycerin"), "S2_avoid_custom") is None


@pytest.mark.parametrize("option, ingredient", [
    ("niacinamide", "Niacinamide"), ("hyaluronic_acid", "Sodium Hyaluronate"), ("centella", "Madecassoside"),
    ("ceramides", "Ceramide NP"), ("vitamin_c", "3-O-Ethyl Ascorbic Acid"), ("snail_mucin", "Snail Secretion Filtrate"),
    ("green_tea", "Camellia Sinensis Leaf Extract"), ("panthenol", "Panthenol"), ("propolis", "Propolis Extract"),
])
def test_preferred_ingredient_ranks_product_higher(user, option, ingredient):
    u = user(prefer_ingredients=[option])
    f = fired(u, product("Water", ingredient), f"S2_prefer_{option}")
    assert f.action is Action.PREFER and f.weight > 0
    assert f.reason == f"Contains {PREFER_LABELS[option][:1].upper()}{PREFER_LABELS[option][1:]}: your ingredient preferences"
    assert fired(u, product("Water", "Glycerin"), f"S2_prefer_{option}") is None
    assert fired(user(), product("Water", ingredient), f"S2_prefer_{option}") is None   # no preference given


@pytest.mark.parametrize("typed, ingredient", [
    ("bakuchiol", "Bakuchiol"),
    ("Vitamin C", "Ascorbic Acid"),          # common name standardised with the alias table
    ("mugwort, rice", "Artemisia Princeps Leaf Extract"),  # common names via the alias table
])
def test_typed_preferred_ingredient_ranks_product_higher(user, typed, ingredient):
    u = user(prefer_ingredients=["other"], prefer_other=typed)
    f = fired(u, product("Water", ingredient), "S2_prefer_custom")
    assert f is not None and f.action is Action.PREFER and f.reason.endswith(": your ingredient preferences")
    named = f.reason.removeprefix("Contains ").removesuffix(": your ingredient preferences")
    assert named.lower() in ingredient.lower()   # the standardized name typed, e.g. "Artemisia" for mugwort
    assert fired(u, product("Water", "Glycerin"), "S2_prefer_custom") is None


def test_avoiding_still_wins_over_preferring(user):
    u = user(prefer_ingredients=["other"], prefer_other="retinol", avoid_ingredients=["retinol"])
    a = assess(product("Water", "Retinol"), u, ALL_RULES)
    assert not a.eligible and any("your ingredient preferences" in b for b in a.benefits)


@pytest.mark.parametrize("typed", ["", None, "  ,  ", "ab"])
def test_other_ticked_but_nothing_usable_typed_excludes_nothing(user, typed):
    u = user(avoid_ingredients=["other"], avoid_other=typed)
    assert u.avoid_custom == []
    assert fired(u, product("Water", "Niacinamide"), "S2_avoid_custom") is None


def test_avoid_none_excludes_nothing(user):
    assert fired(user(avoid_ingredients=["none"]), product("Parfum"), "S2_avoid_fragrance") is None


@pytest.mark.parametrize("condition", ["rosacea", "eczema", "dermatitis"])
def test_medical_condition_excludes_fragrance_and_essential_oils(user, condition):
    u = user(known_conditions=[condition])
    assert fired(u, product("Parfum"), "S3_medical_fragrance").action is Action.EXCLUDE
    assert fired(u, product("Lavandula Angustifolia Oil"), "S3_medical_fragrance").action is Action.EXCLUDE
    assert fired(u, product("Helianthus Annuus Seed Oil"), "S3_medical_fragrance") is None


def test_typed_other_condition_gets_medical_precautions(user):
    u = user(known_conditions=["other"], known_conditions_other="Perioral dermatitis")
    assert u.medical_conditions == ["Perioral dermatitis"] and u.is_sensitive
    assert fired(u, product("Parfum"), "S3_medical_fragrance").action is Action.EXCLUDE


def test_other_condition_without_text_still_counts(user):
    u = user(known_conditions=["other"])
    assert u.medical_conditions == ["another skin condition"]


def test_rosacea_cautions_rosacea_flagged_product(user):
    u = user(known_conditions=["rosacea"])
    assert fired(u, product(tags={"Rosacea"}), "S3_medical_aggravates").action is Action.CAUTION
    assert fired(u, product(tags={"Eczema"}), "S3_medical_aggravates") is None


def test_eczema_cautions_eczema_flagged_product(user):
    assert fired(user(known_conditions=["eczema"]), product(tags={"Eczema"}), "S3_medical_aggravates") is not None


def test_aggravates_note_names_the_users_condition(user):
    u = user(known_conditions=["rosacea"])
    assert fired(u, product(tags={"Rosacea"}), "S3_medical_aggravates").reason == (
        "Contains ingredients flagged as possibly aggravating rosacea")


def test_aggravates_note_names_only_the_conditions_the_product_is_flagged_for(user):
    # rosacea and seborrheic dermatitis reported, product flagged for eczema only: rosacea is left out
    u = user(known_conditions=["rosacea", "seborrheic_dermatitis", "melasma"])
    assert fired(u, product(tags={"Eczema"}), "S3_medical_aggravates").reason == (
        "Contains ingredients flagged as possibly aggravating seborrheic dermatitis")
    assert fired(u, product(tags={"Rosacea", "Eczema"}), "S3_medical_aggravates").reason == (
        "Contains ingredients flagged as possibly aggravating rosacea and seborrheic dermatitis")


def test_aggravates_note_names_dermatitis_and_psoriasis(user):
    # dermatitis and psoriasis are eczema-like: the "Eczema" tag covers them, the "Rosacea" tag doesn't
    assert fired(user(known_conditions=["dermatitis"]), product(tags={"Eczema"}), "S3_medical_aggravates").reason == (
        "Contains ingredients flagged as possibly aggravating dermatitis")
    u = user(known_conditions=["dermatitis", "psoriasis"])
    assert fired(u, product(tags={"Eczema"}), "S3_medical_aggravates").reason == (
        "Contains ingredients flagged as possibly aggravating dermatitis and psoriasis")
    assert fired(u, product(tags={"Rosacea"}), "S3_medical_aggravates") is None


def test_aggravates_skips_conditions_without_a_tag(user):
    # melasma and a typed "other" condition have no dataset tag, so nothing is flagged for them
    u = user(known_conditions=["melasma", "other"], known_conditions_other="Perioral dermatitis")
    assert fired(u, product(tags={"Rosacea", "Eczema"}), "S3_medical_aggravates") is None


def test_sensitive_cautions_irritating(user):
    u = user(sensitivity="highly")
    assert fired(u, product(tags={"Irritating"}), "S4_sensitive_irritating").action is Action.CAUTION
    assert fired(user(), product(tags={"Irritating"}), "S4_sensitive_irritating") is None


@pytest.mark.parametrize("ingredients, expected", [
    (("Parfum",), "Contains fragrance, which"),
    (("Lavandula Angustifolia Oil",), "Contains essential oils, which"),
    (("Alcohol Denat.",), "Contains drying alcohol, which"),
    (("Parfum", "Lavandula Angustifolia Oil"), "Contains fragrance and essential oils, which"),
    (("Parfum", "Alcohol Denat."), "Contains fragrance and drying alcohol, which"),
    (("Lavandula Angustifolia Oil", "Alcohol Denat."), "Contains essential oils and drying alcohol, which"),
    (("Parfum", "Lavandula Angustifolia Oil", "Alcohol Denat."),
     "Contains fragrance, essential oils and drying alcohol, which"),
])
def test_sensitive_fragrance_caution_names_only_what_the_product_contains(user, ingredients, expected):
    finding = fired(user(reacts_to_products="yes"), product(*ingredients), "S4_sensitive_fragrance")
    assert finding is not None
    assert finding.reason.startswith(expected)


def test_sensitive_cautions_fragrance_without_medical_condition(user):
    assert fired(user(reacts_to_products="yes"), product("Parfum"), "S4_sensitive_fragrance") is not None
    # with a medical condition fragrance is already excluded, so no duplicate caution
    assert fired(user(known_conditions=["rosacea"]), product("Parfum"), "S4_sensitive_fragrance") is None


def test_sensitive_prefers_soothing(user):
    f = fired(user(sensitivity="moderately"), product("Centella Asiatica Extract"), "S4_sensitive_soothing")
    assert f.action is Action.PREFER and f.weight > 0


@pytest.mark.parametrize("ingredients, reason", [
    (("Centella Asiatica Extract",), "Contains centella asiatica (cica), which soothes the skin"),
    (("Ceramide NP",), "Contains ceramides, which repair the skin barrier"),
    (("Madecassoside", "Ceramide NP"), "Contains centella asiatica (cica) to soothe and ceramides to repair the skin barrier"),
])
def test_soothing_reason_names_what_the_product_has(user, ingredients, reason):
    f = fired(user(sensitivity="moderately"), product("Water", *ingredients), "S4_sensitive_soothing")
    assert f.reason == reason and "e.g." not in f.reason


# ---- dermatological -------------------------------------------------------------------

def test_acne_cautions_acne_trigger_unless_also_acne_fighting(user, image):
    u = user(image=image(acne=0.9))
    assert fired(u, product(tags={"Acne Trigger"}), "D1_acne_trigger").action is Action.CAUTION
    assert fired(u, product(tags={"Acne Trigger", "Acne Fighting"}), "D1_acne_trigger") is None
    assert fired(user(), product(tags={"Acne Trigger"}), "D1_acne_trigger") is None  # no acne


def test_acne_goal_prefers_bha(user):
    f = fired(user(goals=["acne_control"]), product("Salicylic Acid"), "D1_acne_fighting")
    assert f.action is Action.PREFER and "Salicylic Acid" in f.reason


def test_blackheads_prefer_pore_clearing(user, image):
    assert fired(user(image=image(blackheads=0.8)), product(tags={"Reduces Large Pores"}), "D2_pores") is not None


def test_oily_skin_cautions_heavy_and_prefers_oil_balancing(user):
    u = user(oiliness="very_oily", oil_location="all_over", tightness="never")
    assert u.skin_type == "oily"
    assert fired(u, product(tags={"May Worsen Oily Skin"}), "D3_oily_worsen").action is Action.CAUTION
    assert fired(u, product(tags={"Good For Oily Skin"}), "D3_oily_good").action is Action.PREFER


def test_dry_skin_cautions_drying_and_prefers_hydrating(user):
    u = user(oiliness="dry", tightness="often", flakiness="yes", goals=["anti_aging"])
    assert u.skin_type == "dry"
    assert fired(u, product("Alcohol"), "D3_dry_drying").action is Action.CAUTION
    f = fired(u, product("Sodium Hyaluronate"), "D3_dry_hydrating")
    assert f.action is Action.PREFER and "Sodium Hyaluronate" in f.reason


def test_pigmentation_prefers_brightening(user):
    f = fired(user(known_conditions=["melasma"]), product("Niacinamide"), "D4_pigmentation")
    assert "niacinamide" in f.reason


def test_redness_prefers_centella(user, image):
    assert fired(user(image=image(redness=0.7)), product("Madecassoside"), "D5_redness") is not None


def test_wrinkle_goal_prefers_anti_aging(user):
    assert fired(user(goals=["anti_aging"]), product(tags={"Anti-Aging"}), "D6_wrinkles") is not None
    assert fired(user(), product(tags={"Anti-Aging"}), "D6_wrinkles") is None


# ---- ingredient compatibility ---------------------------------------------------------

def test_retinoid_with_acid_caution_and_sensitive_exclude(user):
    p = product("Retinol", "Glycolic Acid")
    assert fired(user(), p, "I1_retinoid_acid").action is Action.CAUTION
    assert fired(user(), p, "I1_retinoid_acid_sensitive") is None
    sensitive = user(sensitivity="highly")
    assert fired(sensitive, p, "I1_retinoid_acid_sensitive").action is Action.EXCLUDE
    assert fired(sensitive, p, "I1_retinoid_acid") is None  # excluded, not also cautioned


def test_multi_acid_caution_for_sensitive(user):
    p = product("Glycolic Acid", "Salicylic Acid")
    assert fired(user(sensitivity="moderately"), p, "I2_multi_acid_sensitive") is not None
    assert fired(user(), p, "I2_multi_acid_sensitive") is None


def test_hydroquinone_with_retinoid_caution(user):
    f = fired(user(), product("Hydroquinone", "Retinol"), "I3_hydroquinone_retinoid")
    assert f.action is Action.CAUTION and f.weight < 0
    assert fired(user(), product("Hydroquinone"), "I3_hydroquinone_retinoid") is None


def test_sensitive_prefers_pha_not_aha(user):
    u = user(sensitivity="highly")
    f = fired(u, product("Gluconolactone"), "I4_sensitive_pha")
    assert f.action is Action.PREFER and "(Gluconolactone)" in f.reason and "e.g." not in f.reason
    assert fired(u, product("Gluconolactone", "Glycolic Acid"), "I4_sensitive_pha") is None
    assert fired(user(), product("Gluconolactone"), "I4_sensitive_pha") is None


def test_vitamin_c_with_acids_is_not_penalised(user):
    """Removed rule: vitamin C + acids has weak evidence, so no finding at all."""
    a = assess(product("Ascorbic Acid", "Lactic Acid"), user(), ALL_RULES)
    assert not any("vitamin C" in f.reason for f in a.findings)


def test_routine_conflicts():
    night = product("Retinol", name="Night")
    peel = product("Glycolic Acid", name="Peel")
    bha = product("Salicylic Acid", name="BHA")
    hq = product("Hydroquinone", name="HQ")
    conflicts = check_routine([night, peel, bha, hq])
    assert {c.reason for c in conflicts} == {
        "Retinoid and exfoliating acid in the same routine",
        "Hydroquinone and retinoid in the same routine",
        "Two exfoliating products in the same routine",
    }
    assert all(c.source for c in conflicts)
    assert check_routine([product("Ascorbic Acid"), night]) == []  # vitamin C + retinoid no longer flagged
    assert check_routine([product("Glycerin"), product("Niacinamide")]) == []


def test_every_rule_has_a_source():
    assert all(r.source for r in ALL_RULES)
    assert sum(r.source == "Design choice" for r in ALL_RULES) == 0


# ---- environmental --------------------------------------------------------------------

def test_high_uv_prefers_sunscreen_with_uv_in_reason(user, kl_afternoon):
    f = fired(user(environment=kl_afternoon), product(step="sunscreen"), "E1_uv_sunscreen")
    assert f.action is Action.PREFER and "UV index peaks at 10" in f.reason


def test_sun_protection_goal_prefers_sunscreen_without_weather(user):
    assert fired(user(goals=["sun_protection"]), product(step="sunscreen"), "E1_uv_sunscreen") is not None


def test_low_uv_no_sunscreen_boost(user):
    assert fired(user(environment=EnvironmentData(25, 50, 2)), product(step="sunscreen"), "E1_uv_sunscreen") is None


def test_high_uv_cautions_photosensitising(user, kl_afternoon):
    assert fired(user(environment=kl_afternoon), product("Glycolic Acid"), "E1_uv_photosensitising") is not None


def test_humid_weather_cautions_heavy_moisturiser_prefers_light(user, kl_afternoon):
    u = user(environment=kl_afternoon)
    assert fired(u, product(tags={"May Worsen Oily Skin"}, step="moisturizer"), "E2_humid_heavy") is not None
    assert fired(u, product(tags={"May Worsen Oily Skin"}, step="cleanser"), "E2_humid_heavy") is None
    assert fired(u, product(tags={"Good For Oily Skin"}), "E2_humid_light") is not None


def test_dry_cold_air_prefers_hydrating(user):
    u = user(environment=EnvironmentData(temperature_c=8, humidity_pct=30, uv_index=1))
    assert fired(u, product("Ceramide NP"), "E3_dry_air") is not None


def test_no_weather_no_environmental_rules(user):
    u = user()
    for rid in ("E1_uv_photosensitising", "E2_humid_heavy", "E2_humid_light", "E3_dry_air"):
        assert fired(u, product("Retinol", "Ceramide NP", tags={"Good For Oily Skin", "May Worsen Oily Skin"}), rid) is None


# ---- edge-case user profiles (proposal 3.8) -------------------------------------------

def test_edge_pregnant_acne_user_with_high_uv(user, kl_afternoon):
    u = user(pregnant="yes", breakouts="frequently", goals=["acne_control"], environment=kl_afternoon)
    retinol_acid = assess(product("Retinol", "Salicylic Acid"), u, ALL_RULES)
    assert not retinol_acid.eligible
    assert any("pregnancy" in r for r in retinol_acid.exclusions)
    sunscreen = assess(product("Zinc Oxide", step="sunscreen"), u, ALL_RULES)
    assert sunscreen.eligible and sunscreen.rule_score > 0


def test_edge_rosacea_user_avoiding_everything(user):
    u = user(known_conditions=["rosacea"], sensitivity="highly",
             avoid_ingredients=["fragrance", "alcohol", "essential_oils", "retinol", "salicylic_acid",
                                "chemical_sunscreens"])
    bad = [product("Parfum"), product("Alcohol"), product("Octocrylene", step="sunscreen"),
           product("Retinol"), product("Salicylic Acid"), product("Rosmarinus Officinalis Leaf Oil")]
    assert all(not assess(p, u, ALL_RULES).eligible for p in bad)
    gentle = assess(product("Water", "Centella Asiatica Extract", "Ceramide NP"), u, ALL_RULES)
    assert gentle.eligible and gentle.rule_score > 0


def test_edge_user_with_no_photo_no_weather_keeps_whole_catalogue(user):
    results = apply_rules(user(goals=[]), load_products())
    assert all(r.eligible for r in results)


def test_rule_score_ignores_exclusions_and_sums_cautions_and_benefits(user):
    u = user(oiliness="very_oily", oil_location="all_over", tightness="never", pregnant="yes")
    a = assess(product("Retinol", tags={"Good For Oily Skin", "May Worsen Oily Skin"}), u, ALL_RULES)
    assert not a.eligible
    assert a.rule_score == pytest.approx(sum(f.weight for f in a.findings if f.action is not Action.EXCLUDE))


# S5: ingredients to avoid per reported condition (cautions naming the ingredients found)

def test_rosacea_cautions_witch_hazel_menthol_alcohol_acids_sulfates(user):
    u = user(known_conditions=["rosacea"])
    f = fired(u, product("Water", "Hamamelis Virginiana (Witch Hazel) Water", "Menthol"), "S5_rosacea_avoid")
    assert f.action is Action.CAUTION and f.reason == (
        "Contains menthol (Menthol) and witch hazel (Hamamelis Virginiana (Witch Hazel) Water), "
        "which can cause redness, flushing and irritation with rosacea")
    for ing in ("Alcohol Denat.", "Salicylic Acid", "Glycolic Acid"):
        assert fired(u, product("Water", ing), "S5_rosacea_avoid") is not None, ing
    assert fired(u, product("Water", "Glycerin", "Centella Asiatica Extract"), "S5_rosacea_avoid") is None


def test_melasma_cautions_citrus_oils_hydroquinone_steroids_mercury_exfoliants(user):
    u = user(known_conditions=["melasma"])
    assert not u.medical_conditions   # melasma is not a medical condition, but S5 still applies
    f = fired(u, product("Water", "Citrus Aurantium Dulcis (Orange) Peel Oil"), "S5_melasma_avoid")
    assert f.reason == ("Contains citrus oils (Citrus Aurantium Dulcis (Orange) Peel Oil), "
                        "which can worsen pigmentation and irritate the skin with melasma")
    for ing in ("Hydroquinone", "Lactic Acid"):
        assert fired(u, product("Water", ing), "S5_melasma_avoid") is not None, ing
    assert fired(u, product(name="Brightening Peach Scrub"), "S5_melasma_avoid").reason.startswith(
        "Contains a physical scrub, which")
    # citrus extracts and fruit water are not oils
    assert fired(u, product("Water", "Citrus Junos Fruit Extract"), "S5_melasma_avoid") is None


def test_dermatitis_cautions_preservative_and_surfactant_allergens(user):
    u = user(known_conditions=["dermatitis"])
    for ing in ("Cocamidopropyl Betaine",):
        f = fired(u, product("Water", ing), "S5_dermatitis_avoid")
        assert f is not None and f.reason.endswith("can trigger allergic reactions, itching and rashes with dermatitis"), ing
    assert fired(u, product("Water", "Sodium Cocoyl Glycinate"), "S5_dermatitis_avoid") is None


def test_seborrheic_dermatitis_cautions_oils_butters_and_fatty_esters(user):
    u = user(known_conditions=["seborrheic_dermatitis"])
    for ing in ("Cocos Nucifera (Coconut) Oil", "Olea Europaea (Olive) Fruit Oil", "Butyrospermum Parkii (Shea) Butter",
                "Theobroma Cacao (Cocoa) Seed Butter", "Isopropyl Myristate", "Ethylhexyl Palmitate"):
        assert fired(u, product("Water", ing), "S5_seborrheic_dermatitis_avoid") is not None, ing
    f = fired(u, product("Water", "Cocos Nucifera (Coconut) Oil"), "S5_seborrheic_dermatitis_avoid")
    assert f.reason.endswith("may worsen yeast-related irritation and flaking with seborrheic dermatitis")
    # olive-derived emulsifiers and leaf extracts are not oils
    assert fired(u, product("Water", "Cetearyl Olivate", "Olea Europaea (Olive) Leaf Extract"),
                 "S5_seborrheic_dermatitis_avoid") is None


def test_eczema_cautions_alcohol_sulfates_lanolin_acids_retinoids(user):
    u = user(known_conditions=["eczema"])
    for ing in ("Alcohol Denat.", "Glycolic Acid", "Retinol"):
        assert fired(u, product("Water", ing), "S5_eczema_avoid") is not None, ing
    assert fired(u, product("Water", "Ceramide NP"), "S5_eczema_avoid") is None


def test_psoriasis_cautions_alcohol_scrubs_sulfates_exfoliants(user):
    u = user(known_conditions=["psoriasis"])
    for ing in ("Alcohol Denat.", "Salicylic Acid"):
        assert fired(u, product("Water", ing), "S5_psoriasis_avoid") is not None, ing
    f = fired(u, product(name="Sugar Body Scrub"), "S5_psoriasis_avoid")
    assert f.reason == "Contains a physical scrub, which can irritate the skin and trigger new patches with psoriasis"


def test_condition_avoid_rules_only_apply_to_the_reported_condition(user):
    witch_hazel = product("Water", "Hamamelis Virginiana Water")
    assert fired(user(known_conditions=["none"]), witch_hazel, "S5_rosacea_avoid") is None
    assert fired(user(known_conditions=["eczema"]), witch_hazel, "S5_rosacea_avoid") is None
    # a condition typed under "Other" has no table entry
    u = user(known_conditions=["other"], known_conditions_other="Perioral dermatitis")
    assert fired(u, product("Water", "Retinol"), "S5_eczema_avoid") is None
    assert fired(u, product("Water", "Lanolin"), "S5_eczema_exclude") is None


def test_clear_allergens_are_excluded_per_condition(user):
    cases = {
        "rosacea": ["Sodium Laureth Sulfate"],
        "melasma": ["Hydrocortisone", "Mercury"],
        "dermatitis": ["Methylisothiazolinone", "DMDM Hydantoin", "Sodium Lauryl Sulfate"],
        "eczema": ["Sodium Lauryl Sulfate", "Lanolin"],
        "psoriasis": ["Ammonium Lauryl Sulfate"],
    }
    for condition, ingredients in cases.items():
        u = user(known_conditions=[condition])
        for ing in ingredients:
            f = fired(u, product("Water", ing), f"S5_{condition}_exclude")
            assert f is not None and f.action is Action.EXCLUDE, (condition, ing)
    f = fired(user(known_conditions=["eczema"]), product("Water", "Lanolin"), "S5_eczema_exclude")
    assert f.reason == ("Contains lanolin (Lanolin), which can damage the skin barrier and trigger dryness "
                        "and itching with eczema")


def test_excluded_allergens_are_not_also_cautioned(user):
    # the caution rule leaves out what the exclude rule removes, so the reason never names it twice
    u = user(known_conditions=["eczema"])
    assert fired(u, product("Water", "Lanolin"), "S5_eczema_avoid") is None
    # milder surfactants and the broad groups stay cautions, never exclusions
    assert fired(user(known_conditions=["dermatitis"]), product("Water", "Cocamidopropyl Betaine"),
                 "S5_dermatitis_exclude") is None
    assert fired(u, product("Water", "Alcohol Denat."), "S5_eczema_exclude") is None


def test_condition_avoid_names_every_ingredient_found(user):
    u = user(known_conditions=["eczema"])
    f = fired(u, product("Water", "Alcohol Denat.", "Glycolic Acid", "Retinol"), "S5_eczema_avoid")
    assert f.reason == ("Contains drying alcohol (Alcohol Denat.), AHA/BHA exfoliating acids (Glycolic Acid) and retinoids (Retinol), "
                        "which can damage the skin barrier and trigger dryness and itching with eczema")


def test_sensitive_cautions_a_single_strong_acid(user):
    u = user(sensitivity="moderately")
    f = fired(u, product("Water", "Glycolic Acid", step="exfoliator"), "S4_sensitive_strong_exfoliant")
    assert f.action is Action.CAUTION
    assert f.reason == "Contains Glycolic Acid, a strong exfoliant that may irritate sensitive skin"
    assert fired(u, product("Water", "Salicylic Acid", step="exfoliator"), "S4_sensitive_strong_exfoliant") is not None
    assert fired(u, product("Water", "Glycolic Acid", "Tartaric Acid", step="exfoliator"),
                 "S4_sensitive_strong_exfoliant").reason == (
        "Contains Glycolic Acid and Tartaric Acid, strong exfoliants that may irritate sensitive skin")


def test_sensitive_cautions_a_physical_scrub(user):
    f = fired(user(reacts_to_products="yes"), product(name="Black Sugar Scrub", step="exfoliator"), "S4_sensitive_strong_exfoliant")
    assert f.reason == "A physical scrub, a strong exfoliator that may irritate sensitive skin"


def test_strong_exfoliant_caution_skips_gentle_and_non_sensitive(user):
    u = user(sensitivity="highly")
    assert fired(u, product("Water", "Gluconolactone", step="exfoliator"), "S4_sensitive_strong_exfoliant") is None   # PHA: gentle
    assert fired(u, product("Water", "Kaolin", step="exfoliator"), "S4_sensitive_strong_exfoliant") is None
    not_sensitive = user(sensitivity="slightly", reacts_to_products="sometimes")
    assert fired(not_sensitive, product("Water", "Glycolic Acid", step="exfoliator"), "S4_sensitive_strong_exfoliant") is None


def test_strong_exfoliant_caution_only_in_the_exfoliator_step(user):
    # lactic acid in a sunscreen or sheet mask is usually a small amount (e.g. a pH adjuster)
    u = user(sensitivity="highly")
    for step in ("sunscreen", "sheet_mask", "moisturizer", "toner"):
        assert fired(u, product("Water", "Lactic Acid", step=step), "S4_sensitive_strong_exfoliant") is None, step


def test_strong_exfoliant_caution_is_not_repeated_by_other_rules(user):
    u = user(sensitivity="highly")
    # several acid types: I2_multi_acid_sensitive already cautions it
    assert fired(u, product("Water", "Glycolic Acid", "Salicylic Acid", step="exfoliator"), "S4_sensitive_strong_exfoliant") is None
    # rosacea's own rule (S5) already names AHA/BHA acids, but not scrubs
    rosacea = user(known_conditions=["rosacea"])
    assert fired(rosacea, product("Water", "Lactic Acid", step="exfoliator"), "S4_sensitive_strong_exfoliant") is None
    assert fired(rosacea, product(name="Peach Scrub", step="exfoliator"), "S4_sensitive_strong_exfoliant") is not None
    # psoriasis' own rule names both
    assert fired(user(known_conditions=["psoriasis"]), product(name="Peach Scrub", step="exfoliator"),
                 "S4_sensitive_strong_exfoliant") is None


def test_rule_ids_unique():
    ids = [r.id for r in ALL_RULES]
    assert len(ids) == len(set(ids))


def test_every_rule_is_tested():
    """Runs last in this file: every rule must have been fired by a test above."""
    untested = {r.id for r in ALL_RULES} - TESTED
    assert not untested, f"Rules without a test: {sorted(untested)}"


def test_sun_rules_use_peak_uv_not_daily_average(user):
    # Typical Malaysian day: average UV over daylight ~4 (moderate), peak 10 (very high)
    env = EnvironmentData(28, 80, uv_index=4.1, uv_max=10.0)
    assert env.flags["high_uv"] and env.uv_level == "very_high"
    f = fired(user(environment=env), product(step="sunscreen"), "E1_uv_sunscreen")
    assert f is not None and "peaks at 10" in f.reason


def test_missing_uv_turns_off_sun_rules(user):
    env = EnvironmentData(28, 80, uv_index=None)
    assert env.flags["high_uv"] is False and env.uv_level is None
    assert fired(user(environment=env), product("Glycolic Acid"), "E1_uv_photosensitising") is None
