import json

import pytest

from skiniq.config import SKIN_CONDITIONS, SKIN_TYPES
from skiniq.environment import EnvironmentData
from skiniq.fusion import USCE, ImageAnalysis, build_usce


# ---- environment ----------------------------------------------------------------------

@pytest.mark.parametrize(
    "uv, level",
    [(0, "low"), (2.9, "low"), (3, "moderate"), (6, "high"), (8, "very_high"), (11, "extreme")],
)
def test_uv_level_follows_who_categories(uv, level):
    assert EnvironmentData(25, 50, uv).uv_level == level


def test_environment_flags_for_hot_humid_high_uv(kl_afternoon):
    assert kl_afternoon.flags == {"high_uv": True, "humid": True, "dry_air": False, "hot": True, "cold": False}


def test_environment_flags_for_cold_dry_air():
    flags = EnvironmentData(temperature_c=5, humidity_pct=30, uv_index=1).flags
    assert flags["cold"] and flags["dry_air"] and not flags["humid"] and not flags["high_uv"]


@pytest.mark.parametrize("humidity, uv", [(-1, 3), (101, 3), (50, -0.5)])
def test_environment_rejects_impossible_values(humidity, uv):
    with pytest.raises(ValueError):
        EnvironmentData(25, humidity, uv)


# ---- image analysis -------------------------------------------------------------------

def test_image_analysis_rejects_missing_condition():
    probs = {c: 1 / 5 for c in SKIN_CONDITIONS[:5]}
    with pytest.raises(ValueError, match="exactly"):
        ImageAnalysis(conditions=probs)


def test_image_analysis_rejects_probabilities_not_summing_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        ImageAnalysis(conditions={c: 0.5 for c in SKIN_CONDITIONS})


# ---- skin type ------------------------------------------------------------------------

def test_skin_type_comes_from_questionnaire(answers, image):
    usce = build_usce(answers(oiliness="very_oily", oil_location="all_over", tightness="never"), image(acne=0.9))
    assert usce.skin_type == "oily"
    assert usce.skin_type_source == "questionnaire"
    assert usce.skin_type_reasons


def test_image_skin_type_ignored_at_default_weight(answers):
    photo_says_dry = ImageAnalysis(
        conditions={c: 1 / 6 for c in SKIN_CONDITIONS},
        skin_type={"normal": 0, "oily": 0, "dry": 1.0, "combination": 0},
    )
    usce = build_usce(answers(), photo_says_dry)
    assert usce.skin_type == "normal"
    assert usce.skin_type_source == "questionnaire"


def test_image_skin_type_blends_when_weight_set(answers):
    photo_says_dry = ImageAnalysis(
        conditions={c: 1 / 6 for c in SKIN_CONDITIONS},
        skin_type={"normal": 0, "oily": 0, "dry": 1.0, "combination": 0},
    )
    usce = build_usce(answers(), photo_says_dry, skin_type_image_weight=0.9)
    assert usce.skin_type == "dry"
    assert usce.skin_type_source == "questionnaire (10%) + photo (90%)"
    assert sum(usce.skin_type_scores.values()) == pytest.approx(1, abs=1e-3)


# ---- condition concerns ---------------------------------------------------------------

def test_confident_photo_condition_is_detected(answers, image):
    usce = build_usce(answers(), image(acne=0.85))
    assert usce.detected_conditions == ["acne"]
    assert usce.concerns["acne"].sources == ["photo"]


def test_unsure_photo_gives_possible_not_detected(answers, image):
    # No "clear skin" class: a spread-out prediction must not be reported as a detection
    usce = build_usce(answers(age_group="26_35"), image(redness=0.35, wrinkles=0.3))
    assert usce.detected_conditions == []
    assert usce.possible_conditions == ["redness", "wrinkles"]


def test_known_condition_raises_concern_without_photo(answers):
    usce = build_usce(answers(known_conditions=["melasma"]))
    assert not usce.has_photo
    assert usce.concerns["hyperpigmentation"].status == "detected"
    assert usce.concerns["hyperpigmentation"].sources == ["questionnaire"]
    assert usce.concerns["hyperpigmentation"].photo is None


def test_photo_and_questionnaire_agree_lists_both_sources(answers, image):
    usce = build_usce(answers(breakouts="frequently"), image(acne=0.6))
    assert usce.concerns["acne"].score == pytest.approx(0.7)
    assert usce.concerns["acne"].sources == ["photo", "questionnaire"]


@pytest.mark.parametrize("breakouts, status", [("frequently", "detected"), ("occasionally", "possible"), ("never", "none")])
def test_breakout_frequency_sets_acne_concern(answers, breakouts, status):
    assert build_usce(answers(breakouts=breakouts)).concerns["acne"].status == status


def test_rosacea_counts_as_redness_and_medical_condition(answers):
    usce = build_usce(answers(known_conditions=["rosacea"]))
    assert usce.concerns["redness"].status == "detected"
    assert usce.medical_conditions == ["rosacea"]
    assert usce.is_sensitive


# ---- sensitivity and safety -----------------------------------------------------------

@pytest.mark.parametrize(
    "sensitivity, reacts, expected",
    [("not", "no", False), ("slightly", "sometimes", False), ("moderately", "no", True), ("not", "yes", True)],
)
def test_sensitive_flag(answers, sensitivity, reacts, expected):
    assert build_usce(answers(sensitivity=sensitivity, reacts_to_products=reacts)).is_sensitive is expected


def test_pregnancy_flag(answers):
    assert build_usce(answers(pregnant="yes")).pregnant is True


# ---- answer validation ----------------------------------------------------------------

@pytest.mark.parametrize("missing", ["age_group", "gender", "pregnant", "sensitivity", "reacts_to_products", "breakouts"])
def test_missing_required_answer_raises(answers, missing):
    a = answers()
    del a[missing]
    with pytest.raises(ValueError, match=missing):
        build_usce(a)


def test_invalid_multi_select_option_raises(answers):
    with pytest.raises(ValueError, match="avoid_ingredients"):
        build_usce(answers(avoid_ingredients=["parabens"]))


def test_none_option_is_dropped_from_multi_select(answers):
    usce = build_usce(answers(avoid_ingredients=["none", "fragrance"], known_conditions=["none"]))
    assert usce.avoid_ingredients == ["fragrance"]
    assert usce.medical_conditions == []


def test_multi_select_accepts_single_string(answers):
    assert build_usce(answers(goals="brightening")).goals == ["brightening"]


# ---- embedding and serialisation ------------------------------------------------------

def test_vector_matches_feature_names_and_is_scaled(answers, image, kl_afternoon):
    usce = build_usce(answers(avoid_ingredients=["fragrance"]), image(acne=0.9), kl_afternoon)
    vec = usce.vector()
    assert len(vec) == len(USCE.feature_names()) == 50
    assert all(0 <= v <= 1 for v in vec)
    named = dict(zip(USCE.feature_names(), vec))
    assert named["concern:acne"] == pytest.approx(0.9)
    assert named["avoid:fragrance"] == 1.0 and named["avoid:alcohol"] == 0.0
    assert named["env:high_uv"] == 1.0 and named["env:known"] == 1.0
    assert sum(named[f"skin_type:{t}"] for t in SKIN_TYPES) == pytest.approx(1, abs=1e-3)


def test_missing_environment_gives_zero_env_features(answers):
    named = dict(zip(USCE.feature_names(), build_usce(answers()).vector()))
    assert all(v == 0 for k, v in named.items() if k.startswith("env:"))
    assert build_usce(answers()).env_flags["high_uv"] is False


def test_to_dict_is_json_serialisable(answers, image, kl_afternoon):
    d = build_usce(answers(breakouts="frequently"), image(acne=0.7), kl_afternoon).to_dict()
    restored = json.loads(json.dumps(d))
    assert restored["skin_type"] == "normal"
    assert restored["detected_conditions"] == ["acne"]
    assert restored["environment"]["uv_level"] == "very_high"
    assert list(restored["concerns"])[0] == "acne"  # highest concern first


# ---- multi-label / region input -------------------------------------------------------

def multi(**probs):
    return {c: probs.get(c, 0.05) for c in SKIN_CONDITIONS}


def test_independent_probabilities_need_not_sum_to_one(answers):
    img = ImageAnalysis(conditions=multi(acne=0.9, blackheads=0.8, hyperpigmentation=0.7), independent=True)
    usce = build_usce(answers(), img)
    assert usce.detected_conditions == ["acne", "blackheads", "hyperpigmentation"]


def test_single_label_input_still_must_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        ImageAnalysis(conditions=multi(acne=0.9, blackheads=0.8))


def test_per_concern_threshold_decides_photo_detection(answers):
    thresholds = {c: 0.5 for c in SKIN_CONDITIONS} | {"redness": 0.3, "acne": 0.8}
    img = ImageAnalysis(conditions=multi(redness=0.35, acne=0.6), independent=True, thresholds=thresholds)
    usce = build_usce(answers(), img)
    assert usce.concerns["redness"].status == "detected"   # 0.35 >= its tuned 0.3
    assert usce.concerns["acne"].status == "possible"      # 0.6 < its tuned 0.8


def test_self_report_still_detects_when_photo_threshold_is_high(answers):
    thresholds = {c: 0.9 for c in SKIN_CONDITIONS}
    img = ImageAnalysis(conditions=multi(acne=0.6), independent=True, thresholds=thresholds)
    assert build_usce(answers(breakouts="frequently"), img).concerns["acne"].status == "detected"


def test_thresholds_must_cover_every_concern():
    with pytest.raises(ValueError, match="thresholds"):
        ImageAnalysis(conditions=multi(), independent=True, thresholds={"acne": 0.5})


def test_locations_reach_the_concern(answers):
    img = ImageAnalysis(conditions=multi(blackheads=0.9), independent=True,
                        locations={"blackheads": ["nose", "chin"]})
    usce = build_usce(answers(), img)
    assert usce.concerns["blackheads"].locations == ["nose", "chin"]
    assert usce.to_dict()["concerns"]["blackheads"]["locations"] == ["nose", "chin"]


def test_photo_detection_below_possible_level_still_names_the_photo(answers):
    thresholds = {c: 0.5 for c in SKIN_CONDITIONS} | {"blackheads": 0.15}
    img = ImageAnalysis(conditions=multi(blackheads=0.17), independent=True, thresholds=thresholds)
    c = build_usce(answers(), img).concerns["blackheads"]
    assert c.status == "detected" and c.sources == ["photo"]


# ---- updated questionnaire: gender and "Other" answers --------------------------------

def test_male_user_is_never_treated_as_pregnant(answers):
    assert build_usce(answers(gender="male", pregnant="yes")).pregnant is False
    assert build_usce(answers(gender="female", pregnant="yes")).pregnant is True


def test_gender_is_required(answers):
    a = answers()
    a["gender"] = "other"
    with pytest.raises(ValueError, match="gender"):
        build_usce(a)


def test_other_is_not_part_of_the_fixed_avoid_features(answers):
    usce = build_usce(answers(avoid_ingredients=["fragrance", "other"], avoid_other="Niacinamide"))
    assert usce.avoid_ingredients == ["fragrance"] and usce.avoid_custom == ["Niacinamide"]
    assert len(usce.vector()) == len(USCE.feature_names()) == 50


def test_preferred_ingredients_are_read_and_typed_ones_standardized(answers):
    usce = build_usce(answers(prefer_ingredients=["niacinamide", "other"], prefer_other="vitamin C, snail"))
    assert usce.prefer_ingredients == ["niacinamide"]
    assert usce.prefer_custom[0] == "Ascorbic Acid" and len(usce.prefer_custom) == 2
    named = dict(zip(USCE.feature_names(), usce.vector()))
    assert named["prefer:niacinamide"] == 1.0 and named["prefer:ceramides"] == 0.0


def test_no_preference_is_empty(answers):
    assert build_usce(answers(prefer_ingredients=["none"])).prefer_ingredients == []
    assert build_usce(answers()).prefer_custom == []   # older answers without question 12


def test_removed_condition_options_are_rejected(answers):
    with pytest.raises(ValueError, match="known_conditions"):
        build_usce(answers(known_conditions=["acne"]))


def test_sunscreen_tip_says_reapply_every_4_hours_on_high_uv_days(answers, kl_afternoon):
    from skiniq.explain import personalised_advice
    high = personalised_advice(build_usce(answers(), environment=kl_afternoon))
    assert any("reapply every 4 hours outdoors" in t for t in high)
    low = personalised_advice(build_usce(answers(), environment=EnvironmentData(25, 50, 1)))
    assert "Use sunscreen every morning, even on cloudy days." in low


@pytest.mark.parametrize("melasma, photo, expected", [
    (True, 0.05, "You reported melasma, a type of hyperpigmentation"),                 # answer only
    (False, 0.9, "Your photo showed signs of hyperpigmentation. Dark spots take time to fade"),  # photo only
    (True, 0.9, "You reported melasma, and your photo also showed signs of hyperpigmentation. Both"),
])
def test_dark_spot_tip_names_where_the_dark_spots_came_from(answers, image, kl_afternoon, melasma, photo, expected):
    from skiniq.explain import personalised_advice
    given = answers(known_conditions=["melasma"]) if melasma else answers()
    tips = [t for t in personalised_advice(build_usce(given, image(hyperpigmentation=photo), kl_afternoon))
            if "hyperpigmentation" in t.lower()]
    assert len(tips) == 1 and tips[0].startswith(expected)
    assert ("melasma" in tips[0]) == melasma


def _condition_tips(answers, **given):
    from skiniq.explain import personalised_advice
    return [t for t in personalised_advice(build_usce(answers(**given))) if t.startswith("For your")]


def test_condition_tip_names_what_was_left_out_and_cautioned(answers):
    assert _condition_tips(answers, known_conditions=["eczema"]) == [
        "For your eczema: fragrance, essential oils, harsh sulfates and lanolin were excluded, "
        "and drying alcohol, AHA/BHA exfoliating acids and retinoids are marked with a caution, "
        "as they can make eczema worse. See a dermatologist if it flares."]


def test_condition_tip_uses_singular_for_one_cautioned_ingredient(answers):
    (tip,) = _condition_tips(answers, known_conditions=["dermatitis"])
    assert tip.endswith("and cocamidopropyl betaine is marked with a caution, as it can make dermatitis worse. "
                        "See a dermatologist if it flares.")


def test_condition_tip_covers_melasma_without_fragrance_exclusion(answers):
    # melasma is not a medical condition: fragrance stays allowed, its own rules still apply
    (tip,) = _condition_tips(answers, known_conditions=["melasma"])
    assert tip.startswith("For your melasma: steroids and mercury were excluded")
    assert "fragrance" not in tip and "citrus oils" in tip and "physical scrubs" in tip


def test_condition_tip_joins_two_conditions_in_questionnaire_order(answers):
    (tip,) = _condition_tips(answers, known_conditions=["eczema", "rosacea"])
    assert tip.startswith("For your rosacea and eczema: ")
    assert "make these conditions worse" in tip and tip.endswith("See a dermatologist if they flare.")


def test_condition_tip_is_short_for_many_conditions(answers):
    (tip,) = _condition_tips(answers, known_conditions=["rosacea", "melasma", "dermatitis",
                                                        "seborrheic_dermatitis", "eczema", "psoriasis"])
    assert tip.startswith("For your rosacea, eczema, psoriasis, melasma, dermatitis and seborrheic dermatitis: "
                          "fragrance, essential oils and other ingredients")
    # two conditions with many ingredients between them also use the short form
    (tip,) = _condition_tips(answers, known_conditions=["melasma", "seborrheic_dermatitis"])
    assert "other ingredients that can trigger these conditions" in tip


def test_condition_tip_for_a_typed_condition_and_none(answers):
    assert _condition_tips(answers, known_conditions=["other"], known_conditions_other="Perioral dermatitis") == [
        "For your Perioral dermatitis: fragrance and essential oils were excluded. "
        "See a dermatologist if it flares."]
    assert _condition_tips(answers) == []


def test_dark_spot_tip_comes_right_after_the_sunscreen_tip(answers, image, kl_afternoon):
    from skiniq.explain import personalised_advice
    tips = personalised_advice(build_usce(answers(known_conditions=["melasma"]), image(hyperpigmentation=0.9),
                                          kl_afternoon))
    assert tips[0].startswith("UV peaks at") and tips[1].startswith("You reported melasma, and your photo")


def _advice(answers, environment=None, **given):
    from skiniq.explain import personalised_advice
    return personalised_advice(build_usce(answers(**given), environment=environment))


def test_advice_order_weather_then_skin_then_conditions_then_safety(answers, kl_afternoon):
    tips = _advice(answers, kl_afternoon, oiliness="very_oily", oil_location="all_over", tightness="never",
                   breakouts="frequently", known_conditions=["rosacea"], pregnant="yes")
    starts = [t.split(":")[0].split(",")[0] for t in tips]
    assert starts == ["UV peaks at 10 today", "Hot", "Oily areas still need moisturizer", "Acne",
                      "For your rosacea", "Sensitive skin", "Pregnancy or breastfeeding", "Ages 18–25",
                      "Since you have rosacea"]


@pytest.mark.parametrize("given, reason", [
    ({"sensitivity": "highly"}, "have sensitive skin"),
    ({"reacts_to_products": "yes"}, "have sensitive skin"),
    ({"known_conditions": ["eczema"]}, "have eczema"),
    ({"sensitivity": "moderately", "known_conditions": ["rosacea", "psoriasis"]}, "have sensitive skin, rosacea and psoriasis"),
    ({"pregnant": "yes"}, "are pregnant or breastfeeding"),
    ({"known_conditions": ["eczema"], "pregnant": "yes"}, "have eczema, and are pregnant or breastfeeding"),
])
def test_simple_routine_tip_names_why(answers, given, reason):
    tip = _advice(answers, **given)[-1]
    assert tip == (f"Since you {reason}, it is advised to keep your daily routine simple with 3–4 essential steps: "
                   "Cleanser → Serum (optional) → Moisturizer → Sunscreen (AM). You can still explore the full "
                   "10-step Korean skincare routine, but focus on gentle, suitable products that meet your skin's needs.")


def test_no_simple_routine_tip_otherwise(answers):
    # slightly sensitive, sometimes reacts, melasma only: none of the three groups
    tips = _advice(answers, sensitivity="slightly", reacts_to_products="sometimes", known_conditions=["melasma"])
    assert not any(t.startswith("Since you") for t in tips)


@pytest.mark.parametrize("age, tip", [
    ("18_25", "Ages 18–25: common concerns include hormonal acne, excess oil, uneven skin texture and early sun damage. "
              "Focus on maintaining healthy skin with a simple routine. Prioritize hydration, sun protection and "
              "products that address your current skin concerns. Avoid over-exfoliation to protect the skin barrier."),
    ("50_plus", "Ages 50+: common concerns include noticeable dryness, thinning skin, loss of firmness, deeper "
                "wrinkles and age spots. Focus on intensive hydration, gentle non-stripping cleansers, nourishing moisturizers and "
                "daily sun protection. Consider regular skin checks with a healthcare professional."),
])
def test_age_tip_comes_last_without_a_simple_routine(answers, age, tip):
    assert _advice(answers, age_group=age)[-1] == tip


# ---- wrinkles only from age 26 ------------------------------------------------------------

@pytest.mark.parametrize("age_group", ["18_25"])
def test_wrinkles_from_the_photo_are_not_reported_under_26(answers, age_group):
    img = ImageAnalysis(conditions=multi(wrinkles=0.95, acne=0.9), independent=True)
    usce = build_usce(answers(age_group=age_group), img)
    w = usce.concerns["wrinkles"]
    assert w.status == "none" and w.photo_status == "none" and w.photo is None
    assert w.sources == [] and w.score == 0 and w.locations == []
    assert "wrinkles" not in usce.detected_conditions + usce.possible_conditions
    assert usce.concerns["acne"].status == "detected"  # other concerns unaffected


@pytest.mark.parametrize("age_group", ["26_35", "36_49", "50_plus"])
def test_wrinkles_from_the_photo_are_reported_from_26(answers, age_group):
    img = ImageAnalysis(conditions=multi(wrinkles=0.95), independent=True)
    w = build_usce(answers(age_group=age_group), img).concerns["wrinkles"]
    assert w.status == "detected" and w.sources == ["photo"] and w.photo == 0.95


def test_under_26_a_possible_wrinkle_is_not_shown_either(answers):
    img = ImageAnalysis(conditions=multi(wrinkles=0.3), independent=True)
    assert build_usce(answers(age_group="18_25"), img).concerns["wrinkles"].status == "none"
    assert build_usce(answers(age_group="26_35"), img).concerns["wrinkles"].status == "possible"


def test_under_26_anti_aging_goal_still_works_without_a_wrinkle_detection(answers):
    """The age rule hides the photo's wrinkle result, not the user's own anti-aging goal."""
    img = ImageAnalysis(conditions=multi(wrinkles=0.95), independent=True)
    usce = build_usce(answers(age_group="18_25", goals=["anti_aging"]), img)
    assert usce.concerns["wrinkles"].status == "none" and "anti_aging" in usce.goals


def test_listed_medical_conditions_are_vector_features_and_typed_ones_are_not(answers):
    usce = build_usce(answers(known_conditions=["eczema", "other"], known_conditions_other="lupus"))
    named = dict(zip(USCE.feature_names(), usce.vector()))
    assert named["medical:eczema"] == 1.0 and named["medical:rosacea"] == 0.0
    assert "lupus" in usce.medical_conditions  # typed condition kept in the list for the safety rules
    assert not any("lupus" in k for k in named)
    assert len(usce.vector()) == 50


def test_no_medical_condition_gives_zero_medical_features(answers):
    named = dict(zip(USCE.feature_names(), build_usce(answers()).vector()))
    assert all(v == 0 for k, v in named.items() if k.startswith("medical:"))
