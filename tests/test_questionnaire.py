import itertools

import pytest

from skiniq.config import SKIN_TYPES
from skiniq.questionnaire import (
    QUESTIONS,
    QUESTIONS_BY_ID,
    SECTIONS,
    SKIN_TYPE_EVIDENCE,
    assess_skin_type,
    explain_skin_type,
)


def test_appendix_a_questions_present():
    numbers = [q.number for q in QUESTIONS]
    assert numbers == ["1", "2", "", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13"]  # "" = pregnancy follow-up
    assert QUESTIONS_BY_ID["pregnant"].number == "" and QUESTIONS_BY_ID["oil_location"].number == "8"
    assert len(QUESTIONS_BY_ID) == len(QUESTIONS)
    assert [len([q for q in QUESTIONS if q.section == s]) for s in SECTIONS] == [4, 7, 1, 2]  # Q4 sensitivity is in Section B (Appendix C)
    assert QUESTIONS_BY_ID["prefer_ingredients"].number == "12" and QUESTIONS_BY_ID["avoid_ingredients"].number == "13"
    assert "other" in QUESTIONS_BY_ID["prefer_ingredients"].options and QUESTIONS_BY_ID["prefer_ingredients"].other_id
    assert list(QUESTIONS_BY_ID["age_group"].options.values()) == ["18–25", "26–35", "36–49", "50 and above"]
    assert "other" in QUESTIONS_BY_ID["known_conditions"].options and QUESTIONS_BY_ID["known_conditions"].other_id
    assert "other" in QUESTIONS_BY_ID["avoid_ingredients"].options and QUESTIONS_BY_ID["avoid_ingredients"].other_id


@pytest.mark.parametrize("answers, label, expect", [
    (dict(oiliness="very_oily", oil_location="all_over", tightness="rarely", flakiness="no"), "oily",
     ["very oily all over your face", "rarely feels tight", "sebum"]),
    (dict(oiliness="dry", oil_location="t_zone", tightness="often", flakiness="yes"), "dry",
     ["stays dry during the day", "often feels tight"]),   # location ignored when skin is dry
    (dict(oiliness="slightly_oily", oil_location="t_zone", tightness="often", flakiness="yes"), "combination",
     ["T-zone", "typical sign of combination skin"]),
])
def test_skin_type_explanation_is_plain_text(answers, label, expect):
    text = explain_skin_type(answers, label)
    assert all(e in text for e in expect)
    assert "?" not in text  # explains in sentences, does not repeat the questions
    assert 2 <= text.count(". ") + 1 <= 3


@pytest.mark.parametrize("answers, label, said, left_out", [
    # flakiness "sometimes" and tightness "sometimes" point to dry/combination, not oily: left out
    (dict(oiliness="slightly_oily", oil_location="all_over", tightness="sometimes", flakiness="sometimes"), "oily",
     "Your answers point to oily skin: your skin gets slightly oily all over your face during the day.",
     ["tight", "dry patches"]),
    (dict(oiliness="very_oily", oil_location="nowhere", tightness="often", flakiness="yes"), "dry",
     "Your answers point to dry skin: your skin has no shiny areas, it often feels tight after washing, "
     "and you often get dry or flaky patches.", ["very oily"]),
    (dict(oiliness="slightly_oily", oil_location="all_over", tightness="rarely", flakiness="yes"), "combination",
     "Your answers point to combination skin: your skin gets slightly oily during the day "
     "and you often get dry or flaky patches.", ["all over", "rarely"]),
])
def test_skin_type_explanation_names_only_the_answers_behind_it(answers, label, said, left_out):
    assert assess_skin_type(answers).label == label
    text = explain_skin_type(answers, label)
    assert text.startswith(said)
    first = text.split(". ")[0]
    assert not any(w in first for w in left_out)


def test_results_list_every_answer_behind_the_skin_type(answers):
    from skiniq.explain import explain_skin_analysis
    from skiniq.fusion import build_usce

    skin = dict(oiliness="very_oily", oil_location="t_zone", tightness="often", flakiness="yes")
    reasons = explain_skin_analysis(build_usce(answers(**skin)))["skin_type_reasons"]
    assert reasons == assess_skin_type(skin).reasons and len(reasons) == 5


def test_oil_location_has_no_not_sure_option():
    assert list(QUESTIONS_BY_ID["oil_location"].options) == ["nowhere", "t_zone", "all_over"]  # "no" to "yes"
    with pytest.raises(ValueError):
        assess_skin_type({"oiliness": "dry", "oil_location": "not_sure", "tightness": "often", "flakiness": "yes"})


def test_evidence_uses_valid_options_and_skin_types():
    for qid, table in SKIN_TYPE_EVIDENCE.items():
        assert set(table) == set(QUESTIONS_BY_ID[qid].options), qid
        for pts in table.values():
            assert set(pts) <= set(SKIN_TYPES)


@pytest.mark.parametrize(
    "answers, expected",
    [
        ({"oiliness": "very_oily", "oil_location": "all_over", "tightness": "never", "flakiness": "no"}, "oily"),
        ({"oiliness": "slightly_oily", "oil_location": "t_zone", "tightness": "sometimes", "flakiness": "sometimes"},
         "combination"),
        ({"oiliness": "dry", "oil_location": "nowhere", "tightness": "often", "flakiness": "yes"}, "dry"),
        ({"oiliness": "balanced", "oil_location": "nowhere", "tightness": "rarely", "flakiness": "no"}, "normal"),
        # Edge cases
        ({"oiliness": "very_oily", "oil_location": "t_zone", "tightness": "never", "flakiness": "no"}, "combination"),
        # Oil plus dry patches is combination by definition
        ({"oiliness": "slightly_oily", "oil_location": "all_over", "tightness": "often", "flakiness": "yes"},
         "combination"),
        # Says "dry" but also flaky with no oil anywhere: dry, not combination
        ({"oiliness": "dry", "oil_location": "nowhere", "tightness": "sometimes", "flakiness": "yes"}, "dry"),
        ({"oiliness": "balanced", "oil_location": "nowhere", "tightness": "never", "flakiness": "no"}, "normal"),
    ],
)
def test_typical_and_edge_profiles(answers, expected):
    assert assess_skin_type(answers).label == expected


def test_scores_sum_to_one_for_every_combination():
    for combo in itertools.product(*(SKIN_TYPE_EVIDENCE[q] for q in SKIN_TYPE_EVIDENCE)):
        result = assess_skin_type(dict(zip(SKIN_TYPE_EVIDENCE, combo)))
        assert sum(result.scores.values()) == pytest.approx(1.0, abs=1e-3)
        assert result.label in SKIN_TYPES
        assert result.scores[result.label] == max(result.scores.values())


def test_every_skin_type_is_reachable():
    labels = {
        assess_skin_type(dict(zip(SKIN_TYPE_EVIDENCE, combo))).label
        for combo in itertools.product(*(SKIN_TYPE_EVIDENCE[q] for q in SKIN_TYPE_EVIDENCE))
    }
    assert labels == set(SKIN_TYPES)


def test_reasons_explain_the_label():
    result = assess_skin_type(
        {"oiliness": "dry", "oil_location": "nowhere", "tightness": "often", "flakiness": "yes"}
    )
    assert result.reasons == [   # Q7, Q8, Q6, Q9
        "How oily does your skin become throughout the day? — Dry",
        "Where does your skin get oily or shiny? — Doesn’t get oily",
        "After washing your face, does your skin feel tight or dry? — Yes, often",
        "Do you frequently experience dry patches or flakiness? — Yes",
    ]


def test_mixed_signs_reason_comes_after_the_questions():
    reasons = assess_skin_type(
        {"oiliness": "very_oily", "oil_location": "t_zone", "tightness": "often", "flakiness": "yes"}).reasons
    assert reasons[-1] == "Oily areas together with dry patches or tightness"
    assert reasons[0].startswith("How oily does your skin become")


def test_mixed_signs_reason_is_given():
    result = assess_skin_type(
        {"oiliness": "slightly_oily", "oil_location": "all_over", "tightness": "often", "flakiness": "yes"}
    )
    assert "Oily areas together with dry patches or tightness" in result.reasons


@pytest.mark.parametrize("missing", list(SKIN_TYPE_EVIDENCE))
def test_missing_answer_is_rejected(missing):
    answers = {"oiliness": "balanced", "oil_location": "nowhere", "tightness": "rarely", "flakiness": "no"}
    del answers[missing]
    with pytest.raises(ValueError, match=missing):
        assess_skin_type(answers)


def test_invalid_answer_is_rejected():
    with pytest.raises(ValueError):
        assess_skin_type({"oiliness": "greasy", "oil_location": "nowhere", "tightness": "rarely", "flakiness": "no"})
