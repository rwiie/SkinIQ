"""Unified Skin Context Embedding (USCE): multimodal data fusion (proposal 3.6.2).

Combines the three inputs into one structure used by the knowledge-base rules
(3.6.3), the TF-IDF ranking (3.6.4) and the explanations (3.6.5):

- Visual: CNN probabilities for the six skin conditions.
- Personal: questionnaire answers (Appendix A), including skin type.
- Contextual: temperature, humidity and UV index.

`USCE.vector()` is the fixed-length numeric embedding; `USCE.to_dict()` is the
JSON form passed to the app.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from skiniq.config import (
    CONDITION_DETECTED_THRESHOLD,
    CONDITION_POSSIBLE_THRESHOLD,
    SKIN_CONDITIONS,
    SKIN_TYPE_IMAGE_WEIGHT,
    SKIN_TYPES,
)
from skiniq.environment import EnvironmentData
from skiniq.products import standardize
from skiniq.questionnaire import QUESTIONS_BY_ID, assess_skin_type, explain_skin_type

# Questionnaire answer -> skin condition concern it indicates, with a score on the
# same 0-1 scale as the CNN probabilities. A known (diagnosed) condition is strong
# evidence; breakout frequency is weaker evidence of acne.
KNOWN_CONDITION_CONCERNS = {
    "melasma": "hyperpigmentation",
    "rosacea": "redness",
}
KNOWN_CONDITION_SCORE = 0.8
BREAKOUT_ACNE_SCORE = {"frequently": 0.7, "occasionally": 0.4, "rarely": 0.0, "never": 0.0}

# Known conditions that call for safety precautions (gentle, fragrance-free products).
MEDICAL_CONDITIONS = ("rosacea", "eczema", "psoriasis", "dermatitis", "seborrheic_dermatitis")

SENSITIVITY_LEVEL = {"not": 0, "slightly": 1, "moderately": 2, "highly": 3}
REACTION_SCORE = {"yes": 2 / 3, "sometimes": 1 / 3, "no": 0.0}
AGE_ORDER = ("18_25", "26_35", "36_49", "50_plus")
# Fine lines and wrinkles are only reported from this age group up. Under 26, what the photo model
# reads as wrinkles is far more likely to be an expression line, shadow or skin texture.
WRINKLES_MIN_AGE_GROUP = "26_35"

GOALS = tuple(QUESTIONS_BY_ID["goals"].options)
AVOIDABLE = tuple(k for k in QUESTIONS_BY_ID["avoid_ingredients"].options if k not in ("none", "other"))
PREFERABLE = tuple(k for k in QUESTIONS_BY_ID["prefer_ingredients"].options if k not in ("none", "other"))
OTHER_CONDITION_FALLBACK = "another skin condition"  # "Other" ticked but nothing typed
ENV_FLAGS = ("high_uv", "humid", "dry_air", "hot", "cold")

REQUIRED_SINGLE = ("age_group", "gender", "pregnant", "sensitivity", "reacts_to_products", "breakouts")
MULTI_SELECT = ("known_conditions", "goals", "prefer_ingredients", "avoid_ingredients")


@dataclass(frozen=True)
class ImageAnalysis:
    """CNN output for one facial image.

    `independent=True` for multi-label (sigmoid) or region-aggregated scores, which
    don't sum to 1. `thresholds` are the model's per-concern decision thresholds;
    `locations` lists the face regions where each concern was found.
    """

    conditions: dict[str, float]               # probability per skin condition
    skin_type: dict[str, float] | None = None  # optional; ignored while SKIN_TYPE_IMAGE_WEIGHT is 0
    independent: bool = False
    thresholds: dict[str, float] | None = None
    locations: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_distribution(self.conditions, SKIN_CONDITIONS, "conditions", must_sum_to_one=not self.independent)
        if self.skin_type is not None:
            _check_distribution(self.skin_type, SKIN_TYPES, "skin_type")
        if self.thresholds is not None and set(self.thresholds) != set(SKIN_CONDITIONS):
            raise ValueError("thresholds must cover every skin condition")

    def threshold(self, condition: str) -> float:
        return self.thresholds[condition] if self.thresholds else CONDITION_DETECTED_THRESHOLD


@dataclass
class Concern:
    condition: str
    score: float           # 0-1: max of photo probability and self-reported evidence
    status: str            # "detected", "possible" or "none"
    photo: float | None    # CNN probability (None if no photo)
    self_reported: float   # questionnaire evidence
    sources: list[str] = field(default_factory=list)
    locations: list[str] = field(default_factory=list)  # face regions (region analysis only)
    photo_status: str = "none"  # what the photo alone says: "detected", "possible" or "none"


@dataclass
class USCE:
    skin_type: str
    skin_type_scores: dict[str, float]
    skin_type_source: str
    skin_type_reasons: list[str]
    concerns: dict[str, Concern]
    sensitivity: float               # 0-1
    is_sensitive: bool
    pregnant: bool
    age_group: str
    medical_conditions: list[str]
    goals: list[str]
    avoid_ingredients: list[str]
    environment: EnvironmentData | None
    has_photo: bool
    gender: str = ""
    other_conditions: list[str] = field(default_factory=list)  # typed under "Other" (Q4)
    known_conditions: list[str] = field(default_factory=list)  # every listed condition picked in Q3 (melasma too)
    avoid_custom: list[str] = field(default_factory=list)      # typed under "Other" (Q13), standardised names
    prefer_ingredients: list[str] = field(default_factory=list)  # Q12 options (PREFERABLE)
    prefer_custom: list[str] = field(default_factory=list)     # typed under "Other" (Q12), standardised names
    skin_type_text: str = ""                                   # 2-3 sentence explanation for the results

    @property
    def detected_conditions(self) -> list[str]:
        return [c for c, v in self._concerns_by_score() if v.status == "detected"]

    @property
    def possible_conditions(self) -> list[str]:
        return [c for c, v in self._concerns_by_score() if v.status == "possible"]

    @property
    def env_flags(self) -> dict[str, bool]:
        return self.environment.flags if self.environment else {f: False for f in ENV_FLAGS}

    def _concerns_by_score(self):
        return sorted(self.concerns.items(), key=lambda kv: kv[1].score, reverse=True)

    # ---- numeric embedding --------------------------------------------------------
    @staticmethod
    def feature_names() -> list[str]:
        return [
            *(f"skin_type:{t}" for t in SKIN_TYPES),
            *(f"concern:{c}" for c in SKIN_CONDITIONS),
            "sensitivity",
            "pregnant",
            "age",
            *(f"goal:{g}" for g in GOALS),
            *(f"prefer:{a}" for a in PREFERABLE),
            *(f"avoid:{a}" for a in AVOIDABLE),
            *(f"medical:{c}" for c in MEDICAL_CONDITIONS),
            "env:temperature",
            "env:humidity",
            "env:uv_index",
            *(f"env:{f}" for f in ENV_FLAGS),
            "env:known",
        ]

    def vector(self) -> list[float]:
        """Fixed-length embedding, every value scaled to 0-1, in `feature_names()` order."""
        env = self.environment
        values = [
            *(self.skin_type_scores[t] for t in SKIN_TYPES),
            *(self.concerns[c].score for c in SKIN_CONDITIONS),
            self.sensitivity,
            float(self.pregnant),
            AGE_ORDER.index(self.age_group) / (len(AGE_ORDER) - 1),
            *(float(g in self.goals) for g in GOALS),
            *(float(a in self.prefer_ingredients) for a in PREFERABLE),
            *(float(a in self.avoid_ingredients) for a in AVOIDABLE),
            *(float(c in self.medical_conditions) for c in MEDICAL_CONDITIONS),
            _clip01(env.temperature_c / 40) if env else 0.0,
            env.humidity_pct / 100 if env else 0.0,
            _clip01(env.uv_peak / 11) if env and env.uv_peak is not None else 0.0,
            *(float(self.env_flags[f]) for f in ENV_FLAGS),
            float(env is not None),
        ]
        return [round(v, 4) for v in values]

    def to_dict(self) -> dict:
        """JSON-ready form (proposal 3.6.5)."""
        d = asdict(self)
        d["concerns"] = {c: asdict(v) for c, v in self._concerns_by_score()}
        d["environment"] = (
            {**asdict(self.environment), "uv_level": self.environment.uv_level, "flags": self.environment.flags}
            if self.environment else None
        )
        d["detected_conditions"] = self.detected_conditions
        d["possible_conditions"] = self.possible_conditions
        d["vector"] = dict(zip(self.feature_names(), self.vector()))
        return d


def build_usce(
    answers: dict,
    image: ImageAnalysis | None = None,
    environment: EnvironmentData | None = None,
    skin_type_image_weight: float = SKIN_TYPE_IMAGE_WEIGHT,
) -> USCE:
    """Fuse questionnaire answers, the CNN output and weather into a USCE.

    Raises ValueError for missing or invalid answers. `image` and `environment`
    may be None (no photo, or the weather service is unavailable).
    """
    answers = _validate_answers(answers)

    # Skin type: questionnaire, optionally blended with the image model
    assessment = assess_skin_type(answers)
    scores = dict(assessment.scores)
    source = "questionnaire"
    if image is not None and image.skin_type is not None and skin_type_image_weight > 0:
        w = skin_type_image_weight
        scores = {t: round((1 - w) * scores[t] + w * image.skin_type[t], 4) for t in SKIN_TYPES}
        source = f"questionnaire ({1 - w:.0%}) + photo ({w:.0%})"
    skin_type = max(SKIN_TYPES, key=lambda t: scores[t])

    # Skin condition concerns: photo probability and self-reported evidence
    self_reported = {c: 0.0 for c in SKIN_CONDITIONS}
    for known in answers["known_conditions"]:
        if known in KNOWN_CONDITION_CONCERNS:
            c = KNOWN_CONDITION_CONCERNS[known]
            self_reported[c] = max(self_reported[c], KNOWN_CONDITION_SCORE)
    self_reported["acne"] = max(self_reported["acne"], BREAKOUT_ACNE_SCORE[answers["breakouts"]])

    concerns = {}
    wrinkles_by_age = AGE_ORDER.index(answers["age_group"]) >= AGE_ORDER.index(WRINKLES_MIN_AGE_GROUP)
    for c in SKIN_CONDITIONS:
        photo = image.conditions[c] if image else None
        if c == "wrinkles" and not wrinkles_by_age:
            photo = None  # not checked under 26 (see WRINKLES_MIN_AGE_GROUP)
        score = max(photo or 0.0, self_reported[c])
        sources = []
        # the photo counts as evidence from the lower of the "possible" level and the model's own
        # (tuned) detection threshold, so every photo detection names its source
        if photo is not None and photo >= min(CONDITION_POSSIBLE_THRESHOLD, image.threshold(c)):
            sources.append("photo")
        if self_reported[c] >= CONDITION_POSSIBLE_THRESHOLD:
            sources.append("questionnaire")
        # Photo uses the model's own threshold for this concern; self-report the default
        photo_status = _status(photo, image.threshold(c)) if photo is not None else "none"
        status = max(photo_status, _status(self_reported[c]), key=STATUS_RANK.index)
        concerns[c] = Concern(
            condition=c,
            score=round(score, 4),
            status=status,
            photo=None if photo is None else round(photo, 4),
            self_reported=self_reported[c],
            sources=sources,
            locations=list(image.locations.get(c, [])) if photo is not None else [],
            photo_status=photo_status,
        )

    # Sensitivity and safety
    # A condition typed under "Other" is treated like the listed medical conditions (gentle products)
    other_conditions = []
    if "other" in answers["known_conditions"]:
        other_conditions = _split_free_text(answers.get("known_conditions_other")) or [OTHER_CONDITION_FALLBACK]
    medical = [k for k in answers["known_conditions"] if k in MEDICAL_CONDITIONS] + other_conditions
    avoid_custom = _typed_ingredients(answers, "avoid_ingredients", "avoid_other")
    prefer_custom = _typed_ingredients(answers, "prefer_ingredients", "prefer_other")
    level = SENSITIVITY_LEVEL[answers["sensitivity"]]
    sensitivity = max(level / 3, REACTION_SCORE[answers["reacts_to_products"]])
    is_sensitive = level >= 2 or answers["reacts_to_products"] == "yes" or bool(medical)

    return USCE(
        skin_type=skin_type,
        skin_type_scores=scores,
        skin_type_source=source,
        skin_type_reasons=assessment.reasons,
        concerns=concerns,
        sensitivity=round(sensitivity, 4),
        is_sensitive=is_sensitive,
        pregnant=answers["pregnant"] == "yes" and answers["gender"] != "male",
        age_group=answers["age_group"],
        medical_conditions=medical,
        known_conditions=[k for k in answers["known_conditions"] if k not in ("none", "other")],
        goals=list(answers["goals"]),
        avoid_ingredients=[a for a in answers["avoid_ingredients"] if a != "other"],
        environment=environment,
        has_photo=image is not None,
        gender=answers["gender"],
        other_conditions=other_conditions,
        avoid_custom=avoid_custom,
        prefer_ingredients=[a for a in answers["prefer_ingredients"] if a != "other"],
        prefer_custom=prefer_custom,
        skin_type_text=explain_skin_type(answers, skin_type),
    )


# ---- helpers ------------------------------------------------------------------------

STATUS_RANK = ("none", "possible", "detected")


def _status(score: float, detected_at: float = CONDITION_DETECTED_THRESHOLD) -> str:
    if score >= detected_at:
        return "detected"
    if score >= min(CONDITION_POSSIBLE_THRESHOLD, detected_at):
        return "possible"
    return "none"


def _clip01(x: float) -> float:
    return min(max(x, 0.0), 1.0)


def _check_distribution(probs: dict[str, float], labels: tuple[str, ...], name: str,
                        must_sum_to_one: bool = True) -> None:
    if set(probs) != set(labels):
        raise ValueError(f"{name} must have exactly {list(labels)}, got {sorted(probs)}")
    if any(not 0 <= p <= 1 for p in probs.values()):
        raise ValueError(f"{name} probabilities must be between 0 and 1")
    if must_sum_to_one and abs(sum(probs.values()) - 1) > 0.01:
        raise ValueError(f"{name} probabilities must sum to 1, got {sum(probs.values()):.3f}")


def _split_free_text(text: str | None) -> list[str]:
    """'Niacinamide, vitamin C and parabens' -> ['Niacinamide', 'vitamin C', 'parabens']."""
    if not text:
        return []
    parts = re.split(r"[,;/\n]+|\band\b|&", str(text))
    return [p.strip(" .") for p in parts if len(p.strip(" .")) >= 3][:10]


def _typed_ingredients(answers: dict, qid: str, other_id: str) -> list[str]:
    """Ingredients typed under "Other", standardised with the alias table (e.g. 'vitamin C' -> 'Ascorbic Acid')."""
    if "other" not in answers[qid]:
        return []
    names = (standardize(t) for t in _split_free_text(answers.get(other_id)))
    return list(dict.fromkeys(n.title() if n.islower() else n for n in names))


def _validate_answers(answers: dict) -> dict:
    """Check single-choice answers and normalise multi-select ones to lists without 'none'."""
    clean = dict(answers)
    for qid in REQUIRED_SINGLE:
        options = QUESTIONS_BY_ID[qid].options
        if clean.get(qid) not in options:
            raise ValueError(f"'{qid}' needs one of {sorted(options)}, got {clean.get(qid)!r}")
    for qid in MULTI_SELECT:
        chosen = clean.get(qid) or []
        if isinstance(chosen, str):
            chosen = [chosen]
        options = QUESTIONS_BY_ID[qid].options
        bad = [c for c in chosen if c not in options and c != "none"]  # "none" = nothing chosen (older answers)
        if bad:
            raise ValueError(f"'{qid}' has invalid options {bad}")
        clean[qid] = [c for c in dict.fromkeys(chosen) if c != "none"]
    return clean
