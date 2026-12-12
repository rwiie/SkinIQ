"""End-to-end pipeline: photo + questionnaire + weather -> JSON results (proposal 3.6.5).

    result = analyse(answers, image=pil_image, environment=EnvironmentData(...))
    json.dumps(result)

Steps: CNN skin concerns (whole image, multi-label) -> USCE fusion (3.6.2) ->
knowledge-base rules (3.6.3) -> TF-IDF ranking (3.6.4) -> morning/evening routine with
compatibility checks -> explanations (3.6.5). The photo and the weather are optional.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from skiniq.vision.weights import SKIN_CONCERN_MODEL
from skiniq.environment import EnvironmentData
from skiniq.explain import DISCLAIMER, STEP_LABELS, explain_product, explain_skin_analysis, personalised_advice
from skiniq.fusion import USCE, ImageAnalysis, build_usce
from skiniq.products import Product
from skiniq.recommender import Recommendation, rank_products
from skiniq.rules import check_routine

CANDIDATES_PER_STEP = 60  # deep enough that a conflict-free pick exists (8 left BHA stacks for acne)
ALTERNATIVES = 2
MORNING = ("cleanser", "exfoliator", "toner", "essence", "treatment", "moisturizer", "sunscreen")
EVENING = ("first_cleanser", "cleanser", "exfoliator", "toner", "essence", "treatment", "moisturizer")
# Weekly extras: step -> how often and when (author's design)
WEEKLY = {
    "sheet_mask": "1–3 times a week, morning or night, after toner",
    "eye_mask": "1–3 times a week, morning or night, after toner",
    "wash_off_mask": "1–2 times a week, after cleansing; rinse off",
    "sleeping_mask": "1–3 times a week, at night as the last step",
}
PHOTOSENSITISING = ("retinoid", "aha")


_CLASSIFIERS: dict[str, object] = {}
LAST_MODEL_ERROR: list[str] = []  # reason the model could not be loaded (for the app's note)


def load_classifier(path: str | Path | None = None, download: bool = True):
    """The multi-label skin concern model, downloading the weights on first use.

    Returns None (and records the reason in LAST_MODEL_ERROR) if the weights are missing
    and cannot be downloaded. Successful loads are cached; failures are retried next time.
    """
    path = SKIN_CONCERN_MODEL if path is None else path
    key = str(path)
    if key in _CLASSIFIERS:
        return _CLASSIFIERS[key]
    from skiniq.vision.weights import MODEL_SHA256, TTA_THRESHOLDS, ModelUnavailable, ensure_model, sha256

    LAST_MODEL_ERROR.clear()
    try:
        if download and Path(path) == SKIN_CONCERN_MODEL:
            ensure_model(Path(path))
        if not Path(path).exists():
            raise ModelUnavailable(f"model file not found at {path}")
        from skiniq.vision.model import SkinClassifier

        clf = SkinClassifier.load(path)
        if Path(path) == SKIN_CONCERN_MODEL and clf.multilabel and sha256(Path(path)) == MODEL_SHA256:
            # the app's v2 model: run with test-time augmentation and its matching thresholds
            clf.tta, clf.thresholds = True, dict(TTA_THRESHOLDS)
        _CLASSIFIERS[key] = clf
    except ModelUnavailable as e:
        LAST_MODEL_ERROR.append(str(e))
        return None
    return _CLASSIFIERS[key]


def analyse_image(image: Image.Image, classifier) -> ImageAnalysis:
    """Whole-image multi-label analysis (face regions tested worse, see training/README.md)."""
    probs = classifier.predict(image.convert("RGB"))
    return ImageAnalysis(conditions=probs, independent=bool(getattr(classifier, "multilabel", False)),
                         thresholds=getattr(classifier, "thresholds", None))


# ---- routine assembly -------------------------------------------------------------------

@dataclass
class RoutineStep:
    step: str
    pick: Recommendation
    alternatives: list[Recommendation]


def _allowed(rec: Recommendation, routine: str) -> bool:
    # Retinoids and AHAs increase sun sensitivity: evening only (FDA, 2005)
    return not (routine == "morning" and any(rec.product.has(g) for g in PHOTOSENSITISING))


def build_routine(ranked: dict[str, list[Recommendation]], steps: tuple[str, ...], routine: str,
                  ) -> tuple[list[RoutineStep], list[dict]]:
    """Pick the best product per step so that no two products in the routine conflict."""
    chosen: list[RoutineStep] = []
    for step in steps:
        options = [r for r in ranked.get(step, []) if _allowed(r, routine)]
        if not options:
            continue
        current = [c.pick.product for c in chosen]
        # best-ranked product that conflicts with nothing chosen so far, else the one with fewest conflicts
        picked = min(options, key=lambda r: len(check_routine(current + [r.product])))
        alts = [r for r in options if r is not picked][:ALTERNATIVES]
        chosen.append(RoutineStep(step, picked, alts))
    conflicts = [{"products": list(c.products), "reason": c.reason, "advice": c.advice, "source": c.source}
                 for c in check_routine([c.pick.product for c in chosen])]
    return chosen, conflicts


def _routine_json(steps: list[RoutineStep], usce: USCE) -> list[dict]:
    return [{
        "step": s.step,
        "label": STEP_LABELS[s.step],
        "product": explain_product(s.pick, usce),
        "alternatives": [{"product": a.product.title, "score": a.score} for a in s.alternatives],
    } for s in steps]


def _weekly(ranked: dict[str, list[Recommendation]], usce: USCE, evening: list[Product]) -> list[dict]:
    """Weekly extras: one product per mask type that does not conflict with the evening routine.
    Eye masks are suggested only when wrinkles are detected."""
    extras = []
    for step, freq in WEEKLY.items():
        if step == "eye_mask" and usce.concerns["wrinkles"].status != "detected":
            continue
        options = [r for r in ranked.get(step, []) if not check_routine(evening + [r.product])]
        if options:
            extras.append({"step": step, "label": STEP_LABELS[step], "how_often": freq,
                           "product": explain_product(options[0], usce)})
    return extras


# ---- main entry point -----------------------------------------------------------------------

def analyse(answers: dict, image: Image.Image | None = None, environment: EnvironmentData | None = None,
            classifier=None) -> dict:
    """Run the full pipeline and return a JSON-serialisable result.

    `classifier` defaults to the trained multi-label model; if it is unavailable the photo
    is skipped and a note is added (the questionnaire still drives the result).
    """
    notes = []
    image_analysis = None
    if image is not None:
        classifier = classifier or load_classifier()
        if classifier is None:
            reason = f" ({LAST_MODEL_ERROR[0]})" if LAST_MODEL_ERROR else ""
            notes.append(f"The photo could not be analysed{reason}; results use your answers only.")
        else:
            image_analysis = analyse_image(image, classifier)
    if environment is None:
        notes.append("Weather data was not available; no environmental adjustments were made.")

    usce = build_usce(answers, image=image_analysis, environment=environment)
    ranked = rank_products(usce, per_step=CANDIDATES_PER_STEP)
    morning, am_conflicts = build_routine(ranked, MORNING, "morning")
    evening, pm_conflicts = build_routine(ranked, EVENING, "evening")

    return {
        "skin_analysis": explain_skin_analysis(usce),
        "advice": personalised_advice(usce),
        "routine": {
            "morning": _routine_json(morning, usce),
            "evening": _routine_json(evening, usce),
            "weekly": _weekly(ranked, usce, [s.pick.product for s in evening]),
            "conflicts": am_conflicts + pm_conflicts,
        },
        "notes": notes,
        "disclaimer": DISCLAIMER,
        "usce": usce.to_dict(),
    }
