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
from skiniq.explain import DISCLAIMER, explain_product, explain_skin_analysis, personalised_advice, simple_routine, step_label
from skiniq.fusion import USCE, ImageAnalysis, build_usce
from skiniq.products import Product, exfoliation_strength
from skiniq.recommender import Recommendation, rank_products
from skiniq.rules import check_routine

CANDIDATES_PER_STEP = 60  # deep enough that a conflict-free pick exists (8 left BHA stacks for acne)
ALTERNATIVES = 2
# Routines and how often each step is used (author's design). Not every step is daily:
# exfoliators and masks are used a few times a week.
MORNING = ("cleanser", "toner", "essence", "treatment", "moisturizer", "sunscreen")
EVENING = ("first_cleanser", "cleanser", "exfoliator", "toner", "essence", "treatment", "sheet_mask", "eye_mask",
           "moisturizer", "sleeping_mask")
FREQUENCY = {
    ("morning", "cleanser"): "Daily (a gentle cleanse)",
    ("morning", "toner"): "Daily, if it suits your skin",
    ("morning", "essence"): "Daily, if it suits your skin",
    ("morning", "treatment"): "Daily, or as the product's instructions say",
    ("morning", "moisturizer"): "Daily",
    ("morning", "sunscreen"): "Every morning; reapply every 4 hours",
    ("evening", "first_cleanser"): "Daily at night, to remove makeup and sunscreen",
    ("evening", "cleanser"): "Daily, after the first cleanser",
    ("evening", "exfoliator"): "Daily or 1–3 times a week, depending on how your skin tolerates it",
    ("evening", "toner"): "Daily, if it suits your skin",
    ("evening", "essence"): "Daily, if it suits your skin",
    ("evening", "treatment"): "Daily, or as the product's instructions say",
    ("evening", "sheet_mask"): "Selected nights: 1–3 times a week",
    ("evening", "eye_mask"): "Selected nights: 1–3 times a week",
    ("evening", "moisturizer"): "Daily",
    ("evening", "sleeping_mask"): "Selected nights: 1–3 times a week, as the final step",
}
SENSITIVE_EXFOLIATOR_FREQUENCY = "1–3 times a week (not daily: your skin is sensitive)"
PHOTOSENSITISING = ("retinoid", "aha")


_CLASSIFIERS: dict[str, object] = {}
LAST_MODEL_ERROR: list[str] = []  # reason the model could not be loaded (for the app's note)


def load_classifier(path: str | Path | None = None, download: bool = True):
    """The multi-label skin concern model, downloading the weights on first use.

    Returns None (and records the reason in LAST_MODEL_ERROR) if the weights are missing
    and cannot be downloaded. Successful loads are cached; failures are retried next time.

    If the model has been exported to ONNX (tools/export_onnx.py, done when the Docker image is
    built), that copy is used: same weights and results, run with ONNX Runtime instead of PyTorch,
    which saves several hundred MB of memory on the server.
    """
    from skiniq.vision.onnx_classifier import OnnxSkinClassifier, meta_path
    from skiniq.vision.weights import MODEL_SHA256, TTA_THRESHOLDS, ModelUnavailable, ensure_model, sha256

    onnx = SKIN_CONCERN_MODEL.with_suffix(".onnx")   # the export sits next to the checkpoint
    if path is None and onnx.exists() and meta_path(onnx).exists():
        key = str(onnx)
        if key not in _CLASSIFIERS:
            clf = OnnxSkinClassifier.load(onnx)
            if clf.multilabel and clf.source_sha256 == MODEL_SHA256:
                clf.tta, clf.thresholds = True, dict(TTA_THRESHOLDS)  # the app's v2 model, as below
            _CLASSIFIERS[key] = clf
        return _CLASSIFIERS[key]

    path = SKIN_CONCERN_MODEL if path is None else path
    key = str(path)
    if key in _CLASSIFIERS:
        return _CLASSIFIERS[key]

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


WRINKLE_FUNCTIONS = ("anti_aging", "collagen_support")


def addresses_wrinkles(product: Product) -> bool:
    """Has an ingredient that targets fine lines and wrinkles (ingredient_functions.csv)."""
    return "wrinkles" in product.concerns or any(f in product.functions for f in WRINKLE_FUNCTIONS)


def exfoliator_notes(product: Product, usce: USCE) -> list[str]:
    """How strong the exfoliator is, and (for skin that isn't sensitive) not to use it daily if it gets irritated.
    Sensitive skin gets no extra note: its "How often" already says not daily because the skin is sensitive."""
    strength, why = exfoliation_strength(product)
    notes = [f"{strength.capitalize()} exfoliator ({why})."]
    if not usce.is_sensitive:
        notes.append("If your skin becomes irritated or sensitive, do not use it daily.")
    return notes


def frequency(routine: str, step: str, usce: USCE) -> str:
    if step == "exfoliator" and usce.is_sensitive:
        return SENSITIVE_EXFOLIATOR_FREQUENCY
    return FREQUENCY[(routine, step)]


# With a simple routine (sensitive skin, a skin condition or pregnancy), only cleanser, moisturizer and
# sunscreen are essential: the other steps, the serum included, are marked optional
OPTIONAL_STEPS = {
    "morning": {"toner", "essence", "treatment"},
    "evening": {"first_cleanser", "exfoliator", "toner", "essence", "treatment", "sheet_mask", "eye_mask",
                "sleeping_mask"},
}


def _routine_json(steps: list[RoutineStep], usce: USCE, routine: str) -> list[dict]:
    simple = simple_routine(usce)
    return [{
        "step": s.step,
        "label": step_label(routine, s.step),
        "frequency": frequency(routine, s.step, usce),
        "product": explain_product(s.pick, usce),
        "alternatives": [{"product": a.product.title, "score": a.score} for a in s.alternatives],
        "notes": exfoliator_notes(s.pick.product, usce) if s.step == "exfoliator" else [],
        "optional": simple and s.step in OPTIONAL_STEPS[routine],
    } for s in steps]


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
            notes.append(f"The photo could not be analyzed{reason}; results use your answers only.")
        else:
            image_analysis = analyse_image(image, classifier)
    if environment is None:
        notes.append("Weather data was not available; no environmental adjustments were made.")

    usce = build_usce(answers, image=image_analysis, environment=environment)
    ranked = rank_products(usce, per_step=CANDIDATES_PER_STEP)
    if usce.is_sensitive:  # sensitive skin: gentle exfoliators first (stable sort keeps the ranking within each)
        ranked["exfoliator"] = sorted(ranked.get("exfoliator", []),
                                      key=lambda r: exfoliation_strength(r.product)[0] != "gentle")
    # Eye masks are added for wrinkles only, so those that address wrinkles come first
    ranked["eye_mask"] = sorted(ranked.get("eye_mask", []), key=lambda r: not addresses_wrinkles(r.product))
    morning, am_conflicts = build_routine(ranked, MORNING, "morning")
    evening_steps = EVENING if usce.concerns["wrinkles"].status == "detected" else \
        tuple(s for s in EVENING if s != "eye_mask")  # eye masks only when wrinkles are detected
    evening, pm_conflicts = build_routine(ranked, evening_steps, "evening")

    return {
        "skin_analysis": explain_skin_analysis(usce),
        "advice": personalised_advice(usce),
        "routine": {
            "morning": _routine_json(morning, usce, "morning"),
            "evening": _routine_json(evening, usce, "evening"),
            "conflicts": am_conflicts + pm_conflicts,
        },
        "notes": notes,
        "disclaimer": DISCLAIMER,
        "usce": usce.to_dict(),
    }
