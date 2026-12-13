"""The report figures (tools/make_figures.py) are drawn from the saved results files."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("matplotlib")

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("make_figures", ROOT / "tools" / "make_figures.py")
make_figures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_figures)


def test_figures_are_written(tmp_path):
    paths = make_figures.main(tmp_path)
    assert [p.name for p in paths] == ["figure_4_4_1_training_curves.png", "figure_4_4_3_f1_per_concern.png"]
    for p in paths:
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert p.stat().st_size > 10_000


def test_sources_match_the_report_tables():
    history = pd.read_csv(make_figures.HISTORY_CSV)
    best = history.loc[history.val_mean_roc_auc.idxmax()]
    assert (int(best.epoch), make_figures._round3(best.val_mean_roc_auc)) == (9, "0.880")  # Table 4.4.1

    per_concern = pd.read_csv(make_figures.PER_CONCERN_CSV).set_index("concern")
    assert per_concern.f1.round(2).to_dict() == {  # Table 4.4.3
        "acne": 0.81, "blackheads": 0.76, "hyperpigmentation": 0.57,
        "redness": 0.63, "enlarged_pores": 0.70, "wrinkles": 0.66,
    }
    assert round(per_concern.f1.mean(), 2) == 0.69


def test_round3_rounds_halves_up():
    assert make_figures._round3(0.8795) == "0.880"
    assert make_figures._round3(0.8374) == "0.837"
