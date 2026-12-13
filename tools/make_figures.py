"""Draw the report figures from the saved training and evaluation results (Chapter 4).

Every value comes from a results file in training/results/; nothing is typed in by hand.

- Figure 4.4.1, training and validation curves of v2:
  training/results/skin_concerns_v2/history.csv (the per-epoch log written by
  training/train_multilabel.py; the same values as Table 4.4.1).
- Figure 4.4.3, F1-score per concern of the prototype model (v2 + mirror TTA):
  training/results/skin_concerns_v2_tta/per_concern.csv (the same values as Table 4.4.3).

Run from the repository root:

    python tools/make_figures.py            # writes docs/figures/*.png
"""

from __future__ import annotations

import argparse
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "training" / "results"
HISTORY_CSV = RESULTS / "skin_concerns_v2" / "history.csv"
PER_CONCERN_CSV = RESULTS / "skin_concerns_v2_tta" / "per_concern.csv"
OUT = ROOT / "docs" / "figures"

BLUE, ORANGE = "#257de0", "#f47230"  # series colours
TEXT, MUTED, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#999999"
CONCERN_NAMES = {"acne": "Acne", "blackheads": "Blackheads", "hyperpigmentation": "Hyperpigmentation",
                 "redness": "Redness", "enlarged_pores": "Enlarged pores", "wrinkles": "Wrinkles"}
DPI = 300

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 11})


def _round3(x: float) -> str:
    """Three decimals, halves rounded up as in the report's tables (0.8795 -> 0.880)."""
    return str(Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def training_curves(history: pd.DataFrame, path: Path) -> Path:
    """Figure 4.4.1: (a) training and validation loss, (b) validation mean ROC-AUC, best epoch marked."""
    best = history.loc[history.val_mean_roc_auc.idxmax()]
    fig, (loss_ax, auc_ax) = plt.subplots(1, 2, figsize=(6.5, 2.9), dpi=DPI)

    for col, colour, name in (("train_loss", BLUE, "Training"), ("val_loss", ORANGE, "Validation")):
        loss_ax.plot(history.epoch, history[col], color=colour, lw=2, marker="o", ms=3.5)
        last = history.iloc[-1]
        loss_ax.annotate(name, (last.epoch, last[col]), xytext=(4, 0), textcoords="offset points",
                         va="center", color=TEXT, fontsize=9.5)
    loss_ax.set_title("(a) Loss", color=TEXT, fontsize=11)
    loss_ax.set_ylabel("Loss", color=TEXT)

    auc_ax.plot(history.epoch, history.val_mean_roc_auc, color=BLUE, lw=2, marker="o", ms=3.5)
    auc_ax.plot(best.epoch, best.val_mean_roc_auc, marker="o", ms=8, color=BLUE, markeredgecolor="white", mew=2)
    auc_ax.annotate(f"Best: epoch {int(best.epoch)}\n({_round3(best.val_mean_roc_auc)})", (best.epoch, best.val_mean_roc_auc),
                    xytext=(0, -34), textcoords="offset points", ha="center", color=TEXT, fontsize=9.5)
    auc_ax.set_title("(b) Validation mean ROC-AUC", color=TEXT, fontsize=11)
    auc_ax.set_ylim(0.4, 1.0)

    for ax in (loss_ax, auc_ax):
        _style(ax)
        ax.set_xlabel("Epoch", color=TEXT)
        ax.set_xticks(history.epoch[::2] if len(history) > 8 else history.epoch)
        ax.axvspan(0.5, 3.5, color="#f2f2f2", zorder=0)  # backbone frozen for the first 3 epochs
    loss_ax.text(2, 0.75, "Backbone\nfrozen", ha="center", va="center", color=MUTED, fontsize=8.5)
    loss_ax.set_xlim(0.5, history.epoch.max() + 2.6)  # room for the line labels
    auc_ax.set_xlim(0.5, history.epoch.max() + 0.5)

    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def f1_per_concern(per_concern: pd.DataFrame, path: Path) -> Path:
    """Figure 4.4.3: F1-score of each concern, sorted, with the macro average marked."""
    d = per_concern.assign(name=per_concern.concern.map(CONCERN_NAMES)).sort_values("f1")
    macro = d.f1.mean()
    fig, ax = plt.subplots(figsize=(6.3, 3.2), dpi=DPI)
    y = list(range(len(d)))
    ax.barh(y, d.f1, height=0.55, color=BLUE, zorder=2)
    ax.axvline(macro, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=3)
    for yi, value in zip(y, d.f1):
        ax.text(value + 0.012, yi, f"{value:.2f}", va="center", color=TEXT, fontsize=10, zorder=4,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    ax.text(macro + 0.01, len(d) - 0.45, f"Macro average {macro:.2f}", color=MUTED, fontsize=9.5, va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels(d.name, color=TEXT)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(d) - 0.1)
    ax.set_xlabel(f"F1-score ({int(d.positives.iloc[0] + d.negatives.iloc[0])} test photos)", color=TEXT)
    _style(ax)
    ax.yaxis.grid(False)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def main(out: Path = OUT) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    return [
        training_curves(pd.read_csv(HISTORY_CSV), out / "figure_4_4_1_training_curves.png"),
        f1_per_concern(pd.read_csv(PER_CONCERN_CSV), out / "figure_4_4_3_f1_per_concern.png"),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT, help="output folder (default: docs/figures)")
    for p in main(parser.parse_args().out):
        print("wrote", p.relative_to(ROOT) if p.is_relative_to(ROOT) else p)
