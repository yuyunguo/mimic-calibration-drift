"""
Architecture comparison calibration slope figure.

Reads multi_model_comparison.csv (already computed) and generates a
publication-quality panel figure showing calibration slope with 95% bootstrap
CI for all three architectures (RF, LR, GB) across all five temporal eras.

Output: MCPDH/figures/arch_calibration_slope.png  (and .pdf for LaTeX)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUTS = SCRIPT_DIR.parent / "outputs"
FIGURES = SCRIPT_DIR.parents[1] / "MCPDH" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

DATA_FILE = OUTPUTS / "multi_model_comparison.csv"

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
ARCH_STYLE = {
    "Random Forest": {
        "color": "#D62728",   # brick red
        "marker": "o",
        "linestyle": "-",
        "label": "Random Forest",
    },
    "Logistic Regression": {
        "color": "#FF7F0E",   # orange
        "marker": "s",
        "linestyle": "--",
        "label": "Logistic Regression",
    },
    "Gradient Boosting": {
        "color": "#1F77B4",   # blue
        "marker": "^",
        "linestyle": "-.",
        "label": "Gradient Boosting",
    },
}

ERA_ORDER = ["2014-2016", "2008-2010", "2011-2013", "2017-2019", "2020-2022"]
ERA_LABELS = [
    "2014–2016\n(internal)", "2008–2010\n(retro)", "2011–2013\n(retro)",
    "2017–2019\n(prosp)", "2020–2022\n(prosp)",
]
X_POSITIONS = [0, 1, 2, 3, 4]

# Eras where CI excludes 1.0 will get a dagger annotation
# These are determined from the data; we compute them on the fly.

OFFSETS = {
    "Random Forest":       -0.10,
    "Logistic Regression":  0.00,
    "Gradient Boosting":   +0.10,
}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    # Standardise era column
    df["era"] = df["era"].str.strip()
    # Filter to relevant columns
    return df[["model", "era", "cal_slope", "cal_slope_ci_low", "cal_slope_ci_high",
               "auroc", "auroc_ci_low", "auroc_ci_high"]]


def ci_excludes_ideal(lo: float, hi: float, ideal: float = 1.0) -> bool:
    return hi < ideal or lo > ideal


def build_figure(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)

    # ── Panel A: Calibration slope ────────────────────────────────────────
    ax_cal = axes[0]
    ax_cal.axhline(1.0, color="black", linestyle=":", linewidth=1.2,
                   label="Ideal slope (1.0)", zorder=1)

    # Shaded background: training era (x=0), retrospective (x=1-2), prospective (x=3-4)
    ax_cal.axvspan(-0.45, 0.45, alpha=0.06, color="gray", zorder=0, label="_nolegend_")
    ax_cal.axvspan(0.55, 2.45, alpha=0.04, color="steelblue", zorder=0, label="_nolegend_")
    ax_cal.axvspan(2.55, 4.45, alpha=0.06, color="salmon", zorder=0, label="_nolegend_")

    for arch, style in ARCH_STYLE.items():
        sub = df[df["model"] == arch].copy()
        sub = sub.set_index("era")

        xs, ys, yerr_lo, yerr_hi = [], [], [], []
        for era, x_base in zip(ERA_ORDER, X_POSITIONS):
            if era not in sub.index:
                continue
            row = sub.loc[era]
            x = x_base + OFFSETS[arch]
            xs.append(x)
            ys.append(row["cal_slope"])
            yerr_lo.append(row["cal_slope"] - row["cal_slope_ci_low"])
            yerr_hi.append(row["cal_slope_ci_high"] - row["cal_slope"])

        xs = np.array(xs)
        ys = np.array(ys)
        yerr = np.array([yerr_lo, yerr_hi])

        ax_cal.errorbar(
            xs, ys, yerr=yerr,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=1.8,
            markersize=7,
            capsize=4,
            label=style["label"],
            zorder=3,
        )

        # Dagger for CIs that exclude 1.0
        for era, x_base in zip(ERA_ORDER, X_POSITIONS):
            if era not in sub.index:
                continue
            row = sub.loc[era]
            if ci_excludes_ideal(row["cal_slope_ci_low"], row["cal_slope_ci_high"]):
                x = x_base + OFFSETS[arch]
                y = row["cal_slope"]
                offset = 0.028 if y >= 1.0 else -0.042
                ax_cal.text(
                    x, y + offset + row["cal_slope_ci_high"] - row["cal_slope"],
                    "†", ha="center", va="bottom",
                    color=style["color"], fontsize=10, fontweight="bold",
                )

    ax_cal.set_xticks(X_POSITIONS)
    ax_cal.set_xticklabels(ERA_LABELS, fontsize=9)
    ax_cal.set_xlim(-0.5, 4.5)
    ax_cal.set_ylim(0.55, 1.55)
    ax_cal.set_ylabel("Calibration slope", fontsize=11)
    ax_cal.set_xlabel("Temporal era", fontsize=11)
    ax_cal.set_title("A  Calibration slope by architecture and era", fontsize=11, fontweight="bold", loc="left")
    ax_cal.legend(fontsize=9, loc="upper left")
    ax_cal.tick_params(axis="both", labelsize=9)

    # Add era-type labels at top
    ax_cal.text(0, 1.52, "Training", ha="center", va="top", fontsize=8, color="gray")
    ax_cal.text(1.5, 1.52, "Retrospective", ha="center", va="top", fontsize=8, color="steelblue")
    ax_cal.text(3.5, 1.52, "Prospective", ha="center", va="top", fontsize=8, color="firebrick")
    ax_cal.text(0.02, 0.01, "† CI excludes ideal (1.0)", transform=ax_cal.transAxes,
                fontsize=8, color="dimgray", va="bottom")

    # ── Panel B: AUROC ───────────────────────────────────────────────────
    ax_auc = axes[1]
    ax_auc.axvspan(-0.45, 0.45, alpha=0.06, color="gray", zorder=0)
    ax_auc.axvspan(0.55, 2.45, alpha=0.04, color="steelblue", zorder=0)
    ax_auc.axvspan(2.55, 4.45, alpha=0.06, color="salmon", zorder=0)

    for arch, style in ARCH_STYLE.items():
        sub = df[df["model"] == arch].copy()
        sub = sub.set_index("era")

        xs, ys, yerr_lo, yerr_hi = [], [], [], []
        for era, x_base in zip(ERA_ORDER, X_POSITIONS):
            if era not in sub.index:
                continue
            row = sub.loc[era]
            x = x_base + OFFSETS[arch]
            xs.append(x)
            ys.append(row["auroc"])
            yerr_lo.append(row["auroc"] - row["auroc_ci_low"])
            yerr_hi.append(row["auroc_ci_high"] - row["auroc"])

        xs = np.array(xs)
        ys = np.array(ys)
        yerr = np.array([yerr_lo, yerr_hi])

        ax_auc.errorbar(
            xs, ys, yerr=yerr,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=1.8,
            markersize=7,
            capsize=4,
            label=style["label"],
            zorder=3,
        )

    ax_auc.set_xticks(X_POSITIONS)
    ax_auc.set_xticklabels(ERA_LABELS, fontsize=9)
    ax_auc.set_xlim(-0.5, 4.5)
    ax_auc.set_ylim(0.64, 0.84)
    ax_auc.set_ylabel("AUROC", fontsize=11)
    ax_auc.set_xlabel("Temporal era", fontsize=11)
    ax_auc.set_title("B  AUROC by architecture and era", fontsize=11, fontweight="bold", loc="left")
    ax_auc.legend(fontsize=9, loc="upper left")
    ax_auc.tick_params(axis="both", labelsize=9)
    ax_auc.text(0, 0.842, "Training", ha="center", va="top", fontsize=8, color="gray")
    ax_auc.text(1.5, 0.842, "Retrospective", ha="center", va="top", fontsize=8, color="steelblue")
    ax_auc.text(3.5, 0.842, "Prospective", ha="center", va="top", fontsize=8, color="firebrick")

    # ── Save ─────────────────────────────────────────────────────────────
    for ext in ("png", "pdf"):
        path = FIGURES / f"arch_calibration_slope.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)


def main() -> None:
    print("Loading data...")
    df = load_data()
    print(f"  {len(df)} rows, models: {df['model'].unique().tolist()}")
    print(f"  eras: {df['era'].unique().tolist()}")
    build_figure(df)
    print("Done.")


if __name__ == "__main__":
    main()
