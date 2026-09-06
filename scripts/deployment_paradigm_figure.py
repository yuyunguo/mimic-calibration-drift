"""
Conceptual workflow figure: Architecture-Stratified Calibration Governance
Two-column layout: Pre-Deployment Screening | Deployment Governance
Publication-ready, colorblind-safe palette.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Palette (colorblind-safe) ─────────────────────────────────────────────────
C_PHASE  = "#2166AC"   # phase header boxes – deep blue
C_ACTION = "#F7F7F7"   # action boxes – near-white
C_GOOD   = "#4DAC26"   # "buffer present" / accept branch – green
C_WARN   = "#D01C8B"   # "no buffer" / recalibrate branch – magenta
C_ARROW  = "#444444"   # arrows
C_TEXT   = "#1A1A1A"
C_PHASE_TXT = "white"

BOXW  = 2.8   # box width
BOXH  = 0.60  # box height
HEADH = 0.40  # phase-header height
GAP   = 0.28  # vertical gap between boxes
FARR  = 0.10  # arrow head length

fig, axes = plt.subplots(1, 2, figsize=(10, 9))
fig.patch.set_facecolor("white")

# ─────────────────────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────────────────────

def phase_header(ax, x, y, w, h, label, color=C_PHASE):
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle="round,pad=0.04",
                         linewidth=0, facecolor=color, zorder=3)
    ax.add_patch(box)
    ax.text(x, y, label, ha="center", va="center",
            fontsize=8, fontweight="bold", color=C_PHASE_TXT, zorder=4)


def action_box(ax, x, y, w, h, label, sublabel=None,
               facecolor=C_ACTION, edgecolor="#AAAAAA", lw=1.0):
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle="round,pad=0.05",
                         linewidth=lw, edgecolor=edgecolor,
                         facecolor=facecolor, zorder=3)
    ax.add_patch(box)
    if sublabel:
        ax.text(x, y + 0.10, label, ha="center", va="center",
                fontsize=7.5, fontweight="bold", color=C_TEXT, zorder=4)
        ax.text(x, y - 0.12, sublabel, ha="center", va="center",
                fontsize=6.5, color="#555555", zorder=4)
    else:
        ax.text(x, y, label, ha="center", va="center",
                fontsize=7.5, fontweight="bold", color=C_TEXT, zorder=4)


def down_arrow(ax, x, y_top, y_bot, color=C_ARROW):
    ax.annotate("", xy=(x, y_bot + 0.02), xytext=(x, y_top - 0.02),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=1.3, mutation_scale=10), zorder=5)


def branch_arrow(ax, x_from, y_from, x_to, y_to, label="",
                 color=C_ARROW, connectionstyle="arc3,rad=0.0"):
    ax.annotate("", xy=(x_to, y_to), xytext=(x_from, y_from),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2,
                                connectionstyle=connectionstyle,
                                mutation_scale=10), zorder=5)
    if label:
        mx = (x_from + x_to) / 2
        my = (y_from + y_to) / 2
        ax.text(mx, my, label, ha="center", va="bottom",
                fontsize=6, color=color, zorder=6)


# ─────────────────────────────────────────────────────────────────────────────
# LEFT PANEL  –  Pre-Deployment Screening
# ─────────────────────────────────────────────────────────────────────────────
ax = axes[0]
ax.set_xlim(-0.2, 3.2)
ax.set_ylim(-0.5, 9.4)
ax.axis("off")
ax.set_title("Pre-Deployment Screening", fontsize=9, fontweight="bold",
             color=C_PHASE, pad=6)

X = 1.5   # centre x
Y = [9.0, 8.1, 7.0, 5.9, 4.9, 3.9, 3.0, 1.9, 0.7]

# Step labels
phase_header(ax, X, Y[0], BOXW, HEADH, "① Assemble Training Data")
down_arrow(ax, X, Y[0] - HEADH/2, Y[1] + BOXH/2)

action_box(ax, X, Y[1], BOXW, BOXH,
           "Train candidate architectures",
           "(same data, same features, same split)")
down_arrow(ax, X, Y[1] - BOXH/2, Y[2] + BOXH/2)

phase_header(ax, X, Y[2], BOXW, HEADH, "② Measure Training-time Cal. Slope")
down_arrow(ax, X, Y[2] - HEADH/2, Y[3] + BOXH/2)

action_box(ax, X, Y[3], BOXW, BOXH,
           "Evaluate held-out calibration slope",
           "on internal (training-era) test set")
down_arrow(ax, X, Y[3] - BOXH/2, Y[4] + HEADH/2)

phase_header(ax, X, Y[4], BOXW, HEADH, "③ Predict Deployment Robustness")
down_arrow(ax, X, Y[4] - HEADH/2, Y[5] + BOXH/2)

# Decision diamond approximation: two outcome boxes side-by-side
DX = 0.72
action_box(ax, X - DX, Y[5], 1.25, BOXH,
           "slope < 1.0",
           "buffer present ✓",
           facecolor="#EBF7E3", edgecolor=C_GOOD, lw=1.4)
action_box(ax, X + DX, Y[5], 1.25, BOXH,
           "slope ≈ 1.0",
           "no buffer ✗",
           facecolor="#FCE8F1", edgecolor=C_WARN, lw=1.4)

# arrows from predict box to two outcomes
branch_arrow(ax, X - 0.55, Y[4] - HEADH/2,
             X - DX, Y[5] + BOXH/2, color=C_GOOD)
branch_arrow(ax, X + 0.55, Y[4] - HEADH/2,
             X + DX, Y[5] + BOXH/2, color=C_WARN)

# converge back to architecture selection
ax.annotate("", xy=(X - DX, Y[6] + BOXH/2),
            xytext=(X - DX, Y[5] - BOXH/2),
            arrowprops=dict(arrowstyle="-|>", color=C_GOOD, lw=1.2,
                            mutation_scale=9), zorder=5)
ax.annotate("", xy=(X + DX, Y[6] + BOXH/2),
            xytext=(X + DX, Y[5] - BOXH/2),
            arrowprops=dict(arrowstyle="-|>", color=C_WARN, lw=1.2,
                            mutation_scale=9), zorder=5)
# horizontal merge line
ax.plot([X - DX, X + DX], [Y[6] + BOXH/2, Y[6] + BOXH/2],
        color=C_ARROW, lw=1.2, zorder=4)

phase_header(ax, X, Y[6], BOXW, HEADH, "④ Architecture Selection")
ax.text(X, Y[6] - HEADH/2 - 0.08,
        "prefer slope < 1.0 under expected upward shift",
        ha="center", va="top", fontsize=6, color="#555555")
down_arrow(ax, X, Y[6] - HEADH/2 - 0.18, Y[7] + BOXH/2)

action_box(ax, X, Y[7], BOXW, BOXH,
           "Document training-time calibration slope",
           "in model governance record")
down_arrow(ax, X, Y[7] - BOXH/2, Y[8] + HEADH/2)

phase_header(ax, X, Y[8], BOXW, HEADH, "⑤ Deploy", color="#1B7837")

ax.text(X, -0.25, "Hypothesis: slope deviation below 1.0\nencodes buffer capacity against upward drift",
        ha="center", va="top", fontsize=6.2, color="#333333",
        style="italic",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F5F5F5",
                  edgecolor="#CCCCCC", lw=0.8))


# ─────────────────────────────────────────────────────────────────────────────
# RIGHT PANEL  –  Deployment Governance
# ─────────────────────────────────────────────────────────────────────────────
ax = axes[1]
ax.set_xlim(-0.2, 3.2)
ax.set_ylim(-0.5, 9.4)
ax.axis("off")
ax.set_title("Deployment Governance", fontsize=9, fontweight="bold",
             color=C_PHASE, pad=6)

X = 1.5
Y2 = [9.0, 8.1, 7.0, 5.9, 4.85, 4.0, 2.9, 1.9, 0.7]

phase_header(ax, X, Y2[0], BOXW, HEADH, "① Deployed Model in Production")
down_arrow(ax, X, Y2[0] - HEADH/2, Y2[1] + BOXH/2)

action_box(ax, X, Y2[1], BOXW, BOXH,
           "Collect outcome labels",
           "from routine clinical recording")
down_arrow(ax, X, Y2[1] - BOXH/2, Y2[2] + HEADH/2)

phase_header(ax, X, Y2[2], BOXW, HEADH, "② Periodic Calibration Assessment")
down_arrow(ax, X, Y2[2] - HEADH/2, Y2[3] + BOXH/2)

action_box(ax, X, Y2[3], BOXW, BOXH,
           "Compute calibration slope + 95% bootstrap CI",
           "on recent deployment cohort")
down_arrow(ax, X, Y2[3] - BOXH/2, Y2[4] + HEADH/2)

phase_header(ax, X, Y2[4], BOXW, HEADH, "③ Apply Governance Trigger")
ax.text(X, Y2[4] - HEADH/2 - 0.06,
        "slope > 1.10  AND  CI entirely excludes 1.0",
        ha="center", va="top", fontsize=6.5,
        color=C_WARN, fontweight="bold")

# Two branches: trigger met / not met
DX2 = 0.72
action_box(ax, X - DX2, Y2[5], 1.25, BOXH,
           "Trigger MET",
           "recalibrate →",
           facecolor="#FCE8F1", edgecolor=C_WARN, lw=1.4)
action_box(ax, X + DX2, Y2[5], 1.25, BOXH,
           "Trigger NOT MET",
           "continue monitoring",
           facecolor="#EBF7E3", edgecolor=C_GOOD, lw=1.4)

branch_arrow(ax, X - 0.55, Y2[4] - HEADH/2 - 0.22,
             X - DX2, Y2[5] + BOXH/2, color=C_WARN)
branch_arrow(ax, X + 0.55, Y2[4] - HEADH/2 - 0.22,
             X + DX2, Y2[5] + BOXH/2, color=C_GOOD)

# "Trigger MET" → recalibration box
down_arrow(ax, X - DX2, Y2[5] - BOXH/2, Y2[6] + HEADH/2, color=C_WARN)

phase_header(ax, X - DX2, Y2[6], 1.3, HEADH,
             "④ Platt Scaling", color=C_WARN)
ax.text(X - DX2, Y2[6] - HEADH/2 - 0.06,
        "fit on recent rolling window\n(no model retraining needed)",
        ha="center", va="top", fontsize=6, color="#555555")
down_arrow(ax, X - DX2, Y2[6] - HEADH/2 - 0.30, Y2[7] + BOXH/2, color=C_WARN)

action_box(ax, X - DX2, Y2[7], 1.3, BOXH,
           "Updated model",
           "slope → near-ideal",
           facecolor="#FCE8F1", edgecolor=C_WARN, lw=1.2)

# "Trigger NOT MET" → RIGHT outer edge → "Periodic Calibration Assessment"
# Route: right side of box → far right → up → right side of Periodic Cal box
ax.plot([X + DX2 + 1.25/2, 3.05], [Y2[5], Y2[5]],
        color=C_GOOD, lw=1.2, zorder=5)
ax.plot([3.05, 3.05], [Y2[5], Y2[2]],
        color=C_GOOD, lw=1.2, zorder=5)
ax.annotate("", xy=(X + BOXW/2, Y2[2]), xytext=(3.05, Y2[2]),
            arrowprops=dict(arrowstyle="-|>", color=C_GOOD, lw=1.2,
                            mutation_scale=9), zorder=5)
ax.text(3.10, (Y2[5] + Y2[2]) / 2,
        "next\ncycle", ha="left", va="center",
        fontsize=6, color=C_GOOD)

# "Updated model" → LEFT outer edge → "Periodic Calibration Assessment"
# Route: left side of box → far left → up → left side of Periodic Cal box
ax.plot([X - DX2 - 1.3/2, -0.05], [Y2[7], Y2[7]],
        color=C_WARN, lw=1.2, zorder=5)
ax.plot([-0.05, -0.05], [Y2[7], Y2[2]],
        color=C_WARN, lw=1.2, zorder=5)
ax.annotate("", xy=(X - BOXW/2, Y2[2]), xytext=(-0.05, Y2[2]),
            arrowprops=dict(arrowstyle="-|>", color=C_WARN, lw=1.2,
                            mutation_scale=9), zorder=5)
ax.text(-0.10, (Y2[7] + Y2[2]) / 2,
        "next\ncycle", ha="right", va="center",
        fontsize=6, color=C_WARN)

# Architecture-specific note
ax.text(X, Y2[8],
        "GB: lighter monitoring cadence\n(slope near-ideal at deployment)\n"
        "RF: active monitoring required\n(larger recalibration benefit)",
        ha="center", va="center", fontsize=6.5, color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F5F5F5",
                  edgecolor="#CCCCCC", lw=0.8))

# ─────────────────────────────────────────────────────────────────────────────
# Shared supra-title and caption area
# ─────────────────────────────────────────────────────────────────────────────
fig.text(0.5, 0.98,
         "Architecture-Stratified Calibration Governance Paradigm",
         ha="center", va="top", fontsize=11, fontweight="bold", color=C_TEXT)

fig.text(0.5, 0.005,
         "Figure. Proposed two-phase deployment paradigm. Left: pre-deployment screening uses "
         "the training-time calibration slope as an indicator of buffer capacity against "
         "prospective upward drift. Right: deployment governance applies a trigger rule "
         "(slope > 1.10, CI entirely excludes 1.0) to determine when Platt-scaling "
         "recalibration is warranted. No model retraining or access to original training data "
         "is required at either stage.",
         ha="center", va="bottom", fontsize=6.5, color="#444444",
         wrap=True)

plt.tight_layout(rect=[0, 0.05, 1, 0.97])
plt.savefig(OUTPUT_DIR / "deployment_paradigm.png",
            dpi=300, bbox_inches="tight", facecolor="white")
plt.savefig(OUTPUT_DIR / "deployment_paradigm.pdf",
            bbox_inches="tight", facecolor="white")
print("Saved: deployment_paradigm.png + .pdf")
