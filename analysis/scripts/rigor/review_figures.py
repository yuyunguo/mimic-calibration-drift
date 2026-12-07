"""Main-text training-diagnostics figure for peer-review round 1 (Addendum A2, item iii).

Reads ``analysis/outputs/rigor/review_r1/diag_*_{F1,F2,S15_F2}.csv``; no refitting.

fig_training_diagnostics (main-text Figure 2), F1 left and F2 right; every panel marks the log-loss
of a constant prediction at the training prevalence (dotted):
(a, b) gradient boosting log-loss per round; (c, d) random forest log-loss per number of trees
(training, out-of-bag, validation); (e, f) logistic regression regularization path; (g, h)
grouped learning curves for all three architectures (mean and SD over groups).

fig_threshold_metrics (main-text Figure 3): balanced accuracy at the training-prevalence threshold
and accuracy at 0.5, per boosting round and per tree, F1 and F2, with the accuracy of predicting
survival for everyone (dotted).
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import matplotlib.ticker as mticker

from manuscript_figures import ARCH, GREY, INK, RED, panel_label, save, style

logger = logging.getLogger("review_figures")
ROOT = Path(__file__).resolve().parents[3]
R1 = ROOT / "analysis" / "outputs" / "rigor" / "review_r1"
SEC = {fs: ROOT / "analysis" / "outputs" / "rigor" / f"CAL_{fs}_hospital_expire_flag" / "secondary"
       for fs in ("F1", "F2")}
FS_LAB = {"F1": "F1 (admission-time)", "F2": "F2 (24-hour)"}


def _const_logloss(p: float) -> float:
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))


def _gb_panel(ax: plt.Axes, fs: str) -> None:
    gb = pd.read_csv(R1 / f"diag_gb_stages_{fs}.csv")
    base = _const_logloss(float(gb.threshold.iloc[0]))
    for s, c, lab in (("train", GREY, "training"), ("val", ARCH["GB"], "validation")):
        d = gb[gb.set == s].sort_values("round")
        ax.plot(d["round"], d.log_loss, color=c, lw=1.2, label=lab)
    r = int(gb[(gb.set == "val") & gb.selected]["round"].iloc[0])
    ax.axvline(r, color=RED, lw=0.8, ls="--")
    ax.text(r + 15, base * 1.045, f"selected: {r} rounds", color=RED, fontsize=6, va="top")
    ax.axhline(base, color=INK, lw=0.7, ls=":", label="constant prediction")
    lo = min(gb.log_loss.min(), base) * 0.97
    ax.set_ylim(lo, base * 1.06)
    ax.set_xlabel("Boosting round")
    ax.set_ylabel("Log-loss")
    ax.set_title(f"Gradient boosting, {FS_LAB[fs]}")


def _trees_axis(ax: plt.Axes) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(mticker.FixedLocator([5, 10, 20, 50, 100, 200, 500]))
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%d"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())


def _rf_panel(ax: plt.Axes, fs: str) -> None:
    rf = pd.read_csv(R1 / f"diag_rf_growth_{fs}.csv")
    base = _const_logloss(float(rf.threshold.iloc[0]))
    for s, c, lab, ls in (("train", GREY, "training", "-"), ("oob", ARCH["RF"], "out-of-bag", "-"),
                          ("val", INK, "validation", "--")):
        d = rf[(rf.set == s) & (rf.trees >= 5)].sort_values("trees")
        ax.plot(d.trees, d.log_loss, color=c, lw=1.2, ls=ls, label=lab)
    ax.axhline(base, color=INK, lw=0.7, ls=":", label="constant prediction")
    lo = rf[rf.trees >= 5].log_loss.min() * 0.97
    ax.set_ylim(lo, max(base * 1.06, rf[(rf.trees >= 5)].log_loss.max() * 1.01))
    _trees_axis(ax)
    ax.set_xlabel("Number of trees (log scale)")
    ax.set_ylabel("Log-loss")
    ax.set_title(f"Random forest, {FS_LAB[fs]}")


def _base(fs: str) -> float:
    return _const_logloss(float(pd.read_csv(R1 / f"diag_gb_stages_{fs}.csv").threshold.iloc[0]))


def _lr_path_panel(ax: plt.Axes, fs: str) -> None:
    p = pd.read_csv(SEC[fs] / "diag_lr_path.csv")
    ax.semilogx(p.C, p.train_log_loss, color=GREY, lw=1.2, marker="o", ms=3, label="training")
    ax.semilogx(p.C, p.val_log_loss, color=ARCH["LR"], lw=1.2, marker="o", ms=3, label="validation")
    base = _base(fs)
    ax.axhline(base, color=INK, lw=0.7, ls=":", label="constant prediction")
    lo = min(p.train_log_loss.min(), p.val_log_loss.min()) * 0.97
    ax.set_ylim(lo, max(base, p.train_log_loss.max(), p.val_log_loss.max()) * 1.03)
    ax.set_xlabel("Inverse regularization strength C (log scale)")
    ax.set_ylabel("Log-loss")
    ax.set_title(f"Logistic regression path, {FS_LAB[fs]}")


def _learning_panel(ax: plt.Axes, fs: str) -> None:
    d = pd.read_csv(SEC[fs] / "diag_learning_curves.csv")
    d = d[d.metric == "log_loss"]
    for arch in ("RF", "GB", "LR"):
        for side, ls in (("train", "-"), ("heldout", "--")):
            x = d[(d.arch == arch) & (d.side == side)].sort_values("n_train")
            ax.errorbar(x.n_train, x["mean"], yerr=x.sd, color=ARCH[arch], ls=ls, lw=1.1, capsize=1.5,
                        elinewidth=0.6, label=f"{arch} {'training' if side == 'train' else 'held-out'}")
    ax.axhline(_base(fs), color=INK, lw=0.7, ls=":")
    ax.set_xlabel("Training-set size (admissions)")
    ax.set_ylabel("Log-loss")
    ax.set_title(f"Learning curves, {FS_LAB[fs]}")


def _acc_panel(ax: plt.Axes, kind: str, fs: str = "F2") -> None:
    f = R1 / (f"diag_gb_stages_{fs}.csv" if kind == "GB" else f"diag_rf_growth_{fs}.csv")
    d = pd.read_csv(f)
    x = "round" if kind == "GB" else "trees"
    if kind == "RF":
        d = d[d.trees >= 5]
    for s, c in (("train", GREY), ("val", ARCH[kind])):
        e = d[d.set == s].sort_values(x)
        ax.plot(e[x], e.balanced_accuracy, color=c, lw=1.2,
                label=f"balanced accuracy, {'training' if s == 'train' else 'validation'}")
        ax.plot(e[x], e.accuracy, color=c, lw=0.9, ls="--",
                label=f"accuracy at 0.5, {'training' if s == 'train' else 'validation'}")
    br = float(d[d.set == "val"].base_rate_accuracy.iloc[0])
    ax.axhline(br, color=INK, lw=0.7, ls=":", label="predict survival for all")
    ax.axhline(0.5, color=INK, lw=0.4, ls="-", alpha=0.4)
    ax.set_ylim(0.45, 1.0)
    if kind == "RF":
        _trees_axis(ax)
    ax.set_xlabel("Boosting round" if kind == "GB" else "Number of trees (log scale)")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{'Gradient boosting' if kind == 'GB' else 'Random forest'}, {FS_LAB[fs]}")


def fig_training_diagnostics() -> None:
    style()
    fig, axes = plt.subplots(4, 2, figsize=(7.2, 10.0))
    for j, fs in enumerate(("F1", "F2")):
        _gb_panel(axes[0, j], fs)
        _rf_panel(axes[1, j], fs)
        _lr_path_panel(axes[2, j], fs)
        _learning_panel(axes[3, j], fs)
    axes[0, 0].legend(frameon=False, loc="lower left")
    axes[1, 0].legend(frameon=False, loc="upper right")
    axes[2, 0].legend(frameon=False, loc="upper right")
    axes[3, 0].legend(frameon=False, ncol=3, fontsize=5.6, loc="lower right")
    for ax, lab in zip(axes.ravel(), "abcdefgh"):
        panel_label(ax, lab)
    fig.tight_layout(h_pad=1.4, w_pad=2.0)
    save(fig, "fig_training_diagnostics")


def fig_threshold_metrics() -> None:
    style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    for j, fs in enumerate(("F1", "F2")):
        _acc_panel(axes[0, j], "GB", fs)
        _acc_panel(axes[1, j], "RF", fs)
    from matplotlib.lines import Line2D
    key = [Line2D([], [], color=INK, lw=1.2, label="balanced accuracy (threshold = training prevalence)"),
           Line2D([], [], color=INK, lw=0.9, ls="--", label="accuracy at 0.5"),
           Line2D([], [], color=GREY, lw=1.2, label="training"),
           Line2D([], [], color=ARCH["GB"], lw=1.2, label="validation (GB)"),
           Line2D([], [], color=ARCH["RF"], lw=1.2, label="validation (RF)"),
           Line2D([], [], color=INK, lw=0.7, ls=":", label="predict survival for all")]
    axes[1, 1].legend(handles=key, frameon=False, fontsize=5.8, loc="lower right")
    for ax, lab in zip(axes.ravel(), "abcd"):
        panel_label(ax, lab)
    fig.tight_layout(h_pad=1.4, w_pad=2.0)
    save(fig, "fig_threshold_metrics")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fig_training_diagnostics()
    fig_threshold_metrics()
