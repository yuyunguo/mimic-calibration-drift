"""Figures for peer-review round 2 (Addendum A3). Reads stored CSVs only; no refitting.

fig_a3_dynamics (main text): MIMIC F1 (top) and F2 (bottom); per boosting round and per tree, the
log-loss and the threshold metrics of the A3 models on training and validation rows, with the
primary validation curve (and S15 for F2) for comparison. Rounds and trees on log scales.
fig_a3_gaps (main text): train minus held-out log-loss over the 25 outer fits per architecture,
primary vs S15 vs A3, MIMIC F1/F2 and eICU F1/F2, with the A3 threshold (0.010).
fig_s15_dynamics (supplement): step-by-step S15 curves (log-loss, balanced accuracy, accuracy at
0.5 with base rate) for F2 gradient boosting and random forest.
fig_a3_eicu_dynamics (supplement): fig_a3_dynamics for eICU (A3 only).
fig_a3_lr_learning (supplement): A3 logistic regression path and learning curves, MIMIC and eICU.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from manuscript_figures import ARCH, GREY, INK, RED, panel_label, save, style

logger = logging.getLogger("review_r2_figures")
ROOT = Path(__file__).resolve().parents[3]
RIG = ROOT / "analysis" / "outputs" / "rigor"
R1, R2 = RIG / "review_r1", RIG / "review_r2"
S15_COL = "#B8860B"
A3_GAP = 0.010
DB_LAB = {"MIMIC_F1": "MIMIC-IV F1 (admission-time)", "MIMIC_F2": "MIMIC-IV F2 (24-hour)",
          "eICU_F1": "eICU F1 (admission-time)", "eICU_F2": "eICU F2 (24-hour)"}


def _const_logloss(p: float) -> float:
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))


def _log_axis(ax: plt.Axes, ticks: tuple[int, ...]) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(mticker.FixedLocator(list(ticks)))
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%d"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())


def _read(path: Path) -> Optional[pd.DataFrame]:
    return pd.read_csv(path) if path.exists() else None


def _curves(kind: str, key: str) -> dict[str, Optional[pd.DataFrame]]:
    """A3, primary and S15 curve tables for one architecture and database/feature set."""
    stem = "gb_stages" if kind == "GB" else "rf_growth"
    fs = key.split("_")[1]
    out = {"A3": _read(R2 / f"diag_{stem}_A3_{key}.csv"), "primary": None, "S15": None}
    if key.startswith("MIMIC"):
        out["primary"] = _read(R1 / f"diag_{stem}_{fs}.csv")
        out["S15"] = _read(R1 / f"diag_{stem}_S15_{fs}.csv") if fs == "F2" else None
    return out


def _xcol(kind: str) -> str:
    return "round" if kind == "GB" else "trees"


def _loss_panel(ax: plt.Axes, kind: str, key: str) -> None:
    c = _curves(kind, key)
    x = _xcol(kind)
    a3 = c["A3"]
    base = _const_logloss(float(a3.threshold.iloc[0]))
    sets = (("train", "training"), ("val", "validation")) + ((("oob", "out-of-bag"),)
                                                             if kind == "RF" else ())
    for s, lab in sets:
        d = a3[(a3.set == s) & (a3[x] >= 1)].sort_values(x)
        ls = {"train": "-", "val": "-", "oob": "--"}[s]
        col = GREY if s == "train" else ARCH[kind]
        ax.plot(d[x], d.log_loss, color=col, lw=1.2, ls=ls, label=f"constrained {lab}")
    if c["primary"] is not None:
        d = c["primary"][(c["primary"].set == "val") & (c["primary"][x] >= (5 if kind == "RF" else 1))]
        d = d.sort_values(x)
        ax.plot(d[x], d.log_loss, color=INK, lw=0.8, ls="--", label="primary validation")
    if c["S15"] is not None and kind == "RF":
        d = c["S15"][(c["S15"].set == "val") & (c["S15"][x] >= 5)].sort_values(x)
        ax.plot(d[x], d.log_loss, color=S15_COL, lw=0.8, ls="-.", label="S15 validation")
    if kind == "GB":
        sel = a3[(a3.set == "val") & a3.selected]
        if len(sel):
            ax.axvline(int(sel["round"].iloc[0]), color=RED, lw=0.8, ls=":")
        if c["S15"] is not None:
            s15 = c["S15"][(c["S15"].set == "val") & c["S15"].selected]
            if len(s15):
                ax.axvline(int(s15["round"].iloc[0]), color=S15_COL, lw=0.8, ls=":")
    ax.axhline(base, color=INK, lw=0.6, ls=":", label="constant prediction")
    shown = [a3.log_loss]
    for k in ("primary", "S15"):
        if c[k] is not None:
            v = c[k][(c[k].set == "val") & (c[k][x] >= (5 if kind == "RF" else 1))]
            shown.append(v.log_loss)
    lo = min(min(v.min() for v in shown), base) * 0.97
    ax.set_ylim(lo, base * 1.04)
    _log_axis(ax, (1, 10, 100, 1000) if kind == "GB" else (1, 10, 100, 500))
    ax.set_xlabel("Boosting round (log)" if kind == "GB" else "Number of trees (log)")
    ax.set_ylabel("Log-loss")
    ax.set_title(f"{'Gradient boosting' if kind == 'GB' else 'Random forest'}, {DB_LAB[key]}")


def _acc_panel(ax: plt.Axes, kind: str, key: str, spec: str = "A3") -> None:
    c = _curves(kind, key)
    x = _xcol(kind)
    d0 = c[spec]
    for s in ("train", "val"):
        d = d0[(d0.set == s) & (d0[x] >= 1)].sort_values(x)
        col = GREY if s == "train" else (ARCH[kind] if spec == "A3" else S15_COL)
        ax.plot(d[x], d.balanced_accuracy, color=col, lw=1.2)
        ax.plot(d[x], d.accuracy, color=col, lw=0.8, ls="--")
    if spec == "A3" and c["primary"] is not None:
        d = c["primary"][c["primary"].set == "val"].sort_values(x)
        ax.plot(d[x], d.balanced_accuracy, color=INK, lw=0.8, ls="-.")
    br = float(d0[d0.set == "val"].base_rate_accuracy.iloc[0])
    ax.axhline(br, color=INK, lw=0.6, ls=":")
    ax.axhline(0.5, color=INK, lw=0.4, alpha=0.4)
    ax.set_ylim(0.45, 1.0)
    _log_axis(ax, (1, 10, 100, 1000) if kind == "GB" else (1, 10, 100, 500))
    ax.set_xlabel("Boosting round (log)" if kind == "GB" else "Number of trees (log)")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{'Gradient boosting' if kind == 'GB' else 'Random forest'}, {DB_LAB[key]}")


def _acc_key(spec_col: str, primary: bool = False) -> list[Line2D]:
    extra = ([Line2D([], [], color=INK, lw=0.8, ls="-.",
                     label="primary validation, balanced accuracy")] if primary else [])
    return extra + [Line2D([], [], color=INK, lw=1.2, label="balanced accuracy"),
            Line2D([], [], color=INK, lw=0.8, ls="--", label="accuracy at 0.5"),
            Line2D([], [], color=GREY, lw=1.2, label="training"),
            Line2D([], [], color=spec_col, lw=1.2, label="validation (model color)"),
            Line2D([], [], color=INK, lw=0.6, ls=":", label="predict survival for all")]


def _dynamics(keys: tuple[str, str], name: str) -> None:
    """Rows: GB and RF for the first key, then for the second; columns: log-loss, accuracy."""
    style()
    fig, axes = plt.subplots(4, 2, figsize=(7.2, 10.0))
    for i, key in enumerate(keys):
        for j, kind in enumerate(("GB", "RF")):
            _loss_panel(axes[2 * i + j, 0], kind, key)
            _acc_panel(axes[2 * i + j, 1], kind, key)
    axes[2, 0].legend(frameon=False, fontsize=5.6, loc="lower left")
    axes[3, 0].legend(frameon=False, fontsize=5.6, loc="upper right")
    mimic = keys[0].startswith("MIMIC")
    axes[3, 1].legend(handles=_acc_key(ARCH["RF"], primary=mimic), frameon=False, fontsize=5.6,
                      loc="lower right" if mimic else "center right")
    for ax, lab in zip(axes.ravel(), "abcdefgh"):
        panel_label(ax, lab)
    fig.tight_layout(h_pad=1.3, w_pad=2.0)
    save(fig, name)


def fig_a3_gaps() -> None:
    style()
    keys = [k for k in DB_LAB if (R2 / f"fit_gaps_{k}.csv").exists()]
    fig, axes = plt.subplots(1, len(keys), figsize=(2.5 * len(keys), 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    specs = {"primary": INK, "S15": S15_COL, "A3": RED}
    names = {"primary": "primary", "S15": "S15", "A3": "dynamics-constrained"}
    for ax, key in zip(axes, keys):
        g = pd.read_csv(R2 / f"fit_gaps_{key}.csv")
        present = [s for s in specs if s in set(g.spec)]
        width = 0.8 / len(present)
        for j, arch in enumerate(("LR", "GB", "RF")):
            for k, spec in enumerate(present):
                v = g[(g.arch == arch) & (g.spec == spec)].gap.to_numpy()
                if not len(v):
                    continue
                xpos = j + (k - (len(present) - 1) / 2) * width
                ax.scatter(np.full(len(v), xpos) + np.random.default_rng(j * 7 + k).uniform(
                    -width * 0.25, width * 0.25, len(v)), v, s=4, color=specs[spec], alpha=0.6,
                    lw=0)
                ax.hlines(v.mean(), xpos - width * 0.4, xpos + width * 0.4, color=specs[spec],
                          lw=1.4)
        ax.axhline(A3_GAP, color=RED, lw=0.6, ls=":")
        ax.axhline(0, color=INK, lw=0.4, alpha=0.5)
        ax.set_xticks(range(3), ["LR", "GB", "RF"])
        ax.set_title(DB_LAB[key])
    axes[0].set_ylabel("Held-out minus training log-loss")
    axes[-1].legend(handles=[Line2D([], [], color=c, marker="o", lw=0, ms=3, label=names[s])
                             for s, c in specs.items()] +
                    [Line2D([], [], color=RED, lw=0.6, ls=":", label="selection limit (0.010)")],
                    frameon=False, fontsize=5.6, loc="upper right")
    for ax, lab in zip(axes, "abcd"):
        panel_label(ax, lab)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_a3_gaps")


def fig_s15_dynamics() -> None:
    style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    for i, kind in enumerate(("GB", "RF")):
        stem = "gb_stages" if kind == "GB" else "rf_growth"
        d0 = pd.read_csv(R1 / f"diag_{stem}_S15_F2.csv")
        x = _xcol(kind)
        ax = axes[i, 0]
        for s, col, ls in (("train", GREY, "-"), ("val", S15_COL, "-"), ("oob", S15_COL, "--")):
            d = d0[(d0.set == s) & (d0[x] >= 1)].sort_values(x)
            if len(d):
                ax.plot(d[x], d.log_loss, color=col, lw=1.2, ls=ls,
                        label={"train": "training", "val": "validation", "oob": "out-of-bag"}[s])
        base = _const_logloss(float(d0.threshold.iloc[0]))
        ax.axhline(base, color=INK, lw=0.6, ls=":", label="constant prediction")
        if kind == "GB":
            sel = d0[(d0.set == "val") & d0.selected]
            if len(sel):
                ax.axvline(int(sel["round"].iloc[0]), color=RED, lw=0.8, ls=":",
                           label="S15 stopping round")
        ax.set_ylim(d0.log_loss.min() * 0.97, base * 1.04)
        _log_axis(ax, (1, 10, 100, 1000) if kind == "GB" else (1, 10, 100, 500))
        ax.set_ylabel("Log-loss")
        ax.set_xlabel("Boosting round (log)" if kind == "GB" else "Number of trees (log)")
        ax.set_title(f"S15 {'gradient boosting' if kind == 'GB' else 'random forest'}, F2")
        ax.legend(frameon=False, fontsize=5.6, loc="lower left")
        _acc_panel(axes[i, 1], kind, "MIMIC_F2", spec="S15")
        axes[i, 1].set_title(f"S15 {'gradient boosting' if kind == 'GB' else 'random forest'}, F2")
    axes[1, 1].legend(handles=_acc_key(S15_COL), frameon=False, fontsize=5.6, loc="lower right")
    for ax, lab in zip(axes.ravel(), "abcd"):
        panel_label(ax, lab)
    fig.tight_layout(h_pad=1.2, w_pad=1.6)
    save(fig, "fig_s15_dynamics")


def fig_a3_lr_learning() -> None:
    style()
    keys = [k for k in DB_LAB if (R2 / f"diag_learning_A3_{k}.csv").exists()]
    fig, axes = plt.subplots(2, len(keys), figsize=(2.4 * len(keys), 4.6), squeeze=False)
    for j, key in enumerate(keys):
        p = pd.read_csv(R2 / f"diag_lr_path_A3_{key}.csv")
        ax = axes[0, j]
        ax.plot(p.C, p.train_log_loss, color=GREY, lw=1.2, marker="o", ms=2, label="training")
        ax.plot(p.C, p.val_log_loss, color=ARCH["LR"], lw=1.2, marker="o", ms=2,
                label="validation")
        ax.set_xscale("log")
        ax.set_xlabel("C (inverse regularization)")
        ax.set_ylabel("Log-loss")
        ax.set_title(f"LR path, {key.replace('_', ' ').replace('MIMIC', 'MIMIC-IV')}", fontsize=7)
        lc = pd.read_csv(R2 / f"diag_learning_A3_{key}.csv")
        lc = lc[lc.metric == "log_loss"]
        ax = axes[1, j]
        for arch in ("LR", "GB", "RF"):
            for side, ls in (("train", "-"), ("heldout", "--")):  # as in Figure 2g,h
                d = lc[(lc.arch == arch) & (lc.side == side)].sort_values("n_train")
                ax.plot(d.n_train, d["mean"], color=ARCH[arch], lw=1.1, ls=ls,
                        label=f"{arch} {'training' if side == 'train' else 'held-out'}")
        ax.set_xlabel("Training admissions")
        ax.set_ylabel("Log-loss")
        ax.set_title(f"Learning curves, {key.replace('_', ' ').replace('MIMIC', 'MIMIC-IV')}", fontsize=7)
    axes[0, 0].legend(frameon=False, fontsize=5.6)
    axes[1, 0].legend(frameon=False, fontsize=5.0, ncol=2)
    for ax, lab in zip(axes.ravel(), "abcdefgh"):
        panel_label(ax, lab)
    fig.tight_layout(h_pad=1.2, w_pad=1.2)
    save(fig, "fig_a3_lr_learning")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fig_s15_dynamics()
    if (R2 / "diag_gb_stages_A3_MIMIC_F2.csv").exists():
        _dynamics(("MIMIC_F1", "MIMIC_F2"), "fig_a3_dynamics")
    if (R2 / "diag_gb_stages_A3_eICU_F2.csv").exists():
        _dynamics(("eICU_F1", "eICU_F2"), "fig_a3_eicu_dynamics")
    fig_a3_gaps()
    fig_a3_lr_learning()
