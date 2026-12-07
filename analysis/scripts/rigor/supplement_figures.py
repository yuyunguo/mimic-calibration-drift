"""Supplementary training-diagnostic figures and generalization-gap table from stored outputs.

No refitting. Every plotted value is read from ``analysis/outputs/rigor/CAL_F*/secondary`` and
``analysis/outputs/rigor/tables/generalization_gap.csv`` and asserted against the values quoted in
Supplementary Note 1 and the main text.

Fig. S1  GB per-round and RF per-tree log-loss (selected round marked).
Fig. S2  Grouped learning curves (training vs held-out log-loss) for RF, GB, LR.
Fig. S3  LR regularization path and optimizer convergence.
Table S2 Log-loss and Brier score by data partition (nested fits, mean and SD), written as LaTeX.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from manuscript_figures import ARCH, BLUE, GREY, INK, RED, panel_label, save, style

logger = logging.getLogger("supplement_figures")
ROOT = Path(__file__).resolve().parents[3]
RIG = ROOT / "analysis" / "outputs" / "rigor"
OUT = ROOT / "Bioengineering" / "figures_new"
FS = {"F1": "CAL_F1_hospital_expire_flag", "F2": "CAL_F2_hospital_expire_flag"}
FS_LAB = {"F1": "F1 (admission-time)", "F2": "F2 (24-hour)"}


def sec(fs: str, name: str) -> Path:
    return RIG / FS[fs] / "secondary" / name


def _constant_logloss(fs: str) -> float:
    """Log-loss of a constant prediction at the development-training prevalence (single split)."""
    p = float(pd.read_csv(RIG / "review_r1" / f"diag_gb_stages_{fs}.csv").threshold.iloc[0])
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))


def fig_boosting_forest() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    selected_expected = {"F1": 35, "F2": 76}
    oob_expected = {"F1": (0.3227, 0.3223), "F2": (0.2721, 0.2712)}
    for j, fs in enumerate(("F1", "F2")):
        gb = pd.read_csv(sec(fs, "diag_gb_stages.csv"))
        sel = gb[(gb.set == "val") & gb.selected]
        assert len(sel) == 1 and int(sel["round"].iloc[0]) == selected_expected[fs], (fs, sel)
        ax = axes[0, j]
        for s, c, lab in (("train", GREY, "training"), ("val", ARCH["GB"], "validation")):
            d = gb[gb.set == s].sort_values("round")
            ax.plot(d["round"], d.log_loss, color=c, lw=1.2, label=lab)
        r = int(sel["round"].iloc[0])
        base = _constant_logloss(fs)
        ax.axhline(base, color=INK, lw=0.7, ls=":", label="constant prediction")
        ax.set_ylim(min(gb.log_loss.min(), base) * 0.97, base * 1.06)
        ax.axvline(r, color=RED, lw=0.8, ls="--")
        ax.text(r, ax.get_ylim()[1], f" selected: {r} rounds", color=RED, fontsize=6.5, va="top", ha="left")
        ax.set_xlabel("Boosting round"); ax.set_ylabel("Log-loss"); ax.set_title(f"Gradient boosting, {FS_LAB[fs]}")
        if j == 0:
            ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.18))
        rf = pd.read_csv(sec(fs, "diag_rf_growth.csv"))
        o = rf[rf.set == "oob"].set_index("trees").log_loss
        for t, v in zip((100, 500), oob_expected[fs]):
            assert abs(o.loc[t] - v) < 6e-5, (fs, t, o.loc[t], v)
        ax = axes[1, j]
        for s, c, lab in (("train", GREY, "training"), ("oob", ARCH["RF"], "out-of-bag"), ("val", INK, "validation")):
            d = rf[rf.set == s].sort_values("trees")
            ax.plot(d.trees, d.log_loss, color=c, lw=1.2, label=lab, ls="-" if s != "val" else ":")
        ax.set_xlabel("Number of trees"); ax.set_ylabel("Log-loss"); ax.set_title(f"Random forest, {FS_LAB[fs]}")
        ax.set_ylim(top=min(ax.get_ylim()[1], 0.7))
        if j == 0:
            ax.legend(frameon=False, loc="upper right")
    for ax, lab in zip(axes.ravel(), "abcd"):
        panel_label(ax, lab)
    fig.tight_layout()
    save(fig, "figS1_boosting_forest")


def fig_learning_curves() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=False)
    expected_end = {("F1", "RF"): (0.319, 0.323), ("F1", "GB"): (0.319, 0.323), ("F1", "LR"): (0.322, 0.323),
                    ("F2", "RF"): (0.222, 0.270), ("F2", "GB"): (0.233, 0.274), ("F2", "LR"): (0.272, 0.276)}
    for ax, fs in zip(axes, ("F1", "F2")):
        d = pd.read_csv(sec(fs, "diag_learning_curves.csv"))
        d = d[d.metric == "log_loss"]
        nmax = d.n_train.max()
        for arch in ("RF", "GB", "LR"):
            for side, ls in (("train", "-"), ("heldout", "--")):
                x = d[(d.arch == arch) & (d.side == side)].sort_values("n_train")
                ax.errorbar(x.n_train, x["mean"], yerr=x.sd, color=ARCH[arch], ls=ls, lw=1.1, capsize=1.5, elinewidth=0.6,
                            label=f"{arch} {'training' if side == 'train' else 'held-out'}")
            e = d[(d.arch == arch) & (d.n_train == nmax)].set_index("side")["mean"]
            tr, ho = expected_end[(fs, arch)]
            assert abs(e["train"] - tr) < 6e-4 and abs(e["heldout"] - ho) < 6e-4, (fs, arch, e.to_dict())
        ax.set_xlabel("Training-set size (admissions)"); ax.set_ylabel("Log-loss"); ax.set_title(FS_LAB[fs])
        if fs == "F1":
            ax.legend(frameon=False, ncol=2, fontsize=6, loc="upper right")
    for ax, lab in zip(axes, "ab"):
        panel_label(ax, lab)
    fig.tight_layout()
    save(fig, "figS2_learning_curves")


def fig_logistic() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6))
    iters = {"F1": 11, "F2": 13}
    for j, fs in enumerate(("F1", "F2")):
        summ = json.loads(sec(fs, "diag_lr_summary.json").read_text())
        assert summ["converged"] and summ["n_iter"] == iters[fs] and summ["grad_max_abs"] < 6e-5, (fs, summ)
        p = pd.read_csv(sec(fs, "diag_lr_path.csv"))
        ax = axes[0, j]
        ax.semilogx(p.C, p.train_log_loss, color=GREY, lw=1.2, marker="o", ms=3, label="training")
        ax.semilogx(p.C, p.val_log_loss, color=ARCH["LR"], lw=1.2, marker="o", ms=3, label="validation")
        ax.set_xlabel("Inverse regularization strength C"); ax.set_ylabel("Log-loss"); ax.set_title(f"Regularization path, {FS_LAB[fs]}")
        if j == 0:
            ax.legend(frameon=False)
        t = pd.read_csv(sec(fs, "diag_lr_trajectory.csv"))
        ax = axes[1, j]
        ax.semilogy(t.iteration, t.objective, color=ARCH["LR"], lw=1.2, marker="o", ms=3)
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("Optimizer iteration"); ax.set_ylabel("Objective (log scale)"); ax.set_title(f"Convergence, {FS_LAB[fs]}")
    for ax, lab in zip(axes.ravel(), "abcd"):
        panel_label(ax, lab)
    fig.tight_layout()
    save(fig, "figS3_logistic")


def table_gap() -> None:
    g = pd.read_csv(RIG / "tables" / "generalization_gap.csv")
    g = g[g.layer.str.startswith("2")]
    cols = [("train", "Training"), ("heldout", "Outer-fold held-out"), ("internal_test", "Internal test"),
            ("2017 - 2019", "2017--2019"), ("2020 - 2022", "2020--2022")]
    lines = ["\\begin{tabular}{lllccccc}", "\\toprule",
             "Metric & Set & Model & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    for met, lab in (("log_loss", "Log-loss"), ("brier", "Brier score")):
        for fs in ("F1", "F2"):
            for arch in ("LR", "RF", "GB"):
                r = g[(g.featureset == fs) & (g.arch == arch)].set_index("set")
                assert (r.n_fits == 25).all(), (fs, arch)
                cells = [f"{r.loc[k, met + '_mean']:.3f} ({r.loc[k, met + '_std']:.4f})" for k, _ in cols]
                lines.append(f"{lab if (fs, arch) == ('F1', 'LR') else ''} & {fs} & {arch} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule" if met == "log_loss" else "")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tableS2_gap.tex").write_text("\n".join(lines) + "\n")
    logger.info("wrote tableS2_gap.tex")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    style()
    fig_boosting_forest()
    fig_learning_curves()
    fig_logistic()
    table_gap()


if __name__ == "__main__":
    main()
