"""Manuscript figures from stored outputs (no refitting, no new estimates).

Fig. 1  design schematic (eras, feature sets, validation layers).
Fig. 2  RF-GB / RF-LR slope contrasts: single-run (T1) vs expected-contrast (T2a) intervals,
        and the 25 fit-level contrasts.
Fig. 3  2020-22 CITL offset split into the prevalence shift and the remainder.

Every plotted value is read from ``analysis/outputs/rigor`` and checked against the manuscript tables.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

logger = logging.getLogger("manuscript_figures")
ROOT = Path(__file__).resolve().parents[3]
RIG = ROOT / "analysis" / "outputs" / "rigor"
OUT = ROOT / "Bioengineering" / "figures_new"

GREY, BLUE, RED, INK = "#8C8C8C", "#2B6CB0", "#C0392B", "#222222"
ARCH = {"RF": "#C8553D", "GB": "#3A7CA5", "LR": "#6B8E23"}
ERA_LAB = {"2017 - 2019": "2017–19", "2020 - 2022": "2020–22"}
PRIMARY = [("RF-GB", "A"), ("RF-GB", "D"), ("RF-LR", "A"), ("RF-LR", "D")]


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def panel_label(ax: plt.Axes, s: str) -> None:
    ax.text(-0.02, 1.06, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    logger.info("wrote %s", name)


# ---------------------------------------------------------------- Fig. 1
def _box(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str, body: str, fc: str = "white") -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=INK, lw=0.6))
    ax.text(x + 0.18, y + h - 0.3, title, fontsize=6.8, fontweight="bold", va="center")
    ax.text(x + 0.18, y + h - 0.65, body, fontsize=6.2, va="top", linespacing=1.35)


def fig_design() -> None:
    fig, ax = plt.subplots(figsize=(7.1, 4.3))
    ax.set_xlim(2007, 2023.2); ax.set_ylim(0, 12); ax.axis("off")
    eras = [(2008, 2010, "2008\u201310", "#E3E3E3", "retrospective\n(sensitivity only)"),
            (2011, 2013, "2011\u201313", "#E3E3E3", "retrospective\n(sensitivity only)"),
            (2014, 2016, "2014\u201316", "#BBD3EA", "development"),
            (2017, 2019, "2017\u201319", "#F6D8A8", "later era 1"),
            (2020, 2022, "2020\u201322", "#F6D8A8", "later era 2")]
    ax.text(2007.15, 11.6, "MIMIC-IV (one hospital system); eras by calendar year of admission",
            fontsize=7.5, fontweight="bold", va="center")
    for a, b, lab, col, sub in eras:
        ax.add_patch(Rectangle((a - 0.46, 9.3), b - a + 0.92, 1.5, fc=col, ec=INK, lw=0.6))
        ax.text((a + b) / 2, 10.05, lab, ha="center", va="center", fontsize=7.5, fontweight="bold")
        ax.text((a + b) / 2, 9.05, sub, ha="center", va="top", fontsize=6.3, color="#444444")
    _box(ax, 2007.15, 5.4, 7.5, 2.4, "Feature sets (a claim needs both to agree)",
         "F1 admission time: age, sex, emergency admission,\nprior admissions, Charlson index\n"
         "F2 24-hour landmark: F1 + first HR, SBP, RR, SpO\u2082,\ncreatinine, WBC, day-1 SOFA")
    _box(ax, 2014.85, 5.4, 3.9, 2.4, "Models", "random forest, gradient\nboosting, logistic regression;\ntuned on validation log-loss")
    _box(ax, 2018.95, 5.4, 4.15, 2.4, "Replication: eICU", "207 hospitals; same design\nwithin eICU: development\n2014, test 2015", fc="#FBEBD3")
    _box(ax, 2007.15, 2.0, 7.7, 2.7, "Layer 1: single grouped 70/15/15 split",
         "Train and tune on 2014\u201316; score the internal test set\nand each later era; grouped bootstrap;\n"
         "calibration slope and calibration-in-the-large\n(CITL) in each later era", fc="#F2F2F2")
    _box(ax, 2015.1, 2.0, 8.0, 2.7, "Layer 2: 5\u00d75 nested grouped CV (25 fits)",
         "Each fit: train, tune (3-fold inner loop), score the internal\ntest set and each later era; 200 bootstrap draws per fit,\n"
         "5,000 pooled draws: single-realization (T1);\nmean over repeated fits: training-process (T2)", fc="#F2F2F2")
    ax.text(2007.15, 0.85,
            "Claims: 8 contrasts per feature set (RF\u2013GB, RF\u2013LR; within-era and drift; 2 later eras), Holm at \u03b1 = 0.05.\n"
            "Bounds: slope gap 0.19 (95% one-sided); risk-scale margin 1 pp; CITL \u00b10.05 and \u00b10.10 logit (90% two-sided).",
            fontsize=6.3, va="center", linespacing=1.4)
    save(fig, "fig1_design")


# ---------------------------------------------------------------- Fig. 2
def load_influence() -> pd.DataFrame:
    frames = [pd.read_csv(RIG / "addendum_a1" / "outlier" / f"MIMIC_{fs}" / "influence_cells.csv") for fs in ("F1", "F2")]
    d = pd.concat(frames, ignore_index=True)
    return d[(d.metric == "slope") & d.pair.isin(["RF-GB", "RF-LR"]) & d.estimand.isin(["A", "D"])
             & d.era.isin(ERA_LAB)]


def check_against_table(d: pd.DataFrame) -> None:
    """The T1 95% intervals must equal the interval in layer2_contrasts.csv (manuscript Table 3)."""
    for fs in ("F1", "F2"):
        t = pd.read_csv(RIG / f"CAL_{fs}_hospital_expire_flag" / "layer2_contrasts.csv")
        for _, r in t.iterrows():
            pair = r["contrast"].split(":")[1]
            if pair not in ("RF-GB", "RF-LR"):
                continue
            m = d[(d.featureset == fs) & (d.pair == pair) & (d.estimand == r["estimand"]) & (d.era == r["era"])]
            assert len(m) == 1, (fs, r["contrast"], r["era"])
            assert abs(m.t1_lo_95.iloc[0] - r["ci_low"]) < 1e-9 and abs(m.t1_hi_95.iloc[0] - r["ci_high"]) < 1e-9
    logger.info("T1 intervals match layer2_contrasts.csv")
    # values quoted in the manuscript text (F2, within-era RF-GB): T1 upper 0.34/0.32, expected-contrast upper 0.09/0.05
    r = d[(d.featureset == "F2") & (d.pair == "RF-GB") & (d.estimand == "A")].set_index("era")
    assert [round(r.loc[e, "t1_hi_95"], 2) for e in ERA_LAB] == [0.34, 0.32]
    assert [round(r.loc[e, "t2a_hi_95"], 2) for e in ERA_LAB] == [0.09, 0.05]


def fig_contrasts() -> None:
    d = load_influence()
    check_against_table(d)
    fc = pd.concat([pd.read_csv(RIG / "addendum_a1" / "outlier" / f"MIMIC_{fs}" / "fit_contrasts.csv")
                    for fs in ("F1", "F2")], ignore_index=True)
    fc = fc[(fc.metric == "slope") & (fc.pair == "RF-GB") & (fc.estimand == "A")]
    assert (fc.groupby(["featureset", "era"]).size() == 25).all(), "each cell must have 25 fit-level contrasts"
    flagged = fc[fc.flag]
    assert set(zip(flagged.featureset, flagged.repeat, flagged.fold)) == {("F2", 4, 3)}, flagged
    assert [round(x, 2) for x in flagged.sort_values("era").c] == [0.35, 0.32]
    fig = plt.figure(figsize=(7.1, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.62, wspace=0.12, left=0.17, right=0.985)
    rows = [(p, e, era) for p, e in PRIMARY for era in ERA_LAB]
    ylab = [f"{'within-era' if e == 'A' else 'drift'} {p.replace('-', '–')}, {ERA_LAB[era]}" for p, e, era in rows]
    axes = []
    for j, fs in enumerate(("F1", "F2")):
        ax = fig.add_subplot(gs[0, j], sharey=axes[0] if axes else None)
        axes.append(ax)
        for i, (p, e, era) in enumerate(rows):
            r = d[(d.featureset == fs) & (d.pair == p) & (d.estimand == e) & (d.era == era)].iloc[0]
            y = len(rows) - 1 - i
            ax.plot([r.t1_lo_95, r.t1_hi_95], [y + 0.16, y + 0.16], color=GREY, lw=1.4, solid_capstyle="butt")
            ax.plot([r.t2a_lo_95, r.t2a_hi_95], [y - 0.16, y - 0.16], color=BLUE, lw=1.4, solid_capstyle="butt")
            ax.plot(r["mean"], y, "o", color=INK, ms=2.6, zorder=3)
            if p == "RF-GB" and e == "A":
                ax.plot([0.19, 0.19], [y - 0.42, y + 0.42], color=RED, lw=0.8, ls=(0, (3, 2)))
        ax.axvline(0, color=INK, lw=0.5)
        ax.set_xlim(-0.55, 0.45)
        ax.set_yticks(range(len(rows)))
        if j == 0:
            ax.set_yticklabels(ylab[::-1], fontsize=6.3)
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("slope contrast (95% interval)")
        ax.set_title("F1: admission time" if fs == "F1" else "F2: 24-hour landmark", loc="left", fontsize=7.5)
    panel_label(axes[0], "a")
    axes[0].plot([], [], color=GREY, lw=1.4, label="single realization (T1)")
    axes[0].plot([], [], color=BLUE, lw=1.4, label="training process: expected over splits (T2)")
    axes[0].plot([], [], color=RED, lw=0.8, ls=(0, (3, 2)), label="0.19 (within-era RF–GB)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.17), ncol=4, frameon=False, handlelength=1.8)
    bx = []
    for j, fs in enumerate(("F1", "F2")):
        ax = fig.add_subplot(gs[1, j], sharey=bx[0] if bx else None)
        bx.append(ax)
        for k, era in enumerate(ERA_LAB):
            g = fc[(fc.featureset == fs) & (fc.era == era)].sort_values("c")
            xs = k + np.linspace(-0.28, 0.28, len(g))
            ax.scatter(xs, g.c, s=7, color=BLUE, alpha=0.75, lw=0, zorder=2)
            for x, (_, r) in zip(xs[g.flag.to_numpy()], g[g.flag].iterrows()):
                ax.scatter([x], [r.c], s=26, facecolor="none", edgecolor=RED, lw=0.9, zorder=3)
                ax.annotate(f"repeat {int(r['repeat'])}, fold {int(r['fold'])}\n{r.c:.2f}", (x, r.c),
                            xytext=(10, -1), textcoords="offset points", fontsize=5.8, color=RED, va="center")
        ax.axhline(0.19, color=RED, lw=0.8, ls=(0, (3, 2)))
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_xticks(range(len(ERA_LAB)), [ERA_LAB[e] for e in ERA_LAB])
        ax.set_xlim(-0.55, 2.45)
        ax.set_ylim(-0.12, 0.42)
        if j == 1:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("fit-level within-era RF–GB\nslope contrast")
        ax.set_xlabel("era (25 fits each, ordered by value)")
        ax.set_title("F1: admission time" if fs == "F1" else "F2: 24-hour landmark", loc="left", fontsize=7.5)
    panel_label(bx[0], "b")
    save(fig, "fig2_contrasts")


# ---------------------------------------------------------------- Fig. 3
def fig_citl() -> None:
    t = pd.read_csv(RIG / "addendum_a1" / "prevalence" / "citl_prior_shift.csv")
    t = t[(t.run == "primary") & (t.era == "2020 - 2022")]
    # manuscript values: shift 0.241 (F1), 0.227 (F2); LR F2 remainder 0.133 (0.103 to 0.162)
    assert abs(t[t.featureset == "F1"].shift_mean.mean() - 0.241) < 0.001
    assert abs(t[t.featureset == "F2"].shift_mean.mean() - 0.227) < 0.001
    lr = t[(t.featureset == "F2") & (t.arch == "LR")].iloc[0]
    assert abs(lr.corrected_mean - 0.133) < 0.001 and abs(lr.corrected_lo - 0.103) < 0.001
    assert 0.275 <= t.raw_mean.min() and t.raw_mean.max() <= 0.365, "raw CITL range quoted as 0.28-0.36"
    assert (t.n_fits == 25).all()
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), sharey=True)
    for ax, fs, ttl in zip(axes, ("F1", "F2"), ("F1: admission time", "F2: 24-hour landmark")):
        g = t[t.featureset == fs].set_index("arch").loc[["RF", "GB", "LR"]]
        x = np.arange(3)
        ax.bar(x, g.shift_mean, width=0.55, color="#D9D9D9", ec=INK, lw=0.5)
        ax.bar(x, g.corrected_mean, bottom=g.shift_mean, width=0.55, color=[ARCH[a] for a in g.index], ec=INK, lw=0.5)
        ax.errorbar(x, g.shift_mean + g.corrected_mean,
                    yerr=[g.corrected_mean - g.corrected_lo, g.corrected_hi - g.corrected_mean],
                    fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
        for xi, (a, r) in zip(x, g.iterrows()):
            ax.text(xi, r.raw_mean + (r.corrected_hi - r.corrected_mean) + 0.012, f"{r.corrected_mean:.2f}",
                    ha="center", fontsize=6.3)
        ax.axhline(0.0, color=INK, lw=0.5)
        ax.set_xticks(x, g.index)
        ax.set_title(ttl, loc="left", fontsize=7.5)
        ax.set_ylim(0, 0.52)
    axes[0].set_ylabel("CITL in 2020–22 (logit)")
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(fc="#D9D9D9", ec=INK, lw=0.5, label="shift removed by prevalence-only correction"),
                            Patch(fc="white", ec=INK, lw=0.5, label="remainder (color = model); bars: 90% interval")],
                   loc="upper left", frameon=False, fontsize=6.0)
    panel_label(axes[0], "a")
    panel_label(axes[1], "b")
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig3_citl_decomposition")


# ---------------------------------------------------------------- Fig. capacity
def fig_capacity() -> None:
    """Absolute RF-GB slope contrast in F2 when RF depth is fixed (S14) and at tuned capacity."""
    runs = [("3", "S14_d3_CAL_F2_hospital_expire_flag"), ("5", "S14_d5_CAL_F2_hospital_expire_flag"),
            ("7", "S14_d7_CAL_F2_hospital_expire_flag"), ("unlimited", "S14_dNone_CAL_F2_hospital_expire_flag"),
            ("tuned", "CAL_F2_hospital_expire_flag")]
    rows = []
    for lab, d in runs:
        base = RIG / ("sensitivity" if d.startswith("S14") else "") / d / "layer2_contrasts.csv"
        t = pd.read_csv(base)
        t = t[(t.contrast == "A:RF-GB") & t.era.isin(ERA_LAB)]
        for _, r in t.iterrows():
            rows.append((lab, r.era, r.estimate, r.ci_low, r.ci_high, bool(r.supported)))
    df = pd.DataFrame(rows, columns=["depth", "era", "est", "lo", "hi", "supported"])
    # values quoted in the manuscript text (F2): 0.32/0.33, 0.18/0.18, 0.09/0.07, 0.04/0.00, tuned 0.04/0.00
    q = {("3", "2017 - 2019"): 0.32, ("3", "2020 - 2022"): 0.33, ("5", "2017 - 2019"): 0.18, ("5", "2020 - 2022"): 0.18,
         ("7", "2017 - 2019"): 0.09, ("7", "2020 - 2022"): 0.07, ("unlimited", "2017 - 2019"): 0.04,
         ("unlimited", "2020 - 2022"): 0.00, ("tuned", "2017 - 2019"): 0.04, ("tuned", "2020 - 2022"): 0.00}
    for (dep, era), v in q.items():
        got = df[(df.depth == dep) & (df.era == era)].est.iloc[0]
        assert abs(round(got, 2) - v) < 1e-9 or abs(got - v) < 0.0051, (dep, era, got, v)
    sup = df.groupby("depth").supported.apply(list).to_dict()
    assert sup == {"3": [True, True], "5": [True, True], "7": [True, False], "unlimited": [False, False],
                   "tuned": [False, False]}, sup
    fig, ax = plt.subplots(figsize=(4.9, 3.1))
    order = ["3", "5", "7", "unlimited", "tuned"]
    for k, era in enumerate(ERA_LAB):
        off = -0.12 if k == 0 else 0.12
        for i, dep in enumerate(order):
            r = df[(df.depth == dep) & (df.era == era)].iloc[0]
            col = BLUE if k == 0 else RED
            ax.plot([i + off] * 2, [r.lo, r.hi], color=col, lw=1.2)
            ax.plot(i + off, r.est, "o", ms=4.2, color=col if r.supported else "white", mec=col, mew=1.0, zorder=3)
        ax.plot([], [], "o", color=BLUE if k == 0 else RED, ms=4, label=ERA_LAB[era])
    ax.axhline(0, color=INK, lw=0.5)
    ax.axhline(0.19, color=GREY, lw=0.8, ls=(0, (3, 2)))
    ax.text(4.45, 0.205, "0.19", fontsize=6.3, color=GREY, ha="right")
    ax.axvline(3.5, color=GREY, lw=0.5)
    ax.set_xticks(range(5), ["3", "5", "7", "unlimited", "tuned\n(validation-\nselected)"])
    ax.set_xlabel("random forest depth")
    ax.set_ylabel("within-era RF\u2013GB slope contrast (F2)")
    ax.set_xlim(-0.5, 4.5)
    ax.legend(loc="upper right", frameon=False, title="era", title_fontsize=6.3)
    ax.plot([], [], "o", mfc="white", mec=INK, ms=4, label="not supported")
    save(fig, "fig_capacity")


def main() -> None:
    style()
    fig_design()
    fig_contrasts()
    fig_citl()
    fig_capacity()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
