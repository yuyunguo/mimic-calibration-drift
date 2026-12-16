"""Supplementary Note 17 (Addendum A3, A3.1, A3.2): capacity figure and LaTeX tables.

Every value is read from stored outputs; a database/feature set whose runs are incomplete is
left out and logged. Run:  uv run python scripts/rigor/review_r2_supp.py
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from manuscript_figures import ARCH, GREY, OUT, panel_label, save, style
from rigor.review_r2 import holm_eight

logger = logging.getLogger("review_r2_supp")
ROOT = Path(__file__).resolve().parents[3]
RIG = ROOT / "analysis" / "outputs" / "rigor"
R2 = RIG / "review_r2"
KEYS = ("MIMIC_F1", "MIMIC_F2", "eICU_F1", "eICU_F2")
LAB = {"MIMIC_F1": "MIMIC-IV F1", "MIMIC_F2": "MIMIC-IV F2", "eICU_F1": "eICU F1",
       "eICU_F2": "eICU F2"}
RUNS = {"MIMIC_F1": {"primary": RIG / "CAL_F1_hospital_expire_flag",
                     "A3": RIG / "sensitivity" / "A3_CAL_F1_hospital_expire_flag"},
        "MIMIC_F2": {"primary": RIG / "CAL_F2_hospital_expire_flag",
                     "S15": RIG / "sensitivity" / "S15_CAL_F2_hospital_expire_flag",
                     "A3": RIG / "sensitivity" / "A3_CAL_F2_hospital_expire_flag"},
        "eICU_F1": {"primary": RIG / "eICU_F1", "A3": RIG / "a3" / "eICU_F1"},
        "eICU_F2": {"primary": RIG / "eICU_F2", "A3": RIG / "a3" / "eICU_F2"}}
LATE = {"MIMIC_F1": "2020 - 2022", "MIMIC_F2": "2020 - 2022", "eICU_F1": 2015, "eICU_F2": 2015}
SPEC_LAB = {"primary": "Primary", "S15": "S15", "A3": "Dyn.-constrained",
            "primary+Platt": "Primary + Platt", "A3+Platt": "Dyn.-constr. + Platt",
            "S15-primary": "S15 $-$ primary", "A3-primary": "Dyn. $-$ primary",
            "A3+Platt-primary": "Dyn. + Platt $-$ primary"}
ARCHS = ("RF", "GB", "LR")


def _done(key: str) -> bool:
    ok = all((d / "layer2_contrasts.csv").exists() for d in RUNS[key].values())
    if not ok:
        logger.warning("%s incomplete; left out", key)
    return ok


def _era(e: object) -> str:
    return str(e).replace(" - ", "--")


def _f(x: float, d: int = 3) -> str:
    return f"{round(x, d) + 0.0:.{d}f}".replace("-", "$-$")


def _wrap(body: list[str], cols: str, head: str, size: str = "footnotesize") -> str:
    return "\n".join([f"{{\\{size}\\centering", "\\begin{adjustbox}{max width=\\linewidth}",
                      f"\\begin{{tabular}}{{{cols}}}", "\\toprule", head + " \\\\", "\\midrule",
                      *body, "\\bottomrule", "\\end{tabular}", "\\end{adjustbox}\\par}", ""])


def _write(name: str, text: str) -> None:
    (OUT / f"{name}.tex").write_text(text, encoding="utf8")
    logger.info("wrote %s.tex", name)


# ---------------------------------------------------------------- Figure S4: capacity
def fig_capacity() -> None:
    keys = [k for k in KEYS if (R2 / f"a32_capacity_{k}.csv").exists()]
    style()
    fig, axes = plt.subplots(2, len(keys), figsize=(2.3 * len(keys), 4.8), squeeze=False)
    for j, key in enumerate(keys):
        c = pd.read_csv(R2 / f"a32_capacity_{key}.csv")
        c["d"] = c.depth.astype(str)
        ax = axes[0, j]
        gb = c[c.arch == "GB"]
        order = [str(d) for d in (1, 2, 3, 4, 5, 6, 8)]
        x = np.arange(len(order))
        for point, ls in (("val_min", "-"), ("last", "--")):
            for s, col in (("train", GREY), ("val", ARCH["GB"])):
                v = gb[(gb.point == point) & (gb.set == s)].set_index("d").loc[order]
                ax.plot(x, v.log_loss, color=col, ls=ls, lw=1.1, marker="o", ms=2,
                        label=f"{'training' if s == 'train' else 'validation'}, "
                              f"{'validation minimum' if point == 'val_min' else '2,000 rounds'}")
        ax.set_xticks(x, order)
        ax.set_xlabel("Gradient boosting depth")
        ax.set_title(f"GB, {LAB[key]}", fontsize=7)
        ax = axes[1, j]
        rf = c[(c.arch == "RF")]
        dorder = sorted(set(rf.d), key=lambda d: float("inf") if not d.isdigit() else int(d))
        x = np.arange(len(dorder))
        shades = plt.cm.Reds(np.linspace(0.35, 0.95, rf.leaf.nunique()))
        for leaf, col in zip(sorted(rf.leaf.unique()), shades):
            v = rf[(rf.leaf == leaf) & (rf.set == "val")].set_index("d").loc[dorder]
            ax.plot(x, v.log_loss, color=col, lw=1.0, marker="o", ms=2, label=f"leaf {leaf}")
        ax.set_xticks(x, ["full" if d.lower() == "none" else d for d in dorder])
        ax.set_xlabel("Random forest depth")
        ax.set_title(f"RF validation, {LAB[key]}", fontsize=7)
        top = rf[rf.set == "val"].log_loss.min()
        ax.set_ylim(top * 0.98, min(rf[rf.set == "val"].log_loss.max(), top * 1.25))
    for ax in axes[:, 0]:
        ax.set_ylabel("Log-loss")
    axes[0, 0].legend(frameon=False, fontsize=5.0, handlelength=3.2)
    axes[1, 0].legend(frameon=False, fontsize=5.0)
    for ax, lab in zip(axes.ravel(), "abcdefgh"):
        panel_label(ax, lab)
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    save(fig, "figS4_capacity")


# ---------------------------------------------------------------- Table S8: selection and gaps
def _short(arch: str, params: str) -> str:
    p = ast.literal_eval(params)
    if arch == "LR":
        return f"C {p['C']:g}"
    if arch == "GB":
        return (f"lr {p['learning_rate']:g}, depth {p['max_depth']}, subsample {p['subsample']:g}, "
                f"leaf {p['min_samples_leaf']}")
    mf = p.get("max_features", "sqrt")
    return f"depth {p['max_depth']}, leaf {p['min_samples_leaf']}, features {mf}"


def _fit_summary(run: Path) -> pd.DataFrame:
    m = pd.read_csv(run / "layer2_fit_metrics.csv")
    w = m[m.set.isin(["train", "heldout"])].pivot_table(
        index=["arch", "repeat", "fold"], columns="set", values="log_loss")
    gap = (w.heldout - w.train).groupby("arch").agg(["mean", "std"])
    h = m[m.set == "heldout"].groupby("arch")[["log_loss", "auroc", "slope"]].mean()
    return gap.join(h)


def table_selection() -> None:
    body = []
    for key in [k for k in KEYS if _done(k)]:
        sel = pd.read_csv(RUNS[key]["A3"] / "layer2_selected.csv")
        fits = {s: _fit_summary(d) for s, d in RUNS[key].items()}
        body.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{LAB[key]}}}}} \\\\")
        for arch in ARCHS:
            s = sel[sel.arch == arch]
            top = s.params.value_counts()
            rounds = (f"{s.rounds.mean():.0f} ({s.rounds.min():.0f}--{s.rounds.max():.0f})"
                      if arch == "GB" else "--")
            p, a = fits["primary"].loc[arch], fits["A3"].loc[arch]
            body.append(" & ".join([
                arch, _short(arch, top.index[0]), f"{top.iloc[0]}/{len(s)}", rounds,
                f"{_f(p['mean'])} ({_f(p['std'])})", f"{_f(a['mean'])} ({_f(a['std'])})",
                f"{_f(p.log_loss, 4)} / {_f(a.log_loss, 4)}", f"{_f(p.auroc)} / {_f(a.auroc)}",
                f"{p.slope:.2f} / {a.slope:.2f}"]) + " \\\\")
    head = ("Model & Most frequent configuration & Fits & GB rounds & Gap, primary & Gap, dyn. & "
            "Held-out LL & Held-out AUROC & Held-out slope")
    _write("tableS8_a3_selection", _wrap(body, "lllrrrrrr", head))


# ---------------------------------------------------------------- Table S9: contrasts
def _contrast_rows(run: Path, mimic: bool, suffix: str = "") -> pd.DataFrame:
    c = pd.read_csv(run / f"layer2_contrasts{suffix}.csv")
    if mimic:
        return holm_eight(c).rename(columns={"p_holm8": "p_holm", "supported8": "supported"})
    return c[["contrast", "era", "estimate", "ci_low", "ci_high", "p_holm", "supported"]]


def table_contrasts() -> None:
    body = []
    for key in [k for k in KEYS if _done(k)]:
        mimic = key.startswith("MIMIC")
        pr = _contrast_rows(RUNS[key]["primary"], mimic).set_index(["contrast", "era"])
        a3 = _contrast_rows(RUNS[key]["A3"], mimic).set_index(["contrast", "era"])
        pl = _contrast_rows(RUNS[key]["A3"], mimic, "_platt").set_index(["contrast", "era"])
        t2 = _t2_bounds(key)
        body.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{LAB[key]}}}}} \\\\")
        for idx in sorted(a3.index, key=lambda t: (t[0][2:], t[0][0], t[1])):
            r, p, q = a3.loc[idx], pr.loc[idx], pl.loc[idx]
            body.append(" & ".join([
                idx[0].replace("-", "--"), _era(idx[1]), f"{_f(p.estimate)} ({p.p_holm:.3f})",
                _f(r.estimate), f"{_f(r.ci_low)} to {_f(r.ci_high)}", t2.get(idx, "--"),
                f"{r.p_holm:.3f}",
                "Yes" if r.supported else "No",
                f"{_f(q.estimate)} ({q.p_holm:.3f}){'$^*$' if q.supported else ''}"]) + " \\\\")
    head = ("Contrast & Era & Primary (Holm $p$) & Dyn.-constrained & T1 95\\% & T2 95\\% & "
            "Holm $p$ & Supported & + Platt (Holm $p$)")
    _write("tableS9_a3_contrasts", _wrap(body, "llrrrrrlr", head))


def _t2_bounds(key: str) -> dict[tuple[str, str], str]:
    """Expected-contrast (T2) 95% intervals of the dynamics-constrained run, MIMIC only."""
    path = R2 / f"bounds_a3_{key}.csv"
    if not path.exists():
        return {}
    b = pd.read_csv(path)
    return {(f"{r.estimand}:{r.pair}", r.era): f"{_f(r.t2a_lo95_all)} to {_f(r.t2a_hi95_all)}"
            for r in b.itertuples() if r.pair in ("RF-GB", "RF-LR")}


NB_THRESHOLDS = (0.05, 0.10, 0.20, 0.30)


def table_net_benefit() -> None:
    """Table S13: mean net benefit over the 25 fits; MIMIC-IV eras side by side, eICU 2015."""
    body = []
    ths = list(NB_THRESHOLDS)
    for key in KEYS:
        path = R2 / f"net_benefit_{key}.csv"
        if not path.exists():
            continue
        d = pd.read_csv(path)
        d["t"] = d.threshold.round(2)
        d = d[d.t.isin(ths)]
        sets = (["2017 - 2019", "2020 - 2022"] if key.startswith("MIMIC") else ["2015"])
        d = d[d.set.astype(str).isin(sets)]
        body.append(f"\\multicolumn{{10}}{{l}}{{\\textit{{{LAB[key]}}}}} \\\\")

        def cells(x: pd.DataFrame, col: str) -> list[str]:
            out = []
            for st in sets + [None] * (2 - len(sets)):
                if st is None:
                    out += ["--"] * len(ths)
                    continue
                y = x[x.set.astype(str) == st].groupby("t")[col].first()
                out += [_f(y[t], 4) for t in ths]
            return out

        body.append(" & ".join(["Treat all", ""] + cells(d, "treat_all")) + " \\\\")
        for spec in [s for s in ("primary", "S15", "A3") if s in set(d.spec)]:
            for arch in ARCHS:
                x = d[(d.spec == spec) & (d.arch == arch)]
                body.append(" & ".join([SPEC_LAB[spec], arch] + cells(x, "net_benefit")) + " \\\\")
    thr = " & ".join(f"{t:.2f}" for t in ths)
    head = ("& & \\multicolumn{4}{c}{2017--2019 (eICU: 2015)} & \\multicolumn{4}{c}{2020--2022} \\\\\n"
            "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\n"
            f"Specification & Model & {thr} & {thr}")
    _write("tableS13_net_benefit", _wrap(body, "llrrrrrrrr", head, "scriptsize"))


# ---------------------------------------------------------------- Tables S10-S12
def _ci(r: pd.Series) -> str:
    return f"{_f(r['mean'])} [{_f(r.p2_5)}, {_f(r.p97_5)}]"


METRICS = (("auroc", "$\\Delta$AUROC"), ("log_loss", "$\\Delta$LL"), ("citl", "$\\Delta$CITL"),
           ("slope", "$\\Delta$slope"))


def _shift_table(name: str, stem: str, specs: tuple[str, ...]) -> None:
    body = []
    for key in KEYS:
        path = R2 / f"{stem}_{key}.csv"
        if not path.exists():
            logger.warning("%s missing; left out", path.name)
            continue
        d = pd.read_csv(path)
        d = d[d.set.astype(str) == str(LATE[key])].set_index(["spec", "arch", "metric"])
        body.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{LAB[key]}, {_era(LATE[key])}}}}} \\\\")
        for spec in [s for s in specs if s in d.index.get_level_values(0)]:
            for arch in ARCHS:
                cells = [_ci(d.loc[(spec, arch, m)]) for m, _ in METRICS]
                body.append(" & ".join([SPEC_LAB[spec], arch, *cells]) + " \\\\")
    head = "Specification & Model & " + " & ".join(h for _, h in METRICS)
    _write(name, _wrap(body, "llrrrr", head, "scriptsize"))


def table_prediction() -> None:
    body = []
    for key in KEYS:
        path = R2 / f"a32_prediction_share_{key}.csv"
        if not path.exists():
            continue
        d = pd.read_csv(path)
        d = d[d.set == "heldout"].set_index(["spec", "arch"])
        body.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{LAB[key]}}}}} \\\\")
        for spec in [s for s in ("primary", "S15", "A3") if s in d.index.get_level_values(0)]:
            for arch in ARCHS:
                r = d.loc[(spec, arch)]
                body.append(" & ".join([
                    SPEC_LAB[spec], arch, f"{100 * r['share_ge_0.5']:.2f}", f"{r.p99:.3f}",
                    f"{r['max']:.3f}", f"{100 * r.top10_observed:.1f}",
                    f"{100 * r.top10_predicted:.1f}"]) + " \\\\")
    head = ("Specification & Model & $\\geq$0.5 (\\%) & 99th pct. & Maximum & "
            "Top 10\\% observed (\\%) & Top 10\\% predicted (\\%)")
    _write("tableS12_prediction", _wrap(body, "llrrrrr", head))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fig_capacity()
    table_selection()
    table_contrasts()
    _shift_table("tableS10_degradation", "a32_degradation", ("primary", "S15", "A3"))
    _shift_table("tableS11_paired", "a32_degradation_diff",
                 ("S15-primary", "A3-primary", "A3+Platt-primary"))
    table_prediction()
    table_net_benefit()


if __name__ == "__main__":
    main()
