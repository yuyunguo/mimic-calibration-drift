"""Addendum A3 (peer-review round 2): generalization-gap summaries and the A3 decision rule.

All functions read stored outputs (Layer-2 fit metrics, contrast tables, bound tables); nothing
here refits a model.
"""

from __future__ import annotations

import logging
from typing import Mapping

import pandas as pd

from .bootstrap import holm
from .config import ANCHORS, BOOT, ERAS
from .stable import A3

logger = logging.getLogger(__name__)

PRIMARY_PAIRS: tuple[str, ...] = ("RF-GB", "RF-LR")


def fit_gaps(fit_metrics: pd.DataFrame, label: str) -> pd.DataFrame:
    """Per outer fit and architecture: training and held-out log-loss, their gap, held-out AUROC
    and balanced view of the base rate (held-out prevalence)."""
    m = fit_metrics[fit_metrics["set"].isin(["train", "heldout"])]
    wide = m.pivot_table(index=["repeat", "fold", "arch"], columns="set",
                         values=["log_loss", "auroc", "accuracy", "prevalence"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    out = wide.reset_index()
    out["gap"] = out["log_loss_heldout"] - out["log_loss_train"]
    out.insert(0, "spec", label)
    return out


def gap_summary(gaps: pd.DataFrame) -> pd.DataFrame:
    """Mean, SD, min and max of the train-held-out gap over fits, with held-out log-loss and AUROC,
    and whether the A3 manipulation-check threshold is met by the mean gap."""
    g = gaps.groupby(["spec", "arch"])
    out = g.agg(gap_mean=("gap", "mean"), gap_sd=("gap", "std"), gap_min=("gap", "min"),
                gap_max=("gap", "max"), heldout_log_loss=("log_loss_heldout", "mean"),
                train_log_loss=("log_loss_train", "mean"), heldout_auroc=("auroc_heldout", "mean"),
                train_auroc=("auroc_train", "mean"), n_fits=("gap", "size")).reset_index()
    out["meets_a3_gap"] = out["gap_mean"] <= A3.max_gap
    return out


def holm_eight(contrasts: pd.DataFrame) -> pd.DataFrame:
    """The eight primary slope contrasts (RF-GB, RF-LR; A, D; prospective eras) with Holm within
    the eight, as registered for A2 and A3."""
    names = [f"{e}:{p}" for p in PRIMARY_PAIRS for e in ("A", "D")]
    sub = contrasts[contrasts["contrast"].isin(names) & contrasts["era"].isin(ERAS.prospective)]
    sub = sub.copy().reset_index(drop=True)
    if len(sub) != 8:
        raise ValueError(f"expected 8 primary contrasts, found {len(sub)}")
    adj = holm(sub["p"].to_list(), BOOT.alpha)
    sub["p_holm8"] = [a["p_holm"] for a in adj]
    sub["supported8"] = [a["reject"] for a in adj]
    return sub[["contrast", "era", "estimate", "ci_low", "ci_high", "p", "p_holm8", "supported8"]]


def exclusion_verdicts(bounds: pd.DataFrame, gap: float = ANCHORS.v1_absolute_gap) -> pd.DataFrame:
    """Whether a 0.19 A:RF-GB slope gap is excluded by the 95% T1 and T2a intervals (``excludes``)."""
    b = bounds[(bounds["pair"] == "RF-GB") & (bounds["estimand"] == "A")]
    rows = []
    for _, r in b.iterrows():
        for kind in ("t1", "t2a"):
            lo, hi = r[f"{kind}_lo95_all"], r[f"{kind}_hi95_all"]
            rows.append({"era": r["era"], "interval": kind.upper(), "lo95": lo, "hi95": hi,
                         "excludes": bool(hi < gap and lo > -gap)})
    return pd.DataFrame(rows)


def decision_rule(primary: Mapping[str, pd.DataFrame], a3: Mapping[str, pd.DataFrame]
                  ) -> pd.DataFrame:
    """Compare A3 with the primary analysis under the registered rule.

    ``primary`` and ``a3`` map 'contrasts' (layer2_contrasts.csv) and 'bounds' (bound table) to
    frames for one feature set. Returns one row per compared item with both statuses and
    ``changed``."""
    p8, a8 = holm_eight(primary["contrasts"]), holm_eight(a3["contrasts"])
    m = p8.merge(a8, on=["contrast", "era"], suffixes=("_primary", "_a3"))
    rows = [{"item": f"{r.contrast} {r.era}", "kind": "Holm support",
             "primary": f"{r.estimate_primary:+.3f} (p_holm={r.p_holm8_primary:.3f})",
             "a3": f"{r.estimate_a3:+.3f} (p_holm={r.p_holm8_a3:.3f})",
             "changed": bool(r.supported8_primary != r.supported8_a3)} for r in m.itertuples()]
    pv, av = exclusion_verdicts(primary["bounds"]), exclusion_verdicts(a3["bounds"])
    v = pv.merge(av, on=["era", "interval"], suffixes=("_primary", "_a3"))
    for r in v.itertuples():
        rows.append({"item": f"A:RF-GB {r.era} {r.interval}", "kind": "0.19 exclusion",
                     "primary": f"[{r.lo95_primary:+.3f}, {r.hi95_primary:+.3f}]",
                     "a3": f"[{r.lo95_a3:+.3f}, {r.hi95_a3:+.3f}]",
                     "changed": bool(r.excludes_primary != r.excludes_a3)})
    return pd.DataFrame(rows)


def selection_summary(selected: pd.DataFrame) -> pd.DataFrame:
    """Selected configurations over the 25 outer fits: counts per configuration and GB rounds."""
    s = selected.copy()
    s["config"] = s["params"].astype(str)
    out = s.groupby(["arch", "config"]).agg(n_fits=("fold", "size"),
                                            rounds_mean=("rounds", "mean"),
                                            rounds_min=("rounds", "min"),
                                            rounds_max=("rounds", "max")).reset_index()
    return out.sort_values(["arch", "n_fits"], ascending=[True, False])


__all__ = ["decision_rule", "exclusion_verdicts", "fit_gaps", "gap_summary", "holm_eight",
           "selection_summary"]
