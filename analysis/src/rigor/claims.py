"""Claim compiler: permits only the wording the evidence supports (Addendum A1).

Verbs in order of precedence: supported_difference, equivalent_within, v1_effect_excluded,
within_refit_noise, bounded_by. The text contains "equivalent" only for equivalent_within.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from .config import ANCHORS
from .equivalence import pass_col

HEADLINE: dict[tuple[str, str], float] = {
    ("slope", "risk"): ANCHORS.primary_risk_margin,
    ("citl", "logit"): ANCHORS.citl_margin,
}
UNIT = {"risk": "predicted risk (probability)", "logit": "logit"}


def _within_noise(
    contrast: str, placebo: Optional[pd.DataFrame], layer1: Optional[pd.DataFrame]
) -> bool:
    """True if every Layer-1 RF-GB estimate lies inside the placebo contrast range."""
    if placebo is None or layer1 is None or not contrast.endswith("RF-GB"):
        return False
    rows = layer1[layer1["contrast"] == contrast]
    if rows.empty:
        return False
    for _, r in rows.iterrows():
        ref = placebo[(placebo["featureset"] == r["featureset"])
                      & (placebo["estimand"] == contrast[0]) & (placebo["era"] == r["era"])]
        if ref.empty or abs(float(r["estimate"])) > float(ref["estimate"].abs().max()):
            return False
    return True


def _text(verb: str, contrast: str, scale: str, margin: float, m_worst: float, n: int,
          ci_high_max: float) -> str:
    unit = UNIT[scale]
    return {
        "supported_difference": f"{contrast}: difference supported after Holm correction in at "
                                f"least one cell",
        "equivalent_within": f"{contrast}: equivalent within +/-{margin:g} {unit} (90% interval) "
                             f"in all {n} cells",
        "v1_effect_excluded": f"{contrast}: a v1-sized absolute gap ({ANCHORS.v1_absolute_gap}) is "
                              f"excluded; largest 95% upper bound {ci_high_max:.3f}",
        "within_refit_noise": f"{contrast}: estimate lies inside the range of Layer-1 refit-noise "
                              f"contrasts",
        "bounded_by": f"{contrast}: difference bounded by {m_worst:.3f} {unit} at the 90% level "
                      f"in the worst cell",
    }[verb]


def compile_claims(
    eq: pd.DataFrame, contrasts: pd.DataFrame, placebo: Optional[pd.DataFrame] = None,
    layer1: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """One row per (metric, contrast) aggregated over eras and feature sets.

    ``eq`` holds equivalence rows (featureset, metric, scale, contrast, era, m_star, pass_*);
    ``contrasts`` the pre-registered contrast table (contrast, ci_high, supported);
    ``placebo`` Layer-1 placebo contrasts (featureset, estimand, era, estimate) and ``layer1``
    the observed Layer-1 contrasts (featureset, contrast, era, estimate).
    """
    keep = [(m, s) in HEADLINE for m, s in zip(eq["metric"], eq["scale"])]
    head = eq[keep]
    has_c = "contrast" in contrasts.columns
    out: list[dict[str, object]] = []
    for (metric, contrast), g in head.groupby(["metric", "contrast"], sort=False):
        scale = str(g["scale"].iloc[0])
        margin = HEADLINE[(str(metric), scale)]
        c = contrasts[contrasts["contrast"] == contrast] if (has_c and metric == "slope") \
            else pd.DataFrame()
        holds: list[str] = []
        if len(c) and bool(c["supported"].any()):
            holds.append("supported_difference")
        if bool(g[pass_col(margin)].all()):
            holds.append("equivalent_within")
        ci_max = float(c["ci_high"].max()) if len(c) else float("nan")
        if contrast == "A:RF-GB" and len(c) and bool((c["ci_high"] < ANCHORS.v1_absolute_gap).all()):
            holds.append("v1_effect_excluded")
        if _within_noise(str(contrast), placebo, layer1):
            holds.append("within_refit_noise")
        holds.append("bounded_by")
        verb = holds[0]
        out.append({"metric": metric, "contrast": contrast, "estimand": str(contrast)[0],
                    "verb": verb, "holds": ",".join(holds),
                    "text": _text(verb, str(contrast), scale, margin, float(g["m_star"].max()),
                                  len(g), ci_max)})
    return pd.DataFrame(out)
