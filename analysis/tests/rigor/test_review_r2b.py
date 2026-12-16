"""A3.2 descriptive summaries: degradation is era minus held-out per fit; paired differences
are fit-matched."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rigor.review_r2b import DEGRADATION_METRICS, degradation, paired_difference, set_metrics


def _per_fit(spec: str, shift: float) -> pd.DataFrame:
    rows = []
    for k in range(3):
        for s, base in (("heldout", 0.0), ("2017 - 2019", 1.0), ("2020 - 2022", 1.0)):
            rows.append({"spec": spec, "repeat": 0, "fold": k, "arch": "RF", "set": s,
                         **{m: base + shift + k for m in DEGRADATION_METRICS}})
    return pd.DataFrame(rows)


def test_degradation_and_paired_difference() -> None:
    pf = pd.concat([_per_fit("primary", 0.0), _per_fit("A3", 0.5)])
    d = degradation(pf)
    assert (d[list(DEGRADATION_METRICS)] == 1.0).all().all()
    diff = paired_difference(d, "A3")
    assert diff["mean"].abs().max() == pytest.approx(0.0)


def test_set_metrics_threshold_and_accuracy() -> None:
    y = np.array([0, 0, 0, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4])
    m = set_metrics(y, p, threshold=0.25)
    assert m["accuracy"] == pytest.approx(0.75)  # nothing >= 0.5
    assert m["balanced_accuracy"] == pytest.approx((1.0 + 2 / 3) / 2)
    assert m["auroc"] == pytest.approx(1.0)


def test_prediction_share_top_decile_uses_each_fit_and_set() -> None:
    from rigor.layer1 import SetData
    from rigor.layer2 import FitPreds
    from rigor.review_r2b import prediction_share

    p = np.linspace(0.0, 0.9, 100)
    y_held = (np.arange(100) >= 95).astype(int)      # half of the top decile are events
    y_era = (np.arange(100) >= 90).astype(int)       # the whole top decile are events
    fit = FitPreds(repeat=0, fold=0, tuned={}, preds={"RF": {"heldout": p, "era": p}},
                   y={"train": y_held, "heldout": y_held}, groups={})
    out = prediction_share([fit], {"era": SetData(y=y_era, groups=np.arange(100))}, "A3")
    held = out[out.set == "heldout"].iloc[0]
    era = out[out.set == "era"].iloc[0]
    assert held.top10_observed == pytest.approx(0.5)
    assert era.top10_observed == pytest.approx(1.0)
    assert held.top10_predicted == pytest.approx(p[90:].mean())
    assert held["max"] == pytest.approx(0.9)


def test_net_benefit_table_matches_definition() -> None:
    from rigor.layer1 import SetData
    from rigor.layer2 import FitPreds
    from rigor.review_r2b import net_benefit_table

    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.array([0.6, 0.1, 0.6, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    fit = FitPreds(repeat=0, fold=0, tuned={}, preds={"RF": {"heldout": p, "era": p}},
                   y={"train": y, "heldout": y}, groups={})
    out = net_benefit_table([fit], {"era": SetData(y=y, groups=np.arange(10))}, "A3", (0.5,))
    row = out[(out.set == "heldout")].iloc[0]
    assert row.net_benefit == pytest.approx(1 / 10 - 1 / 10 * 1.0)     # tp 1, fp 1 at t = 0.5
    assert row.treat_all == pytest.approx(0.2 - 0.8 * 1.0)
    assert len(out) == 2
