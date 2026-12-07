"""eICU-specific analyses (Section 10): APACHE IVa benchmark and hospital heterogeneity."""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd

from .bootstrap import GroupResampler
from .layer1 import Layer1Result, SetData
from .meta import random_effects
from .metrics import calibration_slope, full_metrics, slope_with_se
from .splits import DevSplit
from .task import Task

logger = logging.getLogger(__name__)


def apache_benchmark(task: Task, split: DevSplit, l1: Layer1Result, era: str = "2015") -> pd.DataFrame:
    """APACHE IVa vs the ML models on the admissions where APACHE IVa is available."""
    rows = []
    frames = {"internal_test": task.dev.iloc[split.test].reset_index(drop=True),
              era: task.eras[era]}
    for name, df in frames.items():
        ok = df["apache_iva"].notna().to_numpy()
        y = df[task.y_col].to_numpy().astype(int)[ok]
        cands = {"APACHE_IVa": df["apache_iva"].to_numpy()[ok]}
        cands.update({a: l1.preds[a][name][ok] for a in l1.preds})
        for arch, p in cands.items():
            rows.append({"arch": arch, "set": name, "coverage": float(ok.mean()),
                         **full_metrics(y, np.clip(p, 1e-6, 1 - 1e-6))})
    return pd.DataFrame(rows)


def hospital_slopes(
    task: Task, l1: Layer1Result, archs: Sequence[str], era: str = "2015",
    min_n: int = 100, min_deaths: int = 20, n_boot: int = 200, seed: int = 1,
) -> pd.DataFrame:
    """Per-hospital slopes (+ model-based SE) and bootstrap variance of RF-GB slope differences."""
    df = task.eras[era].reset_index(drop=True)
    y = df[task.y_col].to_numpy().astype(int)
    rng = np.random.default_rng(seed)
    rows = []
    for hid, idx in df.groupby("hospitalid").indices.items():
        if len(idx) < min_n or y[idx].sum() < min_deaths:
            continue
        rec = {"hospitalid": hid, "n": len(idx), "deaths": int(y[idx].sum())}
        for a in archs:
            b, se = slope_with_se(y[idx], l1.preds[a][era][idx])
            rec[f"slope_{a}"], rec[f"se_{a}"] = b, se
        if {"RF", "GB"} <= set(archs):
            rs = GroupResampler(df["subject_id"].to_numpy()[idx])
            d = []
            for _ in range(n_boot):
                j = idx[rs.draw(rng)]
                d.append(calibration_slope(y[j], l1.preds["RF"][era][j])
                         - calibration_slope(y[j], l1.preds["GB"][era][j]))
            rec["diff_RF_GB"] = rec["slope_RF"] - rec["slope_GB"]
            rec["diff_var"] = float(np.var(d, ddof=1))
        rows.append(rec)
    return pd.DataFrame(rows)


def hospital_meta(hs: pd.DataFrame, archs: Sequence[str]) -> pd.DataFrame:
    """Random-effects pooling of per-hospital slopes (and the RF-GB difference)."""
    out = []
    for a in archs:
        r = random_effects(hs[f"slope_{a}"], hs[f"se_{a}"] ** 2)
        out.append({"quantity": f"slope_{a}", **r.__dict__})
    if "diff_RF_GB" in hs:
        r = random_effects(hs["diff_RF_GB"], hs["diff_var"])
        out.append({"quantity": "diff_RF_GB", **r.__dict__})
    return pd.DataFrame(out)


def sets_with_hospital_groups(task: Task, l1: Layer1Result, era: str = "2015") -> dict[str, SetData]:
    """Replace patient ids by hospital ids for the hospital-clustered bootstrap sensitivity."""
    out = dict(l1.sets)
    out[era] = SetData(l1.sets[era].y, task.eras[era]["hospitalid"].to_numpy())
    return out
