"""Generalization-gap table: train, validation, held-out and era metrics per architecture."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import ARCHS, OUTPUT_ROOT
from .governance import assert_code_clean, write_manifest

METRICS: tuple[str, ...] = ("auroc", "brier", "log_loss", "slope", "citl")
SET_ORDER: tuple[str, ...] = ("train", "val", "heldout", "internal_test", "2008 - 2010",
                              "2011 - 2013", "2017 - 2019", "2020 - 2022")
_COLS = [f"{m}_{s}" for m in METRICS for s in ("mean", "std")]


def gap_table(featureset: str, fit_metrics: pd.DataFrame, layer1: pd.DataFrame) -> pd.DataFrame:
    """Layer 2 mean and SD over fits, plus the Layer 1 single fit (SD missing), one row per
    architecture and evaluation set, ordered train to latest era."""
    g = fit_metrics.groupby(["arch", "set"])
    l2 = g[list(METRICS)].agg(["mean", "std"])
    l2.columns = [f"{m}_{s}" for m, s in l2.columns]
    l2 = l2.join(g.size().rename("n_fits")).reset_index().assign(layer="2 (nested fits)")
    l1 = layer1[layer1.arch.isin(ARCHS)].copy()
    for m in METRICS:
        l1[f"{m}_mean"], l1[f"{m}_std"] = l1[m], float("nan")
    l1 = l1.assign(n_fits=1, layer="1 (single fit)")
    t = pd.concat([l2, l1[["arch", "set", *_COLS, "n_fits", "layer"]]], ignore_index=True)
    t["_o"] = t["set"].map({s: i for i, s in enumerate(SET_ORDER)})
    t = t.sort_values(["layer", "arch", "_o"]).drop(columns="_o")
    t.insert(0, "featureset", featureset)
    return t[["featureset", "layer", "arch", "set", *_COLS, "n_fits"]].reset_index(drop=True)


GAP_NOTE = ("Standard deviations are over the 25 nested fits. For the fixed era and internal-test sets "
            "they reflect fit-to-fit variation only, not test-sample (sampling) uncertainty. Training "
            "slope and CITL are in-sample and not reported.")


def manifest_inputs(root: Path) -> dict[str, Path]:
    """Input files of the gap tables, named ``<feature set>/<file>``."""
    return {f"{fs}/{name}": root / f"CAL_{fs}_hospital_expire_flag" / name
            for fs in ("F1", "F2") for name in ("layer2_fit_metrics.csv", "layer1_metrics.csv")}


def write_gap_tables(root: Path = OUTPUT_ROOT, out_dir: Path | None = None) -> pd.DataFrame:
    """Build the F1 and F2 tables from the primary runs and write them with a manifest."""
    assert_code_clean()
    out_dir = out_dir or root / "tables"
    inputs = manifest_inputs(root)
    frames = [gap_table(fs, pd.read_csv(inputs[f"{fs}/layer2_fit_metrics.csv"]),
                        pd.read_csv(inputs[f"{fs}/layer1_metrics.csv"])) for fs in ("F1", "F2")]
    table = pd.concat(frames, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "generalization_gap.csv", index=False)
    write_manifest(out_dir, "generalization_gap_manifest.json", inputs=inputs, note=GAP_NOTE)
    return table
