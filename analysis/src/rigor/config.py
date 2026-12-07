"""Frozen configuration for the pre-registered revised analysis (v2).

Every value here is fixed by ``Bioengineering/plan/revised-analysis-plan-v2.md``.
Changing a value is a protocol deviation and must be logged in Section 13 of that plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ANALYSIS_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ANALYSIS_ROOT / "outputs" / "rigor"
PLAN_PATH = ANALYSIS_ROOT.parent / "Bioengineering" / "plan" / "revised-analysis-plan-v2.md"
CACHE_ROOT = ANALYSIS_ROOT / "outputs" / "rigor_cache"

ARCHS: tuple[str, ...] = ("RF", "LR", "GB")
EXTENSION_ARCHS: tuple[str, ...] = ("XGB",)


@dataclass(frozen=True)
class EraSpec:
    """MIMIC-IV anchor-year-group eras."""

    train: str = "2014 - 2016"
    retrospective: tuple[str, ...] = ("2008 - 2010", "2011 - 2013")
    prospective: tuple[str, ...] = ("2017 - 2019", "2020 - 2022")

    @property
    def tests(self) -> tuple[str, ...]:
        return self.retrospective + self.prospective


@dataclass(frozen=True)
class SplitSpec:
    """Layer-1 (fixed split) and Layer-2 (repeated nested CV) design."""

    n_folds_layer1: int = 20
    n_train_folds: int = 14
    n_val_folds: int = 3
    n_test_folds: int = 3
    outer_folds: int = 5
    outer_repeats: int = 5
    inner_folds: int = 3
    seed: int = 42
    algo_seeds: tuple[int, ...] = (42, 43, 44, 45, 46)


@dataclass(frozen=True)
class BootSpec:
    """Bootstrap settings (grouped by patient)."""

    per_fit: int = 200
    layer1: int = 1000
    alpha: float = 0.05
    seed: int = 20261020


@dataclass(frozen=True)
class FeatureSpec:
    """Predictor sets F1 (admission) and F2 (24-h landmark)."""

    lookback_days: int = 365
    f1: tuple[str, ...] = (
        "age", "gender_male", "is_emergency", "n_prior_adm", "charlson_prior",
    )
    f2_extra: tuple[str, ...] = (
        "hr_first", "sbp_first", "rr_first", "spo2_first",
        "creatinine_first", "wbc_first", "sofa_day1",
    )
    count_cols: tuple[str, ...] = ("n_prior_adm", "charlson_prior", "n_dx_60", "n_dx_1440")
    clip_ranges: dict[str, tuple[float, float]] = field(default_factory=lambda: {
        "hr_first": (20.0, 300.0),
        "sbp_first": (40.0, 280.0),
        "rr_first": (4.0, 60.0),
        "spo2_first": (50.0, 100.0),
        "creatinine_first": (0.1, 20.0),
        "wbc_first": (0.1, 100.0),
    })

    @property
    def f2(self) -> tuple[str, ...]:
        return self.f1 + self.f2_extra


def model_grids() -> dict[str, list[dict[str, Any]]]:
    """Pre-registered hyperparameter grids (Section 6.3)."""
    rf = [
        {"n_estimators": 500, "max_depth": d, "min_samples_leaf": leaf, "max_features": mf}
        for d in (5, 10, None) for leaf in (20, 100) for mf in ("sqrt", 1.0)
    ]
    gb = [
        {"learning_rate": lr, "max_depth": d, "subsample": ss}
        for lr in (0.05, 0.1) for d in (2, 3, 5) for ss in (0.8, 1.0)
    ]
    lr_grid = [{"C": c} for c in (0.01, 0.1, 1.0, 10.0, 100.0)]
    return {"RF": rf, "GB": gb, "LR": lr_grid, "XGB": [dict(g) for g in gb]}


# Original (v1) a-priori hyperparameters, retained as sensitivity S4.
V1_PARAMS: dict[str, dict[str, Any]] = {
    "RF": {"n_estimators": 100, "max_depth": 5, "min_samples_leaf": 100, "max_features": "sqrt"},
    "LR": {"C": 1.0},
    "GB": {"learning_rate": 0.1, "max_depth": 3, "subsample": 1.0, "n_estimators": 100},
    "XGB": {"learning_rate": 0.1, "max_depth": 3, "subsample": 1.0, "n_estimators": 100},
}

GB_MAX_ROUNDS = 1000
ERAS = EraSpec()
SPLITS = SplitSpec()
BOOT = BootSpec()
FEATURES = FeatureSpec()


@dataclass(frozen=True)
class AnchorSpec:
    """Externally anchored margins for Addendum A1 (plan Section 13, row A1).

    None of these values derives from the observed RF-GB contrasts. Risk margins are in
    probability units (0.01 = 1 percentage point); the CITL margins are in logits.
    """

    v1_absolute_gap: float = 0.19
    risk_margins: tuple[float, ...] = (0.005, 0.01, 0.02)
    primary_risk_margin: float = 0.01
    citl_margin: float = 0.05
    citl_margin_sensitivity: float = 0.10
    equivalence_level: float = 0.90
    spike_deltas: tuple[float, ...] = (0.0, 0.10, 0.19)
    pairs: tuple[tuple[str, str], ...] = (("RF", "GB"), ("RF", "LR"), ("GB", "LR"))


ANCHORS = AnchorSpec()
