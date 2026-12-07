"""Analysis task: a cohort design, a predictor set, and an outcome (pre-registration Sections 4-5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd

from .config import ERAS, FEATURES
from .design import Design, assign_era, landmark_24h, one_per_patient

FeatureSet = Literal["F1", "F2", "F1+"]  # F1+ = S7: F1 plus first vitals/labs, no SOFA/landmark


@dataclass(frozen=True)
class Task:
    """Development-era rows, temporal test eras, predictors, and outcome."""

    name: str
    cols: tuple[str, ...]
    y_col: str
    dev: pd.DataFrame
    eras: dict[str, pd.DataFrame]

    @property
    def y_dev(self) -> np.ndarray:
        return self.dev[self.y_col].to_numpy().astype(int)

    @property
    def groups_dev(self) -> np.ndarray:
        return self.dev["subject_id"].to_numpy()

    def era_y(self, era: str) -> np.ndarray:
        return self.eras[era][self.y_col].to_numpy().astype(int)

    def era_groups(self, era: str) -> np.ndarray:
        return self.eras[era]["subject_id"].to_numpy()


def build_task(
    frame: pd.DataFrame,
    design: Design = "CAL",
    featureset: FeatureSet = "F1",
    outcome: str = "hospital_expire_flag",
    one_per: bool = False,
    exclude_covid_era: Optional[str] = None,
    extra_cols: tuple[str, ...] = (),
    drop_cols: tuple[str, ...] = (),
    name: Optional[str] = None,
) -> Task:
    """Assemble a task. F2 applies the 24-hour landmark; ``one_per`` keeps one admission/patient."""
    df = assign_era(frame, design)
    cols = {"F1": FEATURES.f1, "F2": FEATURES.f2,
            "F1+": FEATURES.f1 + tuple(c for c in FEATURES.f2_extra if c != "sofa_day1")}[featureset]
    if featureset == "F2":
        df = landmark_24h(df)
    if exclude_covid_era is not None:  # S11: drop coded COVID-19 admissions from one era
        df = df[~((df["era"] == exclude_covid_era) & (df["covid_u071"] == 1))]
    if one_per:
        df = one_per_patient(df)
    cols = tuple(c for c in cols + tuple(extra_cols) if c not in drop_cols)
    missing = [c for c in cols + (outcome,) if c not in df.columns]
    if missing:
        raise KeyError(f"Columns missing from frame: {missing}")
    dev = df[df["era"] == ERAS.train].reset_index(drop=True)
    eras = {e: df[df["era"] == e].reset_index(drop=True) for e in ERAS.tests}
    label = name or f"{design}_{featureset}_{outcome}{'_1pp' if one_per else ''}"
    return Task(label, cols, outcome, dev, eras)
