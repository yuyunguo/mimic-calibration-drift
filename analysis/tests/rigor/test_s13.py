"""S13 comparison logic: a conclusion is 'changed' when any status flips (protocol L1 readout)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rigor.s13 import cell_status, compare_to_primary, layer1_cells


def _draws(mu: float, sd: float = 0.01) -> dict[tuple[str, str], np.ndarray]:
    r = np.random.default_rng(0)
    return {("A:RF-GB", "E"): r.normal(mu, sd, 4000), ("D:RF-GB", "E"): r.normal(0, sd, 4000)}


def test_status_flags() -> None:
    st = cell_status("slope", "A:RF-GB", np.random.default_rng(1).normal(0.05, 0.01, 4000))
    assert st["v1_excluded"] and st["sign_excluded"] and st["citl_pass"] is None
    st = cell_status("citl", "A:RF-GB", np.random.default_rng(1).normal(0.0, 0.01, 4000))
    assert st["citl_pass"] and not st["sign_excluded"]


def test_compare_flags_only_flipped_cells() -> None:
    prim = layer1_cells("slope", _draws(0.05))
    same = layer1_cells("slope", _draws(0.05))
    flip = layer1_cells("slope", _draws(0.30))       # 95% upper bound now above 0.19
    assert not compare_to_primary(prim, same).changed.any()
    ch = compare_to_primary(prim, flip)
    assert ch.set_index("contrast").changed["A:RF-GB"] and not ch.set_index("contrast").changed["D:RF-GB"]
    assert isinstance(ch, pd.DataFrame)


def test_fixed_grids_pin_selected_config_and_boosting_rounds() -> None:
    from rigor.s13 import fixed_grids
    from rigor.tuning import Tuned

    tuned = {"RF": Tuned("RF", {"max_depth": 10}, None, 0.26),
             "GB": Tuned("GB", {"learning_rate": 0.1, "max_depth": 3}, 76, 0.27)}
    g = fixed_grids(tuned)
    assert g["RF"] == [{"max_depth": 10}]
    assert g["GB"] == [{"learning_rate": 0.1, "max_depth": 3, "n_estimators": 76}]
