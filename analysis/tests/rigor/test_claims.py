"""The claim compiler allows only wording the evidence supports."""

from __future__ import annotations

import pandas as pd

from rigor.claims import compile_claims
from rigor.equivalence import pass_col

P_RISK, P_CITL = pass_col(0.01), pass_col(0.05)


def _eq(metric: str, scale: str, contrast: str, m_stars: list[float], margin: float) -> pd.DataFrame:
    rows = []
    for i, m in enumerate(m_stars):
        rows.append({"featureset": "F1" if i < 2 else "F2", "metric": metric, "scale": scale,
                     "contrast": contrast, "era": f"E{i % 2}", "m_star": m,
                     pass_col(0.01): m <= margin if scale == "risk" else False,
                     pass_col(0.05): m <= margin if scale == "logit" else False})
    return pd.DataFrame(rows)


def _contr(contrast: str, ci_high: list[float], supported: list[bool]) -> pd.DataFrame:
    return pd.DataFrame({"featureset": ["F1", "F1", "F2", "F2"][: len(ci_high)],
                         "contrast": contrast, "era": ["E0", "E1", "E0", "E1"][: len(ci_high)],
                         "estimand": contrast[0], "ci_low": -0.1, "ci_high": ci_high,
                         "supported": supported})


def _verb(out: pd.DataFrame, metric: str, contrast: str) -> pd.Series:
    return out[(out.metric == metric) & (out.contrast == contrast)].iloc[0]


def test_supported_difference_wins() -> None:
    eq = _eq("slope", "risk", "A:RF-GB", [0.001] * 4, 0.01)
    c = _contr("A:RF-GB", [0.3] * 4, [False, True, False, False])
    r = _verb(compile_claims(eq, c), "slope", "A:RF-GB")
    assert r.verb == "supported_difference"
    assert "equivalent_within" in r.holds


def test_equivalent_within_when_all_cells_pass() -> None:
    eq = _eq("citl", "logit", "D:RF-GB", [0.02, 0.03, 0.01, 0.04], 0.05)
    r = _verb(compile_claims(eq, _contr("D:RF-GB", [0.3] * 4, [False] * 4)[0:0]), "citl", "D:RF-GB")
    assert r.verb == "equivalent_within" and "equivalent" in r.text


def test_one_failing_cell_blocks_and_reports_worst_bound() -> None:
    eq = _eq("citl", "logit", "D:RF-GB", [0.02, 0.03, 0.01, 0.09], 0.05)
    r = _verb(compile_claims(eq, _contr("D:RF-GB", [0.3] * 4, [False] * 4)[0:0]), "citl", "D:RF-GB")
    assert r.verb == "bounded_by" and "0.090" in r.text and "equivalent" not in r.text


def test_v1_effect_excluded_requires_every_cell_below_anchor() -> None:
    eq = _eq("slope", "risk", "A:RF-GB", [0.02] * 4, 0.01)
    ok = compile_claims(eq, _contr("A:RF-GB", [0.17, 0.12, 0.10, 0.15], [False] * 4))
    assert _verb(ok, "slope", "A:RF-GB").verb == "v1_effect_excluded"
    bad = compile_claims(eq, _contr("A:RF-GB", [0.17, 0.12, 0.10, 0.21], [False] * 4))
    assert _verb(bad, "slope", "A:RF-GB").verb == "bounded_by"


def test_within_refit_noise_uses_layer1_only() -> None:
    eq = _eq("slope", "risk", "D:RF-GB", [0.02] * 4, 0.01)
    c = _contr("D:RF-GB", [0.3] * 4, [False] * 4)
    placebo = pd.DataFrame({"featureset": ["F1", "F1", "F2", "F2"], "estimand": "D",
                            "era": ["E0", "E1", "E0", "E1"], "estimate": [0.05, -0.04, 0.03, -0.05]})
    near = pd.DataFrame({"featureset": ["F1", "F1", "F2", "F2"], "contrast": "D:RF-GB",
                         "era": ["E0", "E1", "E0", "E1"], "estimate": [0.01, -0.02, 0.0, 0.03]})
    far = near.assign(estimate=[0.2, -0.2, 0.2, 0.2])
    assert _verb(compile_claims(eq, c, placebo, near), "slope", "D:RF-GB").verb == "within_refit_noise"
    assert _verb(compile_claims(eq, c, placebo, far), "slope", "D:RF-GB").verb == "bounded_by"


def test_equivalent_word_only_when_equivalent_within() -> None:
    eq = pd.concat([_eq("citl", "logit", "D:RF-GB", [0.02] * 4, 0.05),
                    _eq("citl", "logit", "D:RF-LR", [0.2] * 4, 0.05),
                    _eq("slope", "risk", "A:RF-GB", [0.02] * 4, 0.01)])
    out = compile_claims(eq, _contr("A:RF-GB", [0.3] * 4, [False] * 4))
    for _, r in out.iterrows():
        assert ("equivalent" in r.text) == (r.verb == "equivalent_within")
