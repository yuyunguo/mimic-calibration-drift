"""Generalization-gap table: per-fit metrics summarised by architecture and evaluation set."""

from __future__ import annotations

import pandas as pd

from rigor.gaptable import METRICS, gap_table


def _fit_metrics() -> pd.DataFrame:
    rows = []
    for fold, (tr, ho) in enumerate([(0.9, 0.7), (0.8, 0.6)]):
        for s, v in (("train", tr), ("heldout", ho), ("2017 - 2019", 0.65)):
            rows.append({"arch": "RF", "set": s, "repeat": 0, "fold": fold,
                         **{m: v for m in METRICS}})
    return pd.DataFrame(rows)


def _layer1() -> pd.DataFrame:
    return pd.DataFrame([{"arch": "RF", "set": s, **{m: 0.5 for m in METRICS}}
                         for s in ("train", "val", "internal_test")])


def test_layer2_mean_sd_and_set_order() -> None:
    t = gap_table("F2", _fit_metrics(), _layer1())
    l2 = t[t.layer.str.startswith("2")]
    assert list(l2.set) == ["train", "heldout", "2017 - 2019"]
    tr = l2[l2.set == "train"].iloc[0]
    assert abs(tr.auroc_mean - 0.85) < 1e-12
    assert abs(tr.auroc_std - pd.Series([0.9, 0.8]).std()) < 1e-12
    assert tr.n_fits == 2 and (t.featureset == "F2").all()


def test_layer1_single_fit_has_no_sd_and_drops_other_archs() -> None:
    l1 = pd.concat([_layer1(), _layer1().assign(arch="XGB")])
    t = gap_table("F1", _fit_metrics(), l1)
    one = t[t.layer.str.startswith("1")]
    assert set(one.arch) == {"RF"} and one.auroc_std.isna().all() and (one.n_fits == 1).all()


def test_manifest_inputs_are_named_by_feature_set_and_cover_both_layers(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from rigor.gaptable import GAP_NOTE, manifest_inputs
    for fs in ("F1", "F2"):
        d = tmp_path / f"CAL_{fs}_hospital_expire_flag"
        d.mkdir()
        (d / "layer2_fit_metrics.csv").write_text("a")
        (d / "layer1_metrics.csv").write_text("b")
    ins = manifest_inputs(tmp_path)
    assert sorted(ins) == ["F1/layer1_metrics.csv", "F1/layer2_fit_metrics.csv",
                           "F2/layer1_metrics.csv", "F2/layer2_fit_metrics.csv"]
    assert all(p.exists() for p in ins.values())
    assert "fit-to-fit" in GAP_NOTE and "sampling" in GAP_NOTE
