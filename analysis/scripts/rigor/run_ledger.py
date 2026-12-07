"""Build the A1.2 claims ledger from the fit-level influence outputs with 90% leave-one-out bounds."""

from __future__ import annotations

import logging

import pandas as pd

from rigor.config import OUTPUT_ROOT, PLAN_PATH
from rigor.governance import assert_addendum_registered, assert_code_clean, write_manifest
from rigor.ledger import assert_outputs_unchanged, build_ledger, ledger_markdown

logger = logging.getLogger("run_ledger")
SRC = OUTPUT_ROOT / "addendum_a1" / "outlier_loo90"
KEYS = [(db, fs) for db in ("MIMIC", "eICU") for fs in ("F1", "F2")]


def main() -> None:
    assert_addendum_registered(PLAN_PATH, "A1.2")
    assert_code_clean()
    assert_outputs_unchanged(SRC / "comparison_with_existing.json")
    inputs = {f"{db}_{fs}/{name}": SRC / f"{db}_{fs}" / name
              for db, fs in KEYS for name in ("influence_cells.csv", "fit_contrasts.csv")}
    cells = pd.concat([pd.read_csv(SRC / f"{db}_{fs}" / "influence_cells.csv") for db, fs in KEYS])
    fits = pd.concat([pd.read_csv(SRC / f"{db}_{fs}" / "fit_contrasts.csv") for db, fs in KEYS])
    led = build_ledger(cells, fits)
    led.to_csv(SRC / "claims_ledger.csv", index=False)
    note = ("Scope: exclusion of the 0.19 slope gap (RF-GB, A; one-sided: only the upper bound is tested) "
            "and CITL equivalence at the headline and sensitivity margins. Rows with scope "
            "all_featuresets apply the rule across eras and feature sets, as the protocol requires; "
            "per_featureset rows are descriptive. Risk-scale slope equivalence (A1 headline claims) "
            "has no fit-level influence results and is not evaluated under the leave-one-out rule.\n\n")
    (SRC / "claims_table.md").write_text(note + ledger_markdown(led))
    write_manifest(SRC, "claims_ledger_manifest.json", inputs=inputs, n_claims=len(led),
                   wording_counts=led.groupby(["claim", "scope", "wording"]).size().rename("n").reset_index()
                   .to_dict("records"))
    logger.info("claims: %d\n%s", len(led), led.groupby(["claim", "scope", "wording"]).size().to_string())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
