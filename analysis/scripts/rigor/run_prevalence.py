"""Addendum A1.4: prior-shift decomposition of CITL on stored MIMIC fits (no refitting).

Primary run and S11 (2020-22 without U07.1), F1 and F2, prospective eras, three architectures.
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from rigor.addendum import ARCHS, _load
from rigor.config import BOOT, ERAS, OUTPUT_ROOT, PLAN_PATH
from rigor.governance import assert_addendum_registered, assert_code_clean, write_manifest
from rigor.prevalence import LEVEL, MARGIN, classify, summarize

logger = logging.getLogger("run_prevalence")
OUT = OUTPUT_ROOT / "addendum_a1" / "prevalence"
RUNS = {
    "primary": "CAL_{fs}_hospital_expire_flag",
    "S11": "sensitivity/S11_CAL_{fs}_hospital_expire_flag",
}


def main() -> None:
    commit = assert_addendum_registered(PLAN_PATH, "A1.4")
    assert_code_clean()
    frames, inputs = [], {}
    for run, pattern in RUNS.items():
        for fs in ("F1", "F2"):
            run_dir = OUTPUT_ROOT / pattern.format(fs=fs)
            fits, common = _load(run_dir, ("internal_test", *ERAS.prospective))
            frames.append(summarize(fits, common, ARCHS, ERAS.prospective, fs, run, BOOT.per_fit))
            inputs[f"{run}/{fs}/layer1.pkl"] = run_dir / "layer1.pkl"
            for p in sorted((run_dir / "fits").glob("fit_r*_k*.pkl")):
                inputs[f"{run}/{fs}/{p.name}"] = p
            logger.info("%s %s done", run, fs)
    table = pd.concat(frames, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "citl_prior_shift.csv", index=False)
    verdicts = {f"{run}/{fs}/{era}": classify(g[g["era"] == era], era, MARGIN)
                for (run, fs), g in table.groupby(["run", "featureset"]) for era in ERAS.prospective}
    (OUT / "classification.json").write_text(json.dumps(verdicts, indent=2))
    write_manifest(OUT, "manifest.json", inputs=inputs, addendum="A1.4", registration_commit=commit,
                   level=LEVEL, margin=MARGIN, n_boot=BOOT.per_fit)
    logger.info("%s", json.dumps(verdicts, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
