Scope: exclusion of the 0.19 slope gap (RF-GB, A; one-sided: only the upper bound is tested) and CITL equivalence at the headline and sensitivity margins. Rows with scope all_featuresets apply the rule across eras and feature sets, as the protocol requires; per_featureset rows are descriptive. Risk-scale slope equivalence (A1 headline claims) has no fit-level influence results and is not evaluated under the leave-one-out rule.

| Claim | Scope | Database | Features | Contrast | Bound | T1 | T2 | Leave-one-out | Permitted wording | Largest bound | Cells (influence_cells.csv) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v1_gap_excluded | per_featureset | MIMIC | F1 | A:RF-GB (slope) | 0.19 (95%) | pass | pass | pass | robustly (the claim as stated) | 0.172 | 0;1 |
| citl_equivalence_headline | per_featureset | MIMIC | F1 | A:RF-GB (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.015 | 12;13 |
| citl_equivalence_sensitivity | per_featureset | MIMIC | F1 | A:RF-GB (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.015 | 12;13 |
| citl_equivalence_headline | per_featureset | MIMIC | F1 | D:RF-GB (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.013 | 14;15 |
| citl_equivalence_sensitivity | per_featureset | MIMIC | F1 | D:RF-GB (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.013 | 14;15 |
| citl_equivalence_headline | per_featureset | MIMIC | F1 | A:RF-LR (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.020 | 16;17 |
| citl_equivalence_sensitivity | per_featureset | MIMIC | F1 | A:RF-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.020 | 16;17 |
| citl_equivalence_headline | per_featureset | MIMIC | F1 | D:RF-LR (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.021 | 18;19 |
| citl_equivalence_sensitivity | per_featureset | MIMIC | F1 | D:RF-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.021 | 18;19 |
| citl_equivalence_headline | per_featureset | MIMIC | F1 | A:GB-LR (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.031 | 20;21 |
| citl_equivalence_sensitivity | per_featureset | MIMIC | F1 | A:GB-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.031 | 20;21 |
| citl_equivalence_headline | per_featureset | MIMIC | F1 | D:GB-LR (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.025 | 22;23 |
| citl_equivalence_sensitivity | per_featureset | MIMIC | F1 | D:GB-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.025 | 22;23 |
| v1_gap_excluded | per_featureset | MIMIC | F2 | A:RF-GB (slope) | 0.19 (95%) | fail | pass | pass | in expectation over training splits; a single run can exceed it (1 of 25 fit-level point contrasts lie beyond the bound) | 0.343 | 24;25 |
| citl_equivalence_headline | per_featureset | MIMIC | F2 | A:RF-GB (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.043 | 36;37 |
| citl_equivalence_sensitivity | per_featureset | MIMIC | F2 | A:RF-GB (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.043 | 36;37 |
| citl_equivalence_headline | per_featureset | MIMIC | F2 | D:RF-GB (citl) | 0.05 (90%) | fail | fail | pass | bounded-by wording only, with the largest bound | 0.060 | 38;39 |
| citl_equivalence_sensitivity | per_featureset | MIMIC | F2 | D:RF-GB (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.060 | 38;39 |
| citl_equivalence_headline | per_featureset | MIMIC | F2 | A:RF-LR (citl) | 0.05 (90%) | fail | fail | pass | bounded-by wording only, with the largest bound | 0.104 | 40;41 |
| citl_equivalence_sensitivity | per_featureset | MIMIC | F2 | A:RF-LR (citl) | 0.1 (90%) | fail | pass | pass | in expectation over training splits; a single run can exceed it (1 of 25 fit-level point contrasts lie beyond the bound) | 0.104 | 40;41 |
| citl_equivalence_headline | per_featureset | MIMIC | F2 | D:RF-LR (citl) | 0.05 (90%) | fail | fail | pass | bounded-by wording only, with the largest bound | 0.078 | 42;43 |
| citl_equivalence_sensitivity | per_featureset | MIMIC | F2 | D:RF-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.078 | 42;43 |
| citl_equivalence_headline | per_featureset | MIMIC | F2 | A:GB-LR (citl) | 0.05 (90%) | fail | fail | pass | bounded-by wording only, with the largest bound | 0.093 | 44;45 |
| citl_equivalence_sensitivity | per_featureset | MIMIC | F2 | A:GB-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.093 | 44;45 |
| citl_equivalence_headline | per_featureset | MIMIC | F2 | D:GB-LR (citl) | 0.05 (90%) | fail | fail | pass | bounded-by wording only, with the largest bound | 0.102 | 46;47 |
| citl_equivalence_sensitivity | per_featureset | MIMIC | F2 | D:GB-LR (citl) | 0.1 (90%) | fail | pass | pass | in expectation over training splits; a single run can exceed it (no fit-level point contrast lies beyond the bound; the interval exceeds it through sampling width) | 0.102 | 46;47 |
| v1_gap_excluded | per_featureset | eICU | F1 | A:RF-GB (slope) | 0.19 (95%) | pass | pass | pass | robustly (the claim as stated) | 0.072 | 48 |
| citl_equivalence_headline | per_featureset | eICU | F1 | A:RF-GB (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.003 | 54 |
| citl_equivalence_sensitivity | per_featureset | eICU | F1 | A:RF-GB (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.003 | 54 |
| citl_equivalence_headline | per_featureset | eICU | F1 | D:RF-GB (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.003 | 55 |
| citl_equivalence_sensitivity | per_featureset | eICU | F1 | D:RF-GB (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.003 | 55 |
| citl_equivalence_headline | per_featureset | eICU | F1 | A:RF-LR (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.010 | 56 |
| citl_equivalence_sensitivity | per_featureset | eICU | F1 | A:RF-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.010 | 56 |
| citl_equivalence_headline | per_featureset | eICU | F1 | D:RF-LR (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.013 | 57 |
| citl_equivalence_sensitivity | per_featureset | eICU | F1 | D:RF-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.013 | 57 |
| citl_equivalence_headline | per_featureset | eICU | F1 | A:GB-LR (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.011 | 58 |
| citl_equivalence_sensitivity | per_featureset | eICU | F1 | A:GB-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.011 | 58 |
| citl_equivalence_headline | per_featureset | eICU | F1 | D:GB-LR (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.014 | 59 |
| citl_equivalence_sensitivity | per_featureset | eICU | F1 | D:GB-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.014 | 59 |
| v1_gap_excluded | per_featureset | eICU | F2 | A:RF-GB (slope) | 0.19 (95%) | pass | pass | pass | robustly (the claim as stated) | 0.164 | 60 |
| citl_equivalence_headline | per_featureset | eICU | F2 | A:RF-GB (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.008 | 66 |
| citl_equivalence_sensitivity | per_featureset | eICU | F2 | A:RF-GB (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.008 | 66 |
| citl_equivalence_headline | per_featureset | eICU | F2 | D:RF-GB (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.008 | 67 |
| citl_equivalence_sensitivity | per_featureset | eICU | F2 | D:RF-GB (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.008 | 67 |
| citl_equivalence_headline | per_featureset | eICU | F2 | A:RF-LR (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.021 | 68 |
| citl_equivalence_sensitivity | per_featureset | eICU | F2 | A:RF-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.021 | 68 |
| citl_equivalence_headline | per_featureset | eICU | F2 | D:RF-LR (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.019 | 69 |
| citl_equivalence_sensitivity | per_featureset | eICU | F2 | D:RF-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.019 | 69 |
| citl_equivalence_headline | per_featureset | eICU | F2 | A:GB-LR (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.017 | 70 |
| citl_equivalence_sensitivity | per_featureset | eICU | F2 | A:GB-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.017 | 70 |
| citl_equivalence_headline | per_featureset | eICU | F2 | D:GB-LR (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.016 | 71 |
| citl_equivalence_sensitivity | per_featureset | eICU | F2 | D:GB-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.016 | 71 |
| v1_gap_excluded | all_featuresets | MIMIC | F1,F2 | A:RF-GB (slope) | 0.19 (95%) | fail | pass | pass | in expectation over training splits; a single run can exceed it (1 of 25 fit-level point contrasts lie beyond the bound) | 0.343 | 0;1;24;25 |
| citl_equivalence_headline | all_featuresets | MIMIC | F1,F2 | A:RF-GB (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.043 | 12;13;36;37 |
| citl_equivalence_sensitivity | all_featuresets | MIMIC | F1,F2 | A:RF-GB (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.043 | 12;13;36;37 |
| citl_equivalence_headline | all_featuresets | MIMIC | F1,F2 | D:RF-GB (citl) | 0.05 (90%) | fail | fail | pass | bounded-by wording only, with the largest bound | 0.060 | 14;15;38;39 |
| citl_equivalence_sensitivity | all_featuresets | MIMIC | F1,F2 | D:RF-GB (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.060 | 14;15;38;39 |
| citl_equivalence_headline | all_featuresets | MIMIC | F1,F2 | A:RF-LR (citl) | 0.05 (90%) | fail | fail | pass | bounded-by wording only, with the largest bound | 0.104 | 16;17;40;41 |
| citl_equivalence_sensitivity | all_featuresets | MIMIC | F1,F2 | A:RF-LR (citl) | 0.1 (90%) | fail | pass | pass | in expectation over training splits; a single run can exceed it (1 of 25 fit-level point contrasts lie beyond the bound) | 0.104 | 16;17;40;41 |
| citl_equivalence_headline | all_featuresets | MIMIC | F1,F2 | D:RF-LR (citl) | 0.05 (90%) | fail | fail | pass | bounded-by wording only, with the largest bound | 0.078 | 18;19;42;43 |
| citl_equivalence_sensitivity | all_featuresets | MIMIC | F1,F2 | D:RF-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.078 | 18;19;42;43 |
| citl_equivalence_headline | all_featuresets | MIMIC | F1,F2 | A:GB-LR (citl) | 0.05 (90%) | fail | fail | pass | bounded-by wording only, with the largest bound | 0.093 | 20;21;44;45 |
| citl_equivalence_sensitivity | all_featuresets | MIMIC | F1,F2 | A:GB-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.093 | 20;21;44;45 |
| citl_equivalence_headline | all_featuresets | MIMIC | F1,F2 | D:GB-LR (citl) | 0.05 (90%) | fail | fail | pass | bounded-by wording only, with the largest bound | 0.102 | 22;23;46;47 |
| citl_equivalence_sensitivity | all_featuresets | MIMIC | F1,F2 | D:GB-LR (citl) | 0.1 (90%) | fail | pass | pass | in expectation over training splits; a single run can exceed it (no fit-level point contrast lies beyond the bound; the interval exceeds it through sampling width) | 0.102 | 22;23;46;47 |
| v1_gap_excluded | all_featuresets | eICU | F1,F2 | A:RF-GB (slope) | 0.19 (95%) | pass | pass | pass | robustly (the claim as stated) | 0.164 | 48;60 |
| citl_equivalence_headline | all_featuresets | eICU | F1,F2 | A:RF-GB (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.008 | 54;66 |
| citl_equivalence_sensitivity | all_featuresets | eICU | F1,F2 | A:RF-GB (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.008 | 54;66 |
| citl_equivalence_headline | all_featuresets | eICU | F1,F2 | D:RF-GB (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.008 | 55;67 |
| citl_equivalence_sensitivity | all_featuresets | eICU | F1,F2 | D:RF-GB (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.008 | 55;67 |
| citl_equivalence_headline | all_featuresets | eICU | F1,F2 | A:RF-LR (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.021 | 56;68 |
| citl_equivalence_sensitivity | all_featuresets | eICU | F1,F2 | A:RF-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.021 | 56;68 |
| citl_equivalence_headline | all_featuresets | eICU | F1,F2 | D:RF-LR (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.019 | 57;69 |
| citl_equivalence_sensitivity | all_featuresets | eICU | F1,F2 | D:RF-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.019 | 57;69 |
| citl_equivalence_headline | all_featuresets | eICU | F1,F2 | A:GB-LR (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.017 | 58;70 |
| citl_equivalence_sensitivity | all_featuresets | eICU | F1,F2 | A:GB-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.017 | 58;70 |
| citl_equivalence_headline | all_featuresets | eICU | F1,F2 | D:GB-LR (citl) | 0.05 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.016 | 59;71 |
| citl_equivalence_sensitivity | all_featuresets | eICU | F1,F2 | D:GB-LR (citl) | 0.1 (90%) | pass | pass | pass | robustly (the claim as stated) | 0.016 | 59;71 |
