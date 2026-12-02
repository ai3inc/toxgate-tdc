# TDC ADMET benchmark, protocol v2: result (generated; do not edit by hand)

Basis: `paper/PREREG_TDC_V2.md` (written before any run; Amendment 1 before any result was read; Amendment 2, written after the result files existed and before the analysis was run, records the execution and the one rerun: ld50_zhu seed 3 was re-run with the transform disabled and replaces the original in the headline; the claims are identical with the original run, `ledger/tdc_v2_summary_sensitivity_original_ld50s3.json`). 19 benchmarks x 5 TDC splits. Systems: **ToxGate v2 clean lane** (no supervised pretraining; the headline lane), ToxGate v2 all lane (adds GIN embeddings pretrained on ChEMBL; labelled contaminated by the pre-registered rule because the pretraining set contains 18-90% of the test molecules of every benchmark; the rule is about overlap, assay identity was not checked, and the association between overlap and the GIN gain across benchmarks is weak, see the end), the published MapLight and MapLight+GNN recipes re-run by us on the same splits, and our earlier protocol-v1 runs (v1 = protocol v1 variant A, with GIN). Intervals are paired 95% bootstrap intervals over test rows (2,000 resamples, seed 0 per benchmark); the unique-molecule bootstrap is the sensitivity check.

## Totals

- Claim A: clean lane beats BOTH re-run MapLight and MapLight+GNN (paired interval above 0): **4 of 19**
- Claim A, also under the unique-molecule bootstrap: **4 of 19**
- Claim C: clean lane clearly ahead of the leaderboard rank-1 value (95% interval of our mean excludes it; Bioavailability page excluded): **0 of 18**
- (not headline) all lane beats re-run MapLight+GNN: **7 of 19**
- (not headline) all lane clearly ahead of the leaderboard rank-1 value: **0 of 18**

headline = the clean lane only (prereg: the all lane is contaminated wherever >= 1% of the test molecules are in the supervised pretraining set, which the audit found for every benchmark)

## Per benchmark (mean over 5 splits; metric direction: MAE lower is better, others higher is better)

| benchmark | metric | rank-1 value | MapLight (re-run) | MapLight+GNN (re-run) | v1 (GIN) | **v2 clean** | v2 all (GIN, overlaps pretraining set) | clean - MapLight [95%] | clean - MapLight+GNN [95%] | A | C |
|---|---|---|---|---|---|---|---|---|---|---|---|
| caco2_wang | mae | 0.256 | 0.281 | 0.2911 | 0.2982 | **0.2808** ± 0.006775 | 0.2881 | +0.000 [-0.011, +0.012] | +0.010 [-0.003, +0.023] | no | no |
| hia_hou | roc-auc | 0.993 | 0.984 | 0.989 | 0.983 | **0.975** ± 0.008 | 0.980 | -0.008 [-0.027, +0.008] | -0.014 [-0.035, +0.001] | no | no |
| pgp_broccatelli | roc-auc | 0.938 | 0.931 | 0.940 | 0.932 | **0.922** ± 0.006 | 0.928 | -0.009 [-0.017, -0.002] | -0.018 [-0.029, -0.008] | no | no |
| bioavailability_ma | roc-auc | 0.942 (page suspect) | 0.735 | 0.740 | 0.709 | **0.696** ± 0.021 | 0.700 | -0.039 [-0.079, +0.003] | -0.043 [-0.085, -0.000] | no | n/a |
| lipophilicity_astrazeneca | mae | 0.456 | 0.5401 | 0.5213 | 0.4922 | **0.4982** ± 0.01383 | 0.4826 | +0.042 [+0.031, +0.053] | +0.023 [+0.005, +0.041] | yes | no |
| solubility_aqsoldb | mae | 0.741 | 0.7895 | 0.794 | 0.7355 | **0.7378** ± 0.01992 | 0.7293 | +0.052 [+0.040, +0.065] | +0.056 [+0.043, +0.070] | yes | no |
| bbb_martins | roc-auc | 0.924 | 0.921 | 0.913 | 0.904 | **0.909** ± 0.009 | 0.909 | -0.012 [-0.023, -0.001] | -0.004 [-0.023, +0.017] | no | no |
| ppbr_az | mae | 7.44 | 7.734 | 7.548 | 7.066 | **7.116** ± 0.1876 | 6.94 | +0.618 [+0.285, +0.959] | +0.432 [+0.096, +0.768] | yes | no |
| vdss_lombardo | spearman | 0.713 | 0.710 | 0.721 | 0.702 | **0.717** ± 0.007 | 0.719 | +0.007 [-0.020, +0.034] | -0.004 [-0.032, +0.024] | no | no |
| cyp2c9_veith | pr-auc | 0.859 | 0.785 | 0.858 | 0.879 | **0.796** ± 0.006 | 0.883 | +0.010 [+0.001, +0.018] | -0.063 [-0.080, -0.047] | no | no |
| cyp2d6_veith | pr-auc | 0.790 | 0.722 | 0.790 | 0.816 | **0.741** ± 0.008 | 0.821 | +0.019 [+0.006, +0.031] | -0.048 [-0.067, -0.029] | no | no |
| cyp3a4_veith | pr-auc | 0.916 | 0.881 | 0.915 | 0.925 | **0.887** ± 0.003 | 0.928 | +0.006 [+0.001, +0.011] | -0.028 [-0.036, -0.020] | no | no |
| half_life_obach | spearman | 0.576 | 0.570 | 0.579 | 0.602 | **0.546** ± 0.025 | 0.564 | -0.024 [-0.077, +0.030] | -0.033 [-0.104, +0.035] | no | no |
| clearance_hepatocyte_az | spearman | 0.536 | 0.478 | 0.496 | 0.512 | **0.446** ± 0.034 | 0.475 | -0.032 [-0.060, -0.003] | -0.050 [-0.104, +0.002] | no | no |
| clearance_microsome_az | spearman | 0.630 | 0.625 | 0.642 | 0.586 | **0.591** ± 0.007 | 0.627 | -0.034 [-0.063, -0.007] | -0.051 [-0.101, -0.005] | no | no |
| ld50_zhu | mae | 0.552 | 0.6212 | 0.6356 | 0.6141 | **0.6068** ± 0.0173 | 0.6088 | +0.014 [+0.006, +0.022] | +0.029 [+0.020, +0.038] | yes | no |
| herg | roc-auc | 0.880 | 0.870 | 0.886 | 0.825 | **0.847** ± 0.009 | 0.851 | -0.023 [-0.057, +0.007] | -0.039 [-0.080, -0.007] | no | no |
| ames | roc-auc | 0.871 | 0.867 | 0.869 | 0.866 | **0.875** ± 0.002 | 0.875 | +0.008 [+0.001, +0.015] | +0.005 [-0.003, +0.013] | no | no |
| dili | roc-auc | 0.956 | 0.888 | 0.918 | 0.921 | **0.928** ± 0.018 | 0.935 | +0.041 [+0.011, +0.079] | +0.010 [-0.011, +0.033] | no | no |

("clean - X" is oriented so that a positive number means the clean lane is better; for MAE it is X minus ours.)

## How the reference re-runs compare with their own published leaderboard rows

Each re-run is compared with the row of the same recipe on the same leaderboard page (MapLight, MapLight + GNN). Our re-runs use the full train_val set without removing test-matching molecules (as published) and a dense reimplementation of the GIN masking embedding. The Bioavailability page is a copy of the P-gp page and is not used.

| benchmark | MapLight published | MapLight re-run | diff | MapLight+GNN published | MapLight+GNN re-run | diff |
|---|---|---|---|---|---|---|
| caco2_wang | 0.276 | 0.281 | +0.005 | 0.287 | 0.2911 | +0.004 |
| hia_hou | 0.986 | 0.984 | -0.002 | 0.989 | 0.989 | +0.000 |
| pgp_broccatelli | 0.930 | 0.931 | +0.001 | 0.938 | 0.940 | +0.002 |
| bioavailability_ma | 0.930 | 0.735 | n/a | 0.938 | 0.740 | n/a |
| lipophilicity_astrazeneca | 0.539 | 0.5401 | +0.001 | 0.525 | 0.5213 | -0.004 |
| solubility_aqsoldb | 0.792 | 0.7895 | -0.002 | 0.789 | 0.794 | +0.005 |
| bbb_martins | 0.916 | 0.921 | +0.005 | 0.913 | 0.913 | -0.000 |
| ppbr_az | 7.66 | 7.734 | +0.074 | 7.526 | 7.548 | +0.022 |
| vdss_lombardo | 0.707 | 0.710 | +0.003 | 0.713 | 0.721 | +0.008 |
| cyp2c9_veith | 0.783 | 0.785 | +0.002 | 0.859 | 0.858 | -0.001 |
| cyp2d6_veith | 0.723 | 0.722 | -0.001 | 0.790 | 0.790 | -0.000 |
| cyp3a4_veith | 0.881 | 0.881 | +0.000 | 0.916 | 0.915 | -0.001 |
| half_life_obach | 0.562 | 0.570 | +0.008 | 0.557 | 0.579 | +0.022 |
| clearance_hepatocyte_az | 0.466 | 0.478 | +0.012 | 0.498 | 0.496 | -0.002 |
| clearance_microsome_az | 0.626 | 0.625 | -0.001 | 0.630 | 0.642 | +0.012 |
| ld50_zhu | 0.621 | 0.6212 | +0.000 | 0.633 | 0.6356 | +0.003 |
| herg | 0.871 | 0.870 | -0.001 | 0.880 | 0.886 | +0.006 |
| ames | 0.868 | 0.867 | -0.001 | 0.869 | 0.869 | +0.000 |
| dili | 0.887 | 0.888 | +0.001 | 0.917 | 0.918 | +0.001 |

## Overlap of test molecules with the GIN pretraining set

| benchmark | % of test molecules in the supervised ChEMBL pretraining set | v2 all minus v2 clean, oriented (positive = GIN lane better) |
|---|---|---|
| caco2_wang | 26.0 | -0.007 |
| hia_hou | 44.4 | +0.005 |
| pgp_broccatelli | 36.7 | +0.006 |
| bioavailability_ma | 69.5 | +0.004 |
| lipophilicity_astrazeneca | 21.0 | +0.016 |
| solubility_aqsoldb | 25.3 | +0.008 |
| bbb_martins | 35.0 | +0.000 |
| ppbr_az | 18.4 | +0.177 |
| vdss_lombardo | 18.1 | +0.002 |
| cyp2c9_veith | 87.6 | +0.087 |
| cyp2d6_veith | 89.6 | +0.080 |
| cyp3a4_veith | 89.6 | +0.041 |
| half_life_obach | 67.9 | +0.019 |
| clearance_hepatocyte_az | 30.0 | +0.029 |
| clearance_microsome_az | 17.6 | +0.036 |
| ld50_zhu | 25.0 | -0.002 |
| herg | 22.7 | +0.004 |
| ames | 20.0 | -0.000 |
| dili | 59.4 | +0.007 |

Post hoc and descriptive (not in the pre-registration): across the 19 benchmarks the share of overlapping test molecules and the GIN gain of the reference recipe (MapLight+GNN minus MapLight, oriented) have Spearman rho = 0.19 (p = 0.43); for our protocol-v1 runs (with minus without GIN) rho = 0.21 (p = 0.39). The three CYP benchmarks have both the highest overlap (88-90%) and large GIN gains, but benchmarks with low overlap (for example ppbr_az, 18%) also gain from GIN, so the data do not show that the overlap causes the gain.

Counts used in the landing text (post hoc category split, paired intervals against both references): ahead of both 4, clearly behind at least one 9, neither 6.
