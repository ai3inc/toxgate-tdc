# ToxGate on the TDC ADMET benchmark group (protocol v2)

Code, pre-registration, per-run results and predictions behind the **ToxGate** submission by AI3 Inc. to the [TDC](https://tdcommons.ai/benchmark/admet_group/overview/) ADMET leaderboard. Apache-2.0 (code); third-party files keep their own licences (see [NOTICE](NOTICE)).

## Result

Each of the 19 benchmarks of TDC's `admet_group` is run on TDC's own five train/validation splits (seeds 1 to 5) and its test rows are scored once per seed. The submitted model is the **clean lane**: gradient-boosted trees on descriptors and fingerprints with no supervised pretraining. Full table: [REPORT.md](REPORT.md).

* Against the leaderboard rank-1 value (read 2026-11-21; the Bioavailability page is left out because it repeats the P-gp page): the five-seed mean is better on **4 of 18** benchmarks (AMES, PPBR_AZ, Solubility_AqSolDB, VDss_Lombardo). On **none** does the 95% interval over test rows exclude the rank-1 value. 8 more are behind with the interval still containing it, and **6 are clearly behind** (Clearance_Hepatocyte_AZ, CYP2C9, CYP2D6, CYP3A4, LD50_Zhu, Lipophilicity_AstraZeneca).
* Against MapLight and MapLight+GNN, which we re-ran on the same splits, the clean lane is clearly better than both on **4 of 19** (Lipophilicity_AstraZeneca, Solubility_AqSolDB, PPBR_AZ, LD50_Zhu).
* **We make no ranking claim.** Ahead on a mean is not ahead.

## Why v2

Our first run (v1, 190 runs) used supervised GIN embeddings pretrained on ChEMBL labels. An audit ([paper/ledger/gin_pretrain_overlap.json](paper/ledger/gin_pretrain_overlap.json)) found that the pretraining set contains between 18% and 90% of the test molecules depending on the benchmark (88 to 90% for CYP2C9, CYP2D6 and CYP3A4 from Veith), so v1 is not submitted and v2 reports the lane without those embeddings as the headline. The v2 pre-registration ([paper/PREREG_TDC_V2.md](paper/PREREG_TDC_V2.md)) was written before any v2 run, Amendment 1 before any v2 result was read, Amendment 2 records the one rerun (ld50_zhu seed 3, transform disabled); the result files and the sensitivity run with the original are included.

## What is here

| path | content |
|---|---|
| `REPORT.md` | generated v2 result table (per benchmark: leaderboard rank 1, re-run MapLight and MapLight+GNN, v1, v2 clean, v2 with GIN) |
| `paper/PREREG_TDC_V2.md` | pre-registration and amendments |
| `paper/tdc_v2.py` | the runner (one benchmark, one seed); expects a bundle directory, layout at the top of the file |
| `paper/analyze_tdc_v2.py`, `analyze_v2_extra.py`, `make_v2_report.py`, `make_v2_submit.py` | analysis, report and submission files |
| `paper/ledger/tdc_v2*/` | per-run result files and test-row predictions: v2, the reference systems, the ld50 rerun, the tail runs |
| `paper/ledger/tdc_protocol/` | the v1 runs |
| `paper/ledger/tdc_splits/` | TDC's own train/validation indices per benchmark and seed |
| `paper/ledger/tdc_evaluate_many_v2_clean.json` | the values produced by TDC's `evaluate_many` for the clean lane |
| `results/tdc_submit_v2_clean/seeds/` | the prediction files submitted (`<benchmark>__seed<k>.csv`) |
| `paper/vendor/` | MapLight and CheMeleon feature code, unchanged (MIT) |

The compute logs of the pods are not included.

## Re-deriving the numbers

The TDC data are not redistributed here. Download `admet_group` with PyTDC into `data/raw/tdc_official/admet_group/<benchmark>/{train_val,test}.csv` (the layout the analysis reads), then `python paper/analyze_tdc_v2.py` rebuilds `paper/ledger/tdc_v2_summary.json` from the predictions in the ledger. Running a benchmark from scratch needs the bundle directory described in `paper/tdc_v2.py` (the official files, the split indices, `src/features.py`, `ginfast.py`, the vendored MapLight and CheMeleon files, and for the GIN lane the four DGL-LifeSci GIN checkpoints, which are not included). The code is published as it was run; it is not packaged for one-command reproduction.

## Limits you should know

* The candidate set (CatBoost, the feature blocks, the hyperparameter grid) was inherited from earlier experiments that compared on test rows, so it is not independent of the test sets. Choices within a run use the validation part only.
* The configuration selected differs between seeds; no benchmark had the same configuration chosen on all five splits.
* Intervals are percentile intervals of the five-seed mean over 2,000 resamples of the test rows. They do not include split-to-split variation beyond the five seeds.
* Solubility_AqSolDB: two test molecules that RDKit cannot read were scored with the training median.
* The leaderboard's Bioavailability page repeats the P-gp page, so no rank is claimed there.
* The audit of pretraining overlap covers the GIN checkpoints. CheMeleon (label-free pretraining) is used in the clean lane and was not audited for overlap with test molecules.

## Competing interests

AI3 Inc. also operates a toxicity prediction service in [BioQ](https://bioq.bio/toxicity-guide) that uses ToxGate models; the models served there are not the models of this table.
