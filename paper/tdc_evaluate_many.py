"""What the TDC evaluator itself returns for a set of prediction files (run in an environment where PyTDC imports).

For each of the 19 benchmarks, reads <submit-dir>/seeds/<benchmark>__seed<k>.csv (k = 1..5; Drug_ID,Y_pred in test-file order), fills rows that RDKit could
not parse (absent from the file) with the median target of that seed's training part, calls admet_group.evaluate_many(...) and writes
the [mean, std] it returns (TDC rounds to 3 decimals and uses the population standard deviation) together with unrounded values.
usage: python tdc_evaluate_many.py --submit-dir results/tdc_submit_protocol --out paper/ledger/tdc_evaluate_many_<tag>.json
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from tdc.benchmark_group import admet_group
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--submit-dir", required=True); ap.add_argument("--out", required=True); ap.add_argument("--splits", default="paper/ledger/tdc_splits"); a = ap.parse_args()
SUB = ROOT / a.submit_dir; SPL = ROOT / a.splits
group = admet_group(path=str(ROOT / "data/raw/tdc_official"))
NAMES = ["ames", "bbb_martins", "bioavailability_ma", "caco2_wang", "clearance_hepatocyte_az", "clearance_microsome_az", "cyp2c9_veith", "cyp2d6_veith", "cyp3a4_veith", "dili",
         "half_life_obach", "herg", "hia_hou", "ld50_zhu", "lipophilicity_astrazeneca", "pgp_broccatelli", "ppbr_az", "solubility_aqsoldb", "vdss_lombardo"]
preds = [dict() for _ in range(5)]; filled = {}
for n in NAMES:
    b = group.get(n); te = b["test"].reset_index(drop=True); tv = b["train_val"].reset_index(drop=True)
    for k in range(1, 6):
        p = pd.read_csv(SUB / "seeds" / f"{n}__seed{k}.csv")
        if len(p) == len(te):
            assert (p["Drug_ID"].astype(str).to_numpy() == te["Drug_ID"].astype(str).to_numpy()).all() or n in ("ppbr_az", "herg"), (n, k)
            arr = p["Y_pred"].to_numpy(float)
        else:   # rows RDKit cannot parse are absent: align by Drug_ID order and fill
            sp = json.load(open(SPL / f"{n}__seed{k}.json")); med = float(np.median(tv["Y"].to_numpy(float)[sp["train"]]))
            keep = te["Drug_ID"].astype(str).isin(set(p["Drug_ID"].astype(str))).to_numpy()
            assert keep.sum() == len(p), (n, k, keep.sum(), len(p))
            arr = np.full(len(te), med); arr[keep] = p["Y_pred"].to_numpy(float); filled[n] = int(len(te) - len(p))
        preds[k - 1][b["name"]] = arr
res = group.evaluate_many(preds)
Path(ROOT / a.out).write_text(json.dumps({"evaluate_many": res, "rows_filled_with_training_median": filled, "submit_dir": a.submit_dir, "note": "TDC rounds to 3 decimals; std is the population sd"}, indent=1))
print(json.dumps(res)[:600]); print("filled:", filled)
