"""Solubility_AqSolDB: 2 of the 1,997 official test rows cannot be parsed by RDKit and are absent from the prediction files.
The TDC evaluator is positional and needs every row, so this check fills the two rows with the median target of the training part of each seed and
re-scores (MAE over all 1,997 rows).  Writes ledger/solubility_fill_check.json.  Run: .venv/bin/python -B paper/solubility_fill_check.py"""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
name = "solubility_aqsoldb"
te = pd.read_csv(ROOT / f"data/raw/tdc_official/admet_group/{name}/test.csv"); tv = pd.read_csv(ROOT / f"data/raw/tdc_official/admet_group/{name}/train_val.csv")
scores, scores_scored_only = [], []
for k in range(1, 6):
    p = pd.read_csv(ROOT / f"paper/ledger/tdc_protocol/tp_pred_A_{name}__seed{k}.csv")
    sp = json.load(open(ROOT / f"paper/ledger/tdc_splits/{name}__seed{k}.json"))
    med = float(np.median(tv["Y"].to_numpy(float)[sp["train"]]))
    pred = np.full(len(te), med); pred[p["row"].to_numpy()] = p["Y_pred"].to_numpy(float)
    y = te["Y"].to_numpy(float)
    scores.append(float(np.mean(np.abs(pred - y)))); scores_scored_only.append(float(np.mean(np.abs(p["Y_pred"].to_numpy(float) - y[p["row"].to_numpy()]))))
out = {"n_test_rows": int(len(te)), "n_scored": int(len(p)), "filled_rows": int(len(te) - len(p)), "mean_mae_scored_only": float(np.mean(scores_scored_only)),
       "mean_mae_filled": float(np.mean(scores)), "sd_mae_filled": float(np.std(scores, ddof=1)), "fill": "median target of the training part of each seed"}
(ROOT / "paper/ledger/solubility_fill_check.json").write_text(json.dumps(out, indent=1)); print(out)
