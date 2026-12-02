"""Turns the v2 prediction files into the layout tdc_evaluate_many.py reads: results/tdc_submit_v2_<lane>/seeds/<benchmark>__seed<k>.csv (Drug_ID,Y_pred in test-file order).
Rows whose SMILES RDKit cannot parse are left out on purpose (tdc_evaluate_many.py fills them with the seed's training median, as the prereg's Amendment 1 item 5 says).
usage: .venv/bin/python -B paper/make_v2_submit.py [--lane clean|all]   (the analysis refuses incomplete sets)"""
import argparse
from pathlib import Path
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--lane", default="clean", choices=["clean", "all"]); a = ap.parse_args()
NAMES = ["ames", "bbb_martins", "bioavailability_ma", "caco2_wang", "clearance_hepatocyte_az", "clearance_microsome_az", "cyp2c9_veith", "cyp2d6_veith", "cyp3a4_veith", "dili",
         "half_life_obach", "herg", "hia_hou", "ld50_zhu", "lipophilicity_astrazeneca", "pgp_broccatelli", "ppbr_az", "solubility_aqsoldb", "vdss_lombardo"]
out = ROOT / f"results/tdc_submit_v2_{a.lane}/seeds"; out.mkdir(parents=True, exist_ok=True); dropped = {}
for n in NAMES:
    te = pd.read_csv(ROOT / f"data/raw/tdc_official/admet_group/{n}/test.csv")
    for k in range(1, 6):
        f = ROOT / f"paper/ledger/tdc_v2/tv2_pred_{a.lane}_{n}__seed{k}.csv"; js = ROOT / f"paper/ledger/tdc_v2/tv2_{n}__seed{k}.json"
        if n == "ld50_zhu" and k == 3:   # Amendment 2: the no-transform rerun replaces the original
            f = ROOT / f"paper/ledger/tdc_v2_nt/tv2nt_pred_{a.lane}_{n}__seed{k}.csv"; js = ROOT / f"paper/ledger/tdc_v2_nt/tv2nt_{n}__seed{k}.json"
        assert f.exists() and js.exists(), f"missing {n} seed {k}"
        p = pd.read_csv(f)
        ok = p["Drug"].map(lambda s: Chem.MolFromSmiles(s) is not None)
        if (~ok).any():
            dropped[n] = int((~ok).sum())
        p = p[ok]
        assert set(p["Drug_ID"].astype(str)) <= set(te["Drug_ID"].astype(str))
        p = p.sort_values("row")   # test-file order (Drug_IDs repeat in some test files, so the row number is the key)
        assert p["row"].is_unique
        p[["Drug_ID", "Y_pred"]].to_csv(out / f"{n}__seed{k}.csv", index=False)
print("wrote", out, "| rows left out (unparsable in RDKit):", dropped)
