"""Save TDC's official train/valid splits (seeds 1..5) for the 19 benchmarks as row indices into the official train_val.csv.

Run under an RDKit where MurckoScaffoldSmiles works (rdkit==2025.3.4). Uses PyTDC's own get_train_valid_split and cross-checks it
against tdc_split.create_scaffold_split (a line-by-line copy). Output: ledger/tdc_splits/<benchmark>__seed<k>.json {"train": [...], "valid": [...]}.
"""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tdc_split as T
from tdc.benchmark_group import admet_group
ROOT = Path(__file__).resolve().parents[1]
PATH = str(ROOT / "data/raw/tdc_official")
OUT = ROOT / "paper/ledger/tdc_splits"; OUT.mkdir(parents=True, exist_ok=True)
g = admet_group(path=PATH)
NAMES = ["ames", "bbb_martins", "bioavailability_ma", "caco2_wang", "clearance_hepatocyte_az", "clearance_microsome_az", "cyp2c9_veith",
         "cyp2d6_veith", "cyp3a4_veith", "dili", "half_life_obach", "herg", "hia_hou", "ld50_zhu", "lipophilicity_astrazeneca",
         "pgp_broccatelli", "ppbr_az", "solubility_aqsoldb", "vdss_lombardo"]
rep = {}
for n in NAMES:
    df = pd.read_csv(f"{PATH}/admet_group/{n}/train_val.csv"); df["row"] = range(len(df))
    ok = True
    for seed in (1, 2, 3, 4, 5):
        out = T.create_scaffold_split(df, seed, mode="murcko")
        tr, va = g.get_train_valid_split(seed=seed, benchmark=n, split_type="default")
        ok &= tr["Drug"].tolist() == out["train"]["Drug"].tolist() and va["Drug"].tolist() == out["valid"]["Drug"].tolist()
        (OUT / f"{n}__seed{seed}.json").write_text(json.dumps({"train": out["train"]["row"].tolist(), "valid": out["valid"]["row"].tolist()}))
    rep[n] = {"rows": len(df), "matches_pytdc_for_seeds_1_to_5": bool(ok)}
    print(n, len(df), ok, flush=True)
(ROOT / "paper/ledger/tdc_split_check.json").write_text(json.dumps(rep, indent=1))
