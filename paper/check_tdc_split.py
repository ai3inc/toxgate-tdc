"""Compare tdc_split.create_scaffold_split (MolHash scaffold) with the same function using PyTDC's MurckoScaffoldSmiles.
Run under an RDKit where MurckoScaffoldSmiles works (pip install rdkit==2025.3.4). Writes ledger/tdc_split_check.json."""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tdc_split as T
ROOT = Path(__file__).resolve().parents[1]
res = {}
for n in sorted(p.name for p in (ROOT / "data/raw/tdc_official/admet_group").iterdir() if p.is_dir()):
    df = pd.read_csv(ROOT / f"data/raw/tdc_official/admet_group/{n}/train_val.csv")
    same = True
    for seed in (1, 2, 3, 4, 5):
        a = T.create_scaffold_split(df, seed, mode="murcko"); b = T.create_scaffold_split(df, seed, mode="molhash")
        same &= (a["train"]["Drug"].tolist() == b["train"]["Drug"].tolist()) and (a["valid"]["Drug"].tolist() == b["valid"]["Drug"].tolist())
    res[n] = {"rows": len(df), "matches_pytdc_for_seeds_1_to_5": bool(same)}
    print(n, len(df), same, flush=True)
(ROOT / "paper/ledger/tdc_split_check.json").write_text(json.dumps(res, indent=1))
