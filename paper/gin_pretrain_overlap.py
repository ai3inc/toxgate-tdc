"""Overlap of the TDC ADMET test (and train_val) molecules with the data used to pretrain the GIN checkpoints (Hu et al. 2020: self-supervised on ZINC15
molecules, then supervised on a filtered ChEMBL set with 1,310 bioactivity labels).  The checkpoints used by ToxGate are gin_supervised_{contextpred,edgepred,infomax,masking}.
Reads <chem-dataset>/chembl_filtered/raw/chembl20LSTM.pckl (456K RDKit molecules; label-carrying) and <chem-dataset>/zinc_standard_agent/processed/smiles.csv (2M, label-free) when present;
canonicalises with RDKit (isomeric SMILES and parent: largest fragment, neutralised, no stereo) and counts, per benchmark, official test molecules found in each set.
usage: python gin_pretrain_overlap.py --chem-dataset DIR --official DIR/admet_group --out gin_pretrain_overlap.json
"""
import argparse, json, sys
from pathlib import Path
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")
ap = argparse.ArgumentParser(); ap.add_argument("--chem-dataset", required=True); ap.add_argument("--official", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
_LFC, _UNC = rdMolStandardize.LargestFragmentChooser(), rdMolStandardize.Uncharger()


def keys(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, None
    can = Chem.MolToSmiles(m)
    try:
        p = _UNC.uncharge(_LFC.choose(m)); Chem.RemoveStereochemistry(p); par = Chem.MolToSmiles(p)
    except Exception:
        par = None
    return can, par


def _rss_mb():
    try:
        return int(open("/proc/self/status").read().split("VmRSS:")[1].split()[0]) // 1024
    except Exception:  # noqa: BLE001
        return -1


def load_set(path):
    p = Path(path)
    if not p.exists():
        return None
    if p.suffix == ".pckl":   # numpy array of RDKit Mol objects (Hu et al. chembl_filtered, 456K molecules with 1,310 bioactivity labels)
        # unpickling 456K Mol objects peaks above 13 GB and the allocator keeps it, so it is done in a child process that exits and writes plain SMILES
        txt = p.with_suffix(".smiles.txt")
        if not txt.exists():
            import subprocess
            code = ("import pandas as pd; from rdkit import Chem; m = pd.read_pickle(%r); "
                    "open(%r, 'w').write('\\n'.join(Chem.MolToSmiles(x) for x in m if x is not None)); print(len(m))" % (str(p), str(txt)))
            subprocess.run([sys.executable, "-c", code], check=True)
        smis = [l.strip() for l in open(txt) if l.strip()]; n = len(smis)
    else:
        smis = [l.strip().split(",")[0] for l in open(p) if l.strip()]
        if smis and smis[0].lower() == "smiles":
            smis = smis[1:]
        n = len(smis)
    print("loaded", p.name, n, "rss MB", _rss_mb(), flush=True)
    cans, pars = set(), set()
    from multiprocessing import Pool
    with Pool(4) as pool:
        for i, (c, pa) in enumerate(pool.imap(keys, smis, chunksize=2000)):
            if c: cans.add(c)
            if pa: pars.add(pa)
            if i % 200000 == 0:
                print("  keyed", i, "rss MB", _rss_mb(), flush=True)
    return cans, pars, n


root = Path(a.chem_dataset); sets = {}
for nm, rel in (("chembl_filtered", "chembl_filtered/raw/chembl20LSTM.pckl"), ("zinc_2m", "zinc_standard_agent/processed/smiles.csv")):
    r = load_set(root / rel)
    if r is not None:
        sets[nm] = r; print(nm, "molecules", r[2], "unique canonical", len(r[0]), flush=True)
out = {"sets": {k: {"rows": v[2], "unique_canonical": len(v[0]), "unique_parents": len(v[1])} for k, v in sets.items()}, "benchmarks": {}}
for d in sorted(Path(a.official).iterdir()):
    if not d.is_dir(): continue
    r = {}
    for part in ("test", "train_val"):
        df = pd.read_csv(d / f"{part}.csv"); ks = [keys(s) for s in dict.fromkeys(df["Drug"])]
        n = len(ks)
        for nm, (cans, pars, _) in sets.items():
            r[f"{part}_in_{nm}_canonical"] = sum(1 for c, _p in ks if c in cans); r[f"{part}_in_{nm}_parent"] = sum(1 for _c, p in ks if p in pars)
        r[f"{part}_unique"] = n
    out["benchmarks"][d.name] = r; print(d.name, r, flush=True)
Path(a.out).write_text(json.dumps(out, indent=1))
