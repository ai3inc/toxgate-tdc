"""ToxGate on the TDC ADMET benchmark under the leaderboard's own protocol (five train/validation splits).

For each benchmark and each seed 1..5 (the seeds of TDC's admet_group):
  1. the official train_val file and TDC's scaffold train/valid split for that seed (indices from ledger/tdc_splits, made with PyTDC's own
     get_train_valid_split); every molecule whose exact SMILES, canonical SMILES or parent (largest fragment, neutralised, no stereo)
     equals that of an official test molecule is dropped from both parts; duplicates are averaged;
  2. every choice is made on the validation part only: the target transform (regression endpoints, among those the data allow),
     the feature set (base / full / Mordred descriptors, each with and without GIN embeddings), and the hyperparameters
     (a generic CatBoost grid);
  3. the chosen configuration is fitted on the TRAINING part only (the validation part is used for selection and nothing else) with
     model seed = split seed, and scored once on the official test rows.
Mean and sample standard deviation over the five seeds therefore include the variability of the data split.
Variant A: GIN embeddings are candidates. Variant B: no pretrained embeddings at all (descriptor, fingerprint and Mordred features only).

usage: python tdc_protocol.py --root DIR --out DIR --tasks A:ames:1,A:ames:2,... [--threads 8] [--smoke]
  DIR/official/<name>/{train_val,test}.csv   DIR/splits/<name>__seed<k>.json   DIR/src/features.py   DIR/ginfast.py   DIR/gin_ckpt/*.pth
Writes OUT/tp_<variant>_<name>__seed<k>.json and OUT/tp_pred_<variant>_<name>__seed<k>.csv. Tasks with an existing result are skipped.
"""
from __future__ import annotations

import argparse, json, os, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--tasks", required=True); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--smoke", action="store_true", help="tiny iteration counts: exercises the code path only")
a = ap.parse_args()
ROOT, OUT = Path(a.root), Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("DGL_DIR", str(ROOT / "gin_ckpt"))
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
import features as F  # noqa: E402
import ginfast  # noqa: E402
from catboost import CatBoostClassifier, CatBoostRegressor  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

RDLogger.DisableLog("rdApp.*")
SM = a.smoke
SPEC = {  # metric, kind
    "caco2_wang": ("mae", "reg"), "hia_hou": ("roc-auc", "bin"), "pgp_broccatelli": ("roc-auc", "bin"), "bioavailability_ma": ("roc-auc", "bin"),
    "lipophilicity_astrazeneca": ("mae", "reg"), "solubility_aqsoldb": ("mae", "reg"), "bbb_martins": ("roc-auc", "bin"), "ppbr_az": ("mae", "reg"),
    "vdss_lombardo": ("spearman", "reg"), "cyp2c9_veith": ("pr-auc", "bin"), "cyp2d6_veith": ("pr-auc", "bin"), "cyp3a4_veith": ("pr-auc", "bin"),
    "half_life_obach": ("spearman", "reg"), "clearance_hepatocyte_az": ("spearman", "reg"), "clearance_microsome_az": ("spearman", "reg"),
    "ld50_zhu": ("mae", "reg"), "herg": ("roc-auc", "bin"), "ames": ("roc-auc", "bin"), "dili": ("roc-auc", "bin"),
}
# screening setting (feature and transform stages) and the generic hyperparameter grid of the final stage
H_SEL = dict(learning_rate=0.1, iterations=20 if SM else 800, l2_leaf_reg=10, depth=6)
HP_GRID = {f"d{d}_l2{l}": dict(learning_rate=0.05, iterations=20 if SM else 2000, l2_leaf_reg=l, depth=d)
           for d, l in ((4, 3), (4, 30), (6, 3), (6, 10), (6, 30))}
DSETS = ("base", "full", "mord")
_UNC = rdMolStandardize.Uncharger(); _LFC = rdMolStandardize.LargestFragmentChooser()


def parent(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    try:
        m = _UNC.uncharge(_LFC.choose(m)); Chem.RemoveStereochemistry(m)
        return Chem.MolToSmiles(m)
    except Exception:  # noqa: BLE001
        return None


def score(metric, y, p):
    if metric == "mae":
        return float(mean_absolute_error(y, p))
    if metric == "spearman":
        return float(spearmanr(p, y).statistic)
    if metric == "roc-auc":
        return float(roc_auc_score(np.round(y).astype(int), p))
    return float(average_precision_score(np.round(y).astype(int), p))


def better(metric, x, best):
    return best is None or (x < best if metric == "mae" else x > best)


def fwd(tf, y):
    y = np.asarray(y, float)
    if tf == "log10":
        return np.log10(np.clip(y, 1e-6, None))
    if tf == "logit":
        q = np.clip(y / 100.0, 1e-4, 1 - 1e-4)
        return np.log(q / (1 - q))
    return y


def inv(tf, z):
    return 10 ** z if tf == "log10" else 100.0 / (1 + np.exp(-z)) if tf == "logit" else z


# ── features: Mordred descriptors are computed once per molecule; base and full are leading columns of the same block ───────────────────
_FEAT, _GIN = {}, {}
NB, NF = len(F.DESC_SETS["base"]), len(F.DESC_SETS["full"])


def _chunk(smis):
    desc, fp, ok = F.features(smis, "mord")
    out, j = [], 0
    for v in ok:
        if v:
            out.append((desc[j], fp[j])); j += 1
        else:
            out.append(None)
    return out


def ensure(smis):
    todo = list(dict.fromkeys(s for s in smis if s not in _FEAT))
    if not todo:
        return
    if len(todo) > 100 and a.threads > 1:
        from multiprocessing import Pool
        parts = [todo[i::a.threads * 4] for i in range(a.threads * 4)]
        parts = [p for p in parts if p]
        with Pool(a.threads) as pool:
            res = pool.map(_chunk, parts)
        for p, r in zip(parts, res):
            for smi, v in zip(p, r):
                _FEAT[smi] = v
    else:
        for smi, v in zip(todo, _chunk(todo)):
            _FEAT[smi] = v


def gin(smis):
    todo = [s for s in dict.fromkeys(smis) if s not in _GIN and _FEAT.get(s) is not None]
    for i in range(0, len(todo), 2000):
        part = todo[i:i + 2000]
        g = ginfast.gin_feats_all(part)
        for s, row in zip(part, g):
            _GIN[s] = row


def design(smis, dset, with_gin, med=None):
    ensure(smis)
    k = [i for i, s in enumerate(smis) if _FEAT.get(s) is not None]
    n = {"base": NB, "full": NF, "mord": None}[dset]
    desc = np.asarray([_FEAT[smis[i]][0][:n] if n else _FEAT[smis[i]][0] for i in k], float)
    fp = np.asarray([_FEAT[smis[i]][1] for i in k], float)
    if med is None:
        med = np.nanmedian(desc, axis=0); med = np.where(np.isfinite(med), med, 0.0)
    miss = np.isnan(desc).sum(1, keepdims=True).astype(float)
    d = np.where(np.isnan(desc), med, desc); d = np.where(np.isfinite(d), d, 0.0)
    X = np.hstack([d, miss, fp])
    if with_gin:
        sub = [smis[i] for i in k]; gin(sub)
        X = np.hstack([X, np.vstack([_GIN[s] for s in sub])])
    return X, k, med


def fit(kind, hp, seed, X, y):
    M = CatBoostRegressor if kind == "reg" else CatBoostClassifier
    extra = dict(random_strength=2, verbose=False, allow_writing_files=False, thread_count=a.threads, random_seed=seed, **hp)
    if kind == "bin":
        extra["auto_class_weights"] = "Balanced"
    return M(**extra).fit(X, y)


def predict(kind, m, X):
    return m.predict(X) if kind == "reg" else m.predict_proba(X)[:, 1]


def prepare(name, seed):
    """training and validation molecules (parent-level test removal, duplicates averaged) and the test rows"""
    tv = pd.read_csv(ROOT / "official" / name / "train_val.csv"); te = pd.read_csv(ROOT / "official" / name / "test.csv")
    sp = json.load(open(ROOT / "splits" / f"{name}__seed{seed}.json"))
    te_smiles = set(te["Drug"]); te_canon = set(filter(None, (F.canon(s) for s in te["Drug"]))); te_par = set(filter(None, (parent(s) for s in te["Drug"])))
    tv["canon"] = tv["Drug"].map(F.canon); tv["parent"] = tv["Drug"].map(parent)
    drop = tv["Drug"].isin(te_smiles) | tv["canon"].isin(te_canon) | tv["parent"].isin(te_par) | tv["canon"].isna()
    parts = {}
    for key in ("train", "valid"):
        d = tv.iloc[sp[key]]; n0 = len(d); d = d[~drop.iloc[sp[key]].to_numpy()]
        g = d.groupby("canon")["Y"].mean().reset_index()
        parts[key] = (g["canon"].tolist(), g["Y"].to_numpy(float), n0 - len(d))
    return parts, te


def run(variant, name, seed):
    metric, kind = SPEC[name]
    t0 = time.time()
    parts, te = prepare(name, seed)
    S_tr, y_tr, rm_tr = parts["train"]; S_va, y_va, rm_va = parts["valid"]
    if kind == "bin":
        y_tr = (y_tr >= 0.5).astype(float); y_va = (y_va >= 0.5).astype(float)
    gin_opts = (True, False) if variant == "A" else (False,)
    log = {"name": name, "seed": seed, "variant": variant, "metric": metric, "n_train": len(S_tr), "n_valid": len(S_va), "n_test_rows": len(te),
           "n_removed_train": int(rm_tr), "n_removed_valid": int(rm_va), "transform": {}, "stage1": {}, "stage2": {}}
    cache = {}

    def mats(dset, with_gin):
        key = (dset, with_gin)
        if key not in cache:
            Xt, kt, med = design(S_tr, dset, with_gin); Xv, kv, _ = design(S_va, dset, with_gin, med)
            sc = StandardScaler().fit(Xt); cache[key] = (sc.transform(Xt), sc.transform(Xv), kt, kv, sc, med)
        return cache[key]

    def val_score(dset, with_gin, hp, tf):
        A, B, kt, kv = mats(dset, with_gin)[:4]
        yt = fwd(tf, y_tr[kt]) if kind == "reg" else y_tr[kt]
        m = fit(kind, hp, seed, A, yt); p = predict(kind, m, B)
        return score(metric, y_va[kv], inv(tf, p) if kind == "reg" else p)

    # stage 0: target transform (regression only; among those the training data allow)
    tfs = ["none"]
    if kind == "reg":
        if y_tr.min() > 0:
            tfs.append("log10")
        if y_tr.min() >= 0 and y_tr.max() <= 100 and y_tr.max() > 90:
            tfs.append("logit")
    best, tsel = None, "none"
    if len(tfs) > 1:
        for tf in tfs:
            s = val_score("base", variant == "A", H_SEL, tf); log["transform"][tf] = s
            if better(metric, s, best):
                best, tsel = s, tf
    # stage 1: feature set
    best, fsel = None, None
    for dset in DSETS:
        for g in gin_opts:
            s = val_score(dset, g, H_SEL, tsel); log["stage1"][f"{dset}{'+gin' if g else ''}"] = s
            if better(metric, s, best):
                best, fsel = s, (dset, g)
            print(variant, name, seed, "stage1", dset, g, round(s, 4), round(time.time() - t0), "s", flush=True)
    # stage 2: hyperparameters
    best, hsel = None, None
    for hn, hp in HP_GRID.items():
        s = val_score(fsel[0], fsel[1], hp, tsel); log["stage2"][hn] = s
        if better(metric, s, best):
            best, hsel = s, hn
        print(variant, name, seed, "stage2", hn, round(s, 4), round(time.time() - t0), "s", flush=True)
    log["selected"] = {"transform": tsel, "desc": fsel[0], "gin": bool(fsel[1]), "hp": hsel, "valid_score": best}
    # final: fit on the training part only, score once on the official test rows
    A, _, kt, _, sc, med = mats(fsel[0], fsel[1])
    yt = fwd(tsel, y_tr[kt]) if kind == "reg" else y_tr[kt]
    Xt, ktest, _ = design(te["Drug"].tolist(), fsel[0], fsel[1], med)
    m = fit(kind, HP_GRID[hsel], seed, A, yt)
    p = predict(kind, m, sc.transform(Xt)); pv = inv(tsel, p) if kind == "reg" else p
    ytest = te["Y"].to_numpy(float)[ktest]
    log.update(test_score=score(metric, ytest, pv), n_test_scored=int(len(ktest)), seconds=round(time.time() - t0))
    pd.DataFrame({"row": ktest, "Drug_ID": te["Drug_ID"].to_numpy()[ktest], "Drug": te["Drug"].to_numpy()[ktest], "Y_pred": pv}).to_csv(
        OUT / f"tp_pred_{variant}_{name}__seed{seed}.csv", index=False)
    (OUT / f"tp_{variant}_{name}__seed{seed}.json").write_text(json.dumps(log, indent=1))
    print(variant, name, seed, "DONE", log["test_score"], log["selected"], log["seconds"], "s", flush=True)


if __name__ == "__main__":
    for t in a.tasks.split(","):
        variant, name, seed = t.split(":")
        if (OUT / f"tp_{variant}_{name}__seed{seed}.json").exists():
            print(t, "already done", flush=True); continue
        run(variant, name, int(seed))
