"""ToxGate on the TDC ADMET benchmark, protocol v2 (docs: paper/PREREG_TDC_V2.md, written before any run).

Task kinds (--tasks, comma separated):
  v2:<benchmark>:<seed>   the v2 protocol: both lanes ('clean' = no supervised pretraining, 'all' = with GIN) from the same Stage 1/2 fits
  ml:<benchmark>:<seed>   MapLight re-run as published (github.com/maplightrx/MapLight-TDC)
  mg:<benchmark>:<seed>   MapLight+GNN re-run as published (GIN supervised_masking via our dense reimplementation, first 300 of 1,200 dims)
Writes OUT/tv2_<name>__seed<k>.json + tv2_pred_<lane>_<name>__seed<k>.csv  and  OUT/ref_<ml|mg>_<name>__seed<k>.json + ref_pred_<ml|mg>_<name>__seed<k>.csv.
Tasks with an existing result are skipped.   usage: python tdc_v2.py --root DIR --out DIR --tasks v2:ames:1,ml:ames:1 [--threads 8] [--smoke]
DIR/{official/<name>/{train_val,test}.csv, splits/<name>__seed<k>.json, src/features.py, ginfast.py, gin_ckpt/*.pth, vendor/{maplight,chemeleon_fingerprint}.py}
"""
from __future__ import annotations

import argparse, importlib.metadata as md, json, os, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tasks", required=True)
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--smoke", action="store_true", help="tiny iteration counts: exercises the code path only (never write to a results folder)")
a = ap.parse_args()
ROOT, OUT = Path(a.root), Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("DGL_DIR", str(ROOT / "gin_ckpt"))
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "vendor"))
import features as F  # noqa: E402
import ginfast  # noqa: E402
from catboost import CatBoostClassifier, CatBoostRegressor  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

RDLogger.DisableLog("rdApp.*")
SM = a.smoke
SPEC = {
    "caco2_wang": ("mae", "reg"), "hia_hou": ("roc-auc", "bin"), "pgp_broccatelli": ("roc-auc", "bin"), "bioavailability_ma": ("roc-auc", "bin"),
    "lipophilicity_astrazeneca": ("mae", "reg"), "solubility_aqsoldb": ("mae", "reg"), "bbb_martins": ("roc-auc", "bin"), "ppbr_az": ("mae", "reg"),
    "vdss_lombardo": ("spearman", "reg"), "cyp2c9_veith": ("pr-auc", "bin"), "cyp2d6_veith": ("pr-auc", "bin"), "cyp3a4_veith": ("pr-auc", "bin"),
    "half_life_obach": ("spearman", "reg"), "clearance_hepatocyte_az": ("spearman", "reg"), "clearance_microsome_az": ("spearman", "reg"),
    "ld50_zhu": ("mae", "reg"), "herg": ("roc-auc", "bin"), "ames": ("roc-auc", "bin"), "dili": ("roc-auc", "bin"),
}
LOGSCALE = {"vdss_lombardo", "half_life_obach", "clearance_hepatocyte_az", "clearance_microsome_az"}   # MapLight's log10(y+1) endpoints
IT_SEL, IT_HP = (20, 20) if SM else (800, 2000)
H_SEL = dict(learning_rate=0.1, iterations=IT_SEL, l2_leaf_reg=10, depth=6)
HP_BASE = {f"d{d}_l2{l}": dict(learning_rate=0.05, iterations=IT_HP, l2_leaf_reg=l, depth=d) for d, l in ((4, 3), (4, 30), (6, 3), (6, 10), (6, 30))}
DSETS = ("base", "full", "mord", "mapl"); EMBS = ("none", "gin", "chem")
_UNC = rdMolStandardize.Uncharger(); _LFC = rdMolStandardize.LargestFragmentChooser()
K_FOLDS = 5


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


# ── feature blocks, cached per canonical SMILES ──────────────────────────────────────────────────────────────────────────────────
_FEAT, _GIN, _MAPL, _CHEM = {}, {}, {}, {}
NB, NF = len(F.DESC_SETS["base"]), len(F.DESC_SETS["full"])
_chem_model = None


def _chunk(smis):
    desc, fp, ok = F.features(smis, "mord")
    out, j = [], 0
    for v in ok:
        if v:
            out.append((desc[j], fp[j])); j += 1
        else:
            out.append(None)
    return out


def ensure_v1(smis):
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


def ensure_gin(smis):
    todo = [s for s in dict.fromkeys(smis) if s not in _GIN and _FEAT.get(s) is not None]
    for i in range(0, len(todo), 2000):
        part = todo[i:i + 2000]
        for s, row in zip(part, ginfast.gin_feats_all(part)):
            _GIN[s] = row


_ML = None


def _ml():
    """the vendored MapLight module; its count_to_array wrote counts into an int8 array, which newer RDKit builds reject for counts above 127 (older ones wrapped them silently);
    here counts are written into int32 arrays (the only deviation from the published code)"""
    global _ML
    if _ML is None:
        import maplight as ML

        def count_to_array(fp):
            arr = np.zeros(fp.GetLength(), dtype=np.int32)
            for k_, v_ in fp.GetNonzeroElements().items():
                arr[k_] = v_
            return arr
        ML.count_to_array = count_to_array
        _ML = ML
    return _ML


def ensure_mapl(smis):
    ML = _ml()
    todo = [s for s in dict.fromkeys(smis) if s not in _MAPL and _FEAT.get(s) is not None]
    for i in range(0, len(todo), 1000):
        part = todo[i:i + 1000]
        X = ML.get_fingerprints(pd.Series(part))
        for s, row in zip(part, X):
            _MAPL[s] = np.asarray(row, float)


def ensure_chem(smis):
    global _chem_model
    todo = [s for s in dict.fromkeys(smis) if s not in _CHEM and _FEAT.get(s) is not None]
    if not todo:
        return
    if _chem_model is None:
        from chemeleon_fingerprint import CheMeleonFingerprint
        _chem_model = CheMeleonFingerprint()
    for i in range(0, len(todo), 256):
        part = todo[i:i + 256]
        for s, row in zip(part, _chem_model(part)):
            _CHEM[s] = row


def design(smis, dset, emb, med=None):
    """feature matrix of the molecules `smis` (canonical SMILES) for block `dset` and embedding `emb`; rows without features are dropped (index list k)."""
    ensure_v1(smis)
    k = [i for i, s in enumerate(smis) if _FEAT.get(s) is not None]
    sub = [smis[i] for i in k]
    if dset == "mapl":
        ensure_mapl(sub)
        desc = np.vstack([_MAPL[s] for s in sub]); fp = np.zeros((len(sub), 0))
    else:
        n = {"base": NB, "full": NF, "mord": None}[dset]
        desc = np.asarray([_FEAT[s][0][:n] if n else _FEAT[s][0] for s in sub], float); fp = np.asarray([_FEAT[s][1] for s in sub], float)
    if med is None:
        med = np.nanmedian(np.where(np.isfinite(desc), desc, np.nan), axis=0); med = np.where(np.isfinite(med), med, 0.0)
    miss = (~np.isfinite(desc)).sum(1, keepdims=True).astype(float)
    d = np.where(np.isfinite(desc), desc, med)
    X = np.hstack([d, miss, fp])
    if emb == "gin":
        ensure_gin(sub); X = np.hstack([X, np.vstack([_GIN[s] for s in sub])])
    elif emb == "chem":
        ensure_chem(sub); X = np.hstack([X, np.vstack([_CHEM[s] for s in sub])])
    return X, k, med


def fit(kind, hp, seed, X, y):
    M = CatBoostRegressor if kind == "reg" else CatBoostClassifier
    extra = dict(random_strength=2, verbose=False, allow_writing_files=False, thread_count=a.threads, random_seed=seed, **hp)
    if kind == "bin":
        extra["auto_class_weights"] = "Balanced"
    return M(**extra).fit(X, y)


def predict(kind, m, X):
    return m.predict(X) if kind == "reg" else m.predict_proba(X)[:, 1]


def versions():
    out = {}
    for p in ("rdkit", "catboost", "torch", "chemprop", "numpy", "pandas", "scikit-learn", "mordredcommunity"):
        try:
            out[p] = md.version(p)
        except Exception:  # noqa: BLE001
            out[p] = None
    return out


# ── data ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def prepare(name, seed):
    """training and validation molecules (test molecules and their variants removed, duplicates averaged) as canonical SMILES; the test rows as canonical SMILES"""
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
    assert not (set(parts["train"][0]) & set(parts["valid"][0])), "a canonical SMILES is in both parts"
    te["canon"] = te["Drug"].map(F.canon)
    return parts, te


def is_resolved(path):
    return path.exists()


def finish_pred(path, te, rows, p):
    pd.DataFrame({"row": rows, "Drug_ID": te["Drug_ID"].to_numpy()[rows], "Drug": te["Drug"].to_numpy()[rows], "Y_pred": p}).to_csv(path, index=False)


# ── v2 protocol ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def run_v2(name, seed, no_transform=False):
    """no_transform=True is the rerun required by Amendment 1 item 3 (ld50_zhu seed 3: log10 was selected but one validation target is below 0); outputs get the prefix tv2nt"""
    metric, kind = SPEC[name]; t0 = time.time(); PFX = "tv2nt" if no_transform else "tv2"
    parts, te = prepare(name, seed)
    S_tr, y_tr, rm_tr = parts["train"]; S_va, y_va, rm_va = parts["valid"]
    if kind == "bin":
        y_tr = (y_tr >= 0.5).astype(float); y_va = (y_va >= 0.5).astype(float)
    log = {"name": name, "seed": seed, "protocol": "v2" + ("-no-transform-rerun" if no_transform else ""), "metric": metric, "smoke": SM, "iterations": {"screening": IT_SEL, "grid": IT_HP}, "versions": versions(),
           "n_train": len(S_tr), "n_valid": len(S_va), "n_test_rows": len(te), "n_removed_train": int(rm_tr), "n_removed_valid": int(rm_va), "transform": {}, "stage1": {}, "lanes": {}}
    cache = {}

    def mats(dset, emb):
        key = (dset, emb)
        if key not in cache:
            Xt, kt, med = design(S_tr, dset, emb); Xv, kv, _ = design(S_va, dset, emb, med)
            cache[key] = (Xt, Xv, kt, kv)
        return cache[key]

    def val_score(dset, emb, hp, tf):
        A, B, kt, kv = mats(dset, emb)
        yt = fwd(tf, y_tr[kt]) if kind == "reg" else y_tr[kt]
        m = fit(kind, hp, seed, A, yt); p = predict(kind, m, B)
        return score(metric, y_va[kv], inv(tf, p) if kind == "reg" else p)

    tfs = ["none"]
    if kind == "reg" and not no_transform:
        if y_tr.min() > 0:
            tfs.append("log10")
        if y_tr.min() >= 0 and y_tr.max() <= 100 and y_tr.max() > 90:
            tfs.append("logit")
    best, tsel = None, "none"
    if len(tfs) > 1:
        for tf in tfs:
            s = val_score("base", "none", H_SEL, tf); log["transform"][tf] = s
            if better(metric, s, best):
                best, tsel = s, tf
    log["selected_transform"] = tsel
    for dset in DSETS:
        for emb in EMBS:
            s = val_score(dset, emb, H_SEL, tsel); log["stage1"][f"{dset}+{emb}"] = s
            print("v2", name, seed, "stage1", dset, emb, round(s, 4), round(time.time() - t0), "s", flush=True)
    hp_grid = dict(HP_BASE)
    if kind == "reg":
        hp_grid.update({k + "_mae": dict(v, loss_function="MAE") for k, v in HP_BASE.items()})
    lanes = {"clean": [c for c in log["stage1"] if c.split("+")[1] in ("none", "chem")], "all": list(log["stage1"])}
    done_sel = {}
    for lane, cands in lanes.items():
        best, fsel = None, None
        for c in cands:
            if better(metric, log["stage1"][c], best):
                best, fsel = log["stage1"][c], c
        key = fsel
        L = {"selected_features": fsel, "stage2": {}}
        best2, hsel = None, None
        if fsel in done_sel:   # same feature selection as the other lane: reuse its grid scores
            L["stage2"] = dict(done_sel[fsel]["stage2"])
        else:
            dset, emb = fsel.split("+")
            for hn, hp in hp_grid.items():
                L["stage2"][hn] = val_score(dset, emb, hp, tsel)
                print("v2", name, seed, lane, "stage2", hn, round(L["stage2"][hn], 4), round(time.time() - t0), "s", flush=True)
        for hn, s in L["stage2"].items():
            if better(metric, s, best2):
                best2, hsel = s, hn
        L["selected_hp"] = hsel; L["valid_score"] = best2
        done_sel.setdefault(fsel, L)
        # final: 5-fold ensemble on all training + validation molecules
        sel_key = (fsel, hsel)
        if ("final", sel_key) not in cache:
            dset, emb = fsel.split("+")
            S_all = S_tr + S_va; y_all = np.concatenate([y_tr, y_va])
            Xa, ka, med = design(S_all, dset, emb)
            ya = y_all[ka]
            Xt, ktest, _ = design(te["canon"].fillna("").tolist(), dset, emb, med)
            preds = []
            for f, (tr_i, _) in enumerate(KFold(n_splits=K_FOLDS, shuffle=True, random_state=seed).split(Xa)):
                yt = fwd(tsel, ya[tr_i]) if kind == "reg" else ya[tr_i]
                m = fit(kind, hp_grid[hsel], seed * 10 + f, Xa[tr_i], yt)
                preds.append(predict(kind, m, Xt))
            p = np.mean(preds, axis=0); p = inv(tsel, p) if kind == "reg" else p
            cache[("final", sel_key)] = (ktest, p)
        ktest, p = cache[("final", sel_key)]
        ytest = te["Y"].to_numpy(float)[ktest]
        L["test_score"] = score(metric, ytest, p); L["n_test_scored"] = int(len(ktest))
        finish_pred(OUT / f"{PFX}_pred_{lane}_{name}__seed{seed}.csv", te, ktest, p)
        log["lanes"][lane] = L
        print("v2", name, seed, lane, "DONE", round(L["test_score"], 4), fsel, hsel, round(time.time() - t0), "s", flush=True)
    log["seconds"] = round(time.time() - t0)
    (OUT / f"{PFX}_{name}__seed{seed}.json").write_text(json.dumps(log, indent=1))


# ── MapLight reference runs, as published ─────────────────────────────────────────────────────────────────────────────────────
class _Scaler:
    """MapLight's y scaler (offset, optional log10(y+1), standardisation)"""
    def __init__(self, log):
        self.log = log

    def fit(self, y):
        self.offset = min(float(np.min(y)), 0.0); z = y - self.offset
        if self.log:
            z = np.log10(z + 1.0)
        self.mu, self.sd = float(z.mean()), float(z.std()) or 1.0
        return self

    def tr(self, y):
        z = y - self.offset
        if self.log:
            z = np.log10(z + 1.0)
        return (z - self.mu) / self.sd

    def inv(self, s):
        z = s * self.sd + self.mu
        if self.log:
            z = 10.0 ** z - 1.0
        return z + self.offset


def run_ref(kindname, name, seed):
    metric, kind = SPEC[name]; t0 = time.time()
    tv = pd.read_csv(ROOT / "official" / name / "train_val.csv"); te = pd.read_csv(ROOT / "official" / name / "test.csv")
    ML = _ml()
    # as published: all of train_val, raw SMILES, no removal of test-matching molecules
    tr_s = tv["Drug"].tolist(); okm = [Chem.MolFromSmiles(s) is not None for s in tr_s]
    tr_s = [s for s, o in zip(tr_s, okm) if o]; ytr = tv["Y"].to_numpy(float)[np.array(okm)]
    te_ok = np.array([Chem.MolFromSmiles(s) is not None for s in te["Drug"]]); rows = np.where(te_ok)[0]; te_s = te["Drug"].to_numpy()[rows].tolist()
    Xtr = ML.get_fingerprints(pd.Series(tr_s)); Xte = ML.get_fingerprints(pd.Series(te_s))
    if kindname == "mg":   # MapLight+GNN: add gin_supervised_masking (first 300 of the 1,200 dims; KINDS order starts with masking)
        gtr = np.vstack([ginfast.gin_feats_all(tr_s[i:i + 2000]) for i in range(0, len(tr_s), 2000)])[:, :300]
        gte = np.vstack([ginfast.gin_feats_all(te_s[i:i + 2000]) for i in range(0, len(te_s), 2000)])[:, :300]
        Xtr, Xte = np.hstack([Xtr, gtr]), np.hstack([Xte, gte])
    iters = {"iterations": 20} if SM else {}
    params = dict(random_strength=2, random_seed=seed, verbose=0, thread_count=a.threads, allow_writing_files=False, **iters)
    if kind == "reg":
        sc = _Scaler(name in LOGSCALE).fit(ytr)
        m = CatBoostRegressor(loss_function="MAE", **params).fit(Xtr, sc.tr(ytr)); p = sc.inv(m.predict(Xte)).reshape(-1)
    else:
        m = CatBoostClassifier(loss_function="Logloss", **params).fit(Xtr, (ytr >= 0.5).astype(float)); p = m.predict_proba(Xte)[:, 1]
    ytest = te["Y"].to_numpy(float)[rows]
    log = {"name": name, "seed": seed, "system": kindname, "metric": metric, "smoke": SM, "versions": versions(), "n_train": len(tr_s), "n_test_rows": len(te), "n_test_scored": int(len(rows)),
           "test_score": score(metric, ytest, p), "seconds": round(time.time() - t0), "recipe": "github.com/maplightrx/MapLight-TDC as published (train_val in full, no test-molecule removal)"}
    finish_pred(OUT / f"ref_pred_{kindname}_{name}__seed{seed}.csv", te, rows, p)
    (OUT / f"ref_{kindname}_{name}__seed{seed}.json").write_text(json.dumps(log, indent=1))
    print("ref", kindname, name, seed, "DONE", round(log["test_score"], 4), log["seconds"], "s", flush=True)


if __name__ == "__main__":
    for t in a.tasks.split(","):
        kindname, name, seed = t.split(":")
        res = OUT / (f"tv2_{name}__seed{seed}.json" if kindname == "v2" else f"tv2nt_{name}__seed{seed}.json" if kindname == "nt" else f"ref_{kindname}_{name}__seed{seed}.json")
        if res.exists():
            print(t, "already done", flush=True); continue
        run_v2(name, int(seed), no_transform=(kindname == "nt")) if kindname in ("v2", "nt") else run_ref(kindname, name, int(seed))
