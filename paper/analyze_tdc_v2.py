"""Analysis of protocol v2 against the references, exactly as fixed in paper/PREREG_TDC_V2.md.

Systems per benchmark (5 seeds each): v2_clean, v2_all (ledger/tdc_v2/tv2_pred_<lane>_*.csv), ref_ml, ref_mg (ledger/tdc_v2/ref_pred_*), v1_A (ledger/tdc_protocol/tp_pred_A_*), v1_B.
Rows: the intersection of the test rows every system scored.  One bootstrap of the test rows (2,000 resamples, seed 0) is shared by all systems and seeds, so differences are paired.
Writes ledger/tdc_v2_summary.json.   Run: .venv/bin/python -B paper/analyze_tdc_v2.py [--allow-partial]
Amendment 1 of the prereg (written after the code audit, before any v2 result was read) fixes: all-lane results are never headline; bootstrap seed 0 per benchmark; unique-molecule bootstrap as sensitivity;
prediction files must match their result files in row count; TDC evaluate_many style mean and population sd are reported.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--ld50s3", choices=["rerun", "original"], default="rerun", help="Amendment 2: ld50_zhu seed 3 comes from the no-transform rerun (tv2nt_*, default) or from the original run")
ap.add_argument("--out-suffix", default="")
ap.add_argument("--allow-partial", action="store_true", help="interim look: benchmarks or systems that are not complete are skipped and the output is marked partial")
ARGS = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "paper/ledger/tdc_v2"; V1 = ROOT / "paper/ledger/tdc_protocol"
NB = 2000
ap_ = lambda y, p: average_precision_score(y, p)
SPEC = {"caco2_wang": "mae", "hia_hou": "roc-auc", "pgp_broccatelli": "roc-auc", "bioavailability_ma": "roc-auc", "lipophilicity_astrazeneca": "mae", "solubility_aqsoldb": "mae", "bbb_martins": "roc-auc",
        "ppbr_az": "mae", "vdss_lombardo": "spearman", "cyp2c9_veith": "pr-auc", "cyp2d6_veith": "pr-auc", "cyp3a4_veith": "pr-auc", "half_life_obach": "spearman", "clearance_hepatocyte_az": "spearman",
        "clearance_microsome_az": "spearman", "ld50_zhu": "mae", "herg": "roc-auc", "ames": "roc-auc", "dili": "roc-auc"}
ID = {"ames": "ames", "bbb_martins": "bbb", "bioavailability_ma": "bioav", "caco2_wang": "caco2", "clearance_hepatocyte_az": "clh", "clearance_microsome_az": "clm", "cyp2c9_veith": "cyp2c9",
      "cyp2d6_veith": "cyp2d6", "cyp3a4_veith": "cyp3a4", "dili": "dili", "half_life_obach": "hl", "herg": "herg", "hia_hou": "hia", "ld50_zhu": "ld50", "lipophilicity_astrazeneca": "lipo",
      "pgp_broccatelli": "pgp", "ppbr_az": "ppbr", "solubility_aqsoldb": "sol", "vdss_lombardo": "vdss"}
SUSPECT = {"bioavailability_ma"}
UPM = {"roc-auc", "pr-auc", "spearman"}


def sc(metric, y, p):
    if metric == "mae":
        return float(np.mean(np.abs(y - p)))
    if metric == "spearman":
        ry, rp = rankdata(y), rankdata(p); return float(np.corrcoef(ry, rp)[0, 1])
    yi = np.round(y).astype(int)
    if yi.min() == yi.max():
        return float("nan")
    return float(roc_auc_score(yi, p)) if metric == "roc-auc" else float(ap_(yi, p))


NT = ROOT / "paper/ledger/tdc_v2_nt"


def load(path_fmt, name, system):
    out = []
    for k in range(1, 6):
        f = Path(path_fmt.format(name=name, k=k)); V2d = V2
        if system.startswith("v2_") and name == "ld50_zhu" and k == 3 and ARGS.ld50s3 == "rerun":   # Amendment 2
            f = NT / f.name.replace("tv2_pred_", "tv2nt_pred_"); V2d = NT
            if not (NT / "tv2nt_ld50_zhu__seed3.json").exists():
                return None
        if not f.exists():
            return None
        d = pd.read_csv(f)
        pre = "tv2nt" if V2d is NT else "tv2"
        js = {"v2_clean": V2d / f"{pre}_{name}__seed{k}.json", "v2_all": V2d / f"{pre}_{name}__seed{k}.json", "ref_ml": V2 / f"ref_ml_{name}__seed{k}.json", "ref_mg": V2 / f"ref_mg_{name}__seed{k}.json"}.get(system)
        if js is not None and not js.exists():
            return None   # the result file is written last: a prediction file without it belongs to a task that has not finished
        if js is not None:   # a prediction file shorter than its result file means a truncated or failed sync: refuse
            meta = json.load(open(js))
            assert not meta.get("smoke"), f"{js} is a smoke run"
            lane = "clean" if system == "v2_clean" else "all"
            n = meta["lanes"][lane]["n_test_scored"] if system.startswith("v2_") else meta["n_test_scored"]
            assert len(d) == n, f"{f}: {len(d)} rows but its result file says {n} scored"
        out.append(d)
    return out


SYS = {"v2_clean": str(V2 / "tv2_pred_clean_{name}__seed{k}.csv"), "v2_all": str(V2 / "tv2_pred_all_{name}__seed{k}.csv"), "ref_ml": str(V2 / "ref_pred_ml_{name}__seed{k}.csv"),
       "ref_mg": str(V2 / "ref_pred_mg_{name}__seed{k}.csv"), "v1_A": str(V1 / "tp_pred_A_{name}__seed{k}.csv"), "v1_B": str(V1 / "tp_pred_B_{name}__seed{k}.csv")}
snap = json.load(open(ROOT / "paper/ledger/leaderboard_snapshot.json"))["pages"]
PAGE = {"caco2_wang": "Caco2_Wang", "hia_hou": "HIA_Hou", "pgp_broccatelli": "Pgp_Broccatelli", "bioavailability_ma": "Bioavailability_Ma", "lipophilicity_astrazeneca": "Lipophilicity_AstraZeneca",
        "solubility_aqsoldb": "Solubility_AqSolDB", "bbb_martins": "BBB_Martins", "ppbr_az": "PPBR_AZ", "vdss_lombardo": "VDss_Lombardo", "cyp2c9_veith": "CYP2C9_Veith", "cyp2d6_veith": "CYP2D6_Veith",
        "cyp3a4_veith": "CYP3A4_Veith", "half_life_obach": "Half_Life_Obach", "clearance_hepatocyte_az": "Clearance_Hepatocyte_AZ", "clearance_microsome_az": "Clearance_Microsome_AZ",
        "ld50_zhu": "LD50_Zhu", "herg": "hERG", "ames": "AMES", "dili": "DILI"}
out = {}; _ov = json.load(open(ROOT / "paper/ledger/gin_pretrain_overlap.json"))["benchmarks"]
for name, metric in SPEC.items():
    P = {s: load(f, name, s) for s, f in SYS.items()}
    P = {s: v for s, v in P.items() if v is not None}
    need = {"v2_clean", "v2_all", "ref_ml", "ref_mg", "v1_A", "v1_B"}
    if not need <= set(P):
        if not ARGS.allow_partial:
            raise SystemExit(f"incomplete: {name} lacks {sorted(need - set(P))} (use --allow-partial for an interim look)")
        continue
    te = pd.read_csv(ROOT / f"data/raw/tdc_official/admet_group/{name}/test.csv"); rows = None
    for v in P.values():
        for d in v:
            r = set(d["row"].to_numpy()); rows = r if rows is None else rows & r
    rows = np.array(sorted(rows)); y = te["Y"].to_numpy(float)[rows]
    M = {s: np.vstack([d.set_index("row").loc[rows, "Y_pred"].to_numpy(float) for d in v]) for s, v in P.items()}   # (5, n)
    per = {s: [sc(metric, y, M[s][i]) for i in range(5)] for s in M}
    rng = np.random.default_rng(0)   # seed 0 per benchmark: the draws do not depend on which other benchmarks were analysed
    boot = {s: np.empty(NB) for s in M}
    gid = pd.factorize(te["Drug"].to_numpy()[rows])[0]; members = [np.where(gid == g)[0] for g in range(gid.max() + 1)]
    bootg = {s: np.empty(NB) for s in M}   # sensitivity: resample unique molecules (duplicated SMILES in the test set are not independent rows)
    for b in range(NB):
        idx = rng.integers(0, len(y), len(y))
        gidx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        for s in M:
            boot[s][b] = np.mean([sc(metric, y[idx], M[s][i][idx]) for i in range(5)])
            bootg[s][b] = np.mean([sc(metric, y[gidx], M[s][i][gidx]) for i in range(5)])
    sign = 1.0 if metric in UPM else -1.0
    res = {"metric": metric, "n_scored": int(len(rows)), "systems": {}, "paired": {}}
    for s in M:
        res["systems"][s] = {"mean": float(np.mean(per[s])), "sd": float(np.std(per[s], ddof=1)), "tdc_mean": round(float(np.mean(per[s])), 3), "tdc_sd_population": round(float(np.std(per[s], ddof=0)), 3), "per_seed": per[s], "ci": [float(np.percentile(boot[s], 2.5)), float(np.percentile(boot[s], 97.5))]}
    def paired(a, b):
        d = sign * (boot[a] - boot[b]); dg = sign * (bootg[a] - bootg[b])
        return {"mean_diff_oriented": float(sign * (np.mean(per[a]) - np.mean(per[b]))), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                "ci95_by_unique_molecule": [float(np.percentile(dg, 2.5)), float(np.percentile(dg, 97.5))]}
    for a_, b_ in (("v2_clean", "ref_ml"), ("v2_clean", "ref_mg"), ("v2_all", "ref_mg"), ("v2_all", "ref_ml"), ("v2_clean", "v1_A"), ("v2_all", "v1_A"), ("v2_clean", "v1_B"), ("v2_all", "v1_B"), ("v2_clean", "v2_all")):
        if a_ in M and b_ in M:
            res["paired"][f"{a_}-{b_}"] = paired(a_, b_)
    page = snap[PAGE[name]]["rows"][0]; first = float(page["score"])
    res["leaderboard_first"] = {"model": page["model"], "score": first, "suspect_page": name in SUSPECT}
    for s in ("v2_clean", "v2_all"):
        if s in M:
            lo, hi = res["systems"][s]["ci"]; m = res["systems"][s]["mean"]
            ahead = (m > first) if metric in UPM else (m < first)
            clear = (lo > first) if metric in UPM else (hi < first)
            res["systems"][s]["vs_leaderboard"] = {"ahead_mean": bool(ahead), "clearly_ahead": bool(clear)}
    claim = {}
    pc = res["paired"]
    ovp = 100 * _ov[name]["test_in_chembl_filtered_canonical"] / _ov[name]["test_unique"]
    res["gin_pretraining_overlap_pct"] = round(ovp, 1); res["all_lane_contaminated"] = bool(ovp >= 1.0)   # prereg: >= 1% of test molecules in the supervised pretraining set
    claim["A_clean"] = bool(pc["v2_clean-ref_ml"]["ci95"][0] > 0 and pc["v2_clean-ref_mg"]["ci95"][0] > 0)
    claim["A_clean_survives_unique_molecule_bootstrap"] = bool(pc["v2_clean-ref_ml"]["ci95_by_unique_molecule"][0] > 0 and pc["v2_clean-ref_mg"]["ci95_by_unique_molecule"][0] > 0)
    claim["B_all_not_headline"] = bool(pc["v2_all-ref_mg"]["ci95"][0] > 0)
    if name not in SUSPECT:
        claim["C_clean_vs_leaderboard"] = res["systems"]["v2_clean"]["vs_leaderboard"]["clearly_ahead"]
        claim["C_all_not_headline"] = res["systems"]["v2_all"]["vs_leaderboard"]["clearly_ahead"]
    res["claims"] = claim; out[name] = res
    print(name, {s: round(res["systems"][s]["mean"], 4) for s in M}, claim, flush=True)
tot = {"partial": bool(ARGS.allow_partial), "benchmarks_analysed": len(out)}
for k in ("A_clean", "A_clean_survives_unique_molecule_bootstrap", "C_clean_vs_leaderboard", "B_all_not_headline", "C_all_not_headline"):
    v = [r["claims"][k] for r in out.values() if k in r["claims"]]
    tot[k] = {"count": int(sum(v)), "of": len(v)}
tot["note"] = "headline = the clean lane only (prereg: the all lane is contaminated wherever >= 1% of the test molecules are in the supervised pretraining set, which the audit found for every benchmark)"
out["_totals"] = tot
(ROOT / f"paper/ledger/tdc_v2_summary{ARGS.out_suffix}.json").write_text(json.dumps(out, indent=1)); print(tot)
