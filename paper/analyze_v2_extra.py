"""POST HOC, descriptive (not in the pre-registration): (1) how the 19 benchmarks split into ahead of both re-run references / clearly behind at least one / neither (paired 95% intervals);
(2) whether the gain that GIN embeddings give the reference recipe (MapLight+GNN minus MapLight, oriented so positive = better) goes with the share of test molecules that sit in the GIN pretraining set;
(3) the same for our own v1 lanes (v1 with GIN minus v1 without). Spearman rank correlation over benchmarks, with the number of benchmarks; association only, not a test of leakage.
usage: .venv/bin/python -B paper/analyze_v2_extra.py [--summary paper/ledger/tdc_v2_summary.json] -> paper/ledger/tdc_v2_extra.json"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--summary", default="paper/ledger/tdc_v2_summary.json"); ap.add_argument("--out", default="paper/ledger/tdc_v2_extra.json"); a = ap.parse_args()
S = json.load(open(ROOT / a.summary)); S.pop("_totals")
UP = {"roc-auc", "pr-auc", "spearman"}
cat = {"ahead_of_both": [], "clearly_behind_at_least_one": [], "neither": []}
for n, r in S.items():
    p = r["paired"]; lo = [p["v2_clean-ref_ml"]["ci95"], p["v2_clean-ref_mg"]["ci95"]]
    if all(c[0] > 0 for c in lo):
        cat["ahead_of_both"].append(n)
    elif any(c[1] < 0 for c in lo):
        cat["clearly_behind_at_least_one"].append(n)
    else:
        cat["neither"].append(n)
sg = lambda r, a_, b_: (1 if r["metric"] in UP else -1) * (r["systems"][a_]["mean"] - r["systems"][b_]["mean"])
names = list(S); ov = [S[n]["gin_pretraining_overlap_pct"] for n in names]
out = {"categories": cat, "counts": {k: len(v) for k, v in cat.items()}, "n_benchmarks": len(names)}
for lab, a_, b_ in (("reference_gnn_gain", "ref_mg", "ref_ml"), ("v1_gin_gain", "v1_A", "v1_B")):
    g = [sg(S[n], a_, b_) for n in names]; rho = spearmanr(ov, g)
    out[lab] = {"gain_per_benchmark": dict(zip(names, g)), "spearman_overlap_vs_gain": float(rho.statistic), "p": float(rho.pvalue), "n": len(names), "overlap_pct": dict(zip(names, ov))}
Path(ROOT / a.out).write_text(json.dumps(out, indent=1)); print(out["counts"]); print({k: (round(v["spearman_overlap_vs_gain"], 2), round(v["p"], 4)) for k, v in out.items() if isinstance(v, dict) and "spearman_overlap_vs_gain" in v})
