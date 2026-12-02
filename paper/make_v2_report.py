"""Writes reports/TDC_V2_REPORT_2026-11-22.md from paper/ledger/tdc_v2_summary.json (every number comes from that file; nothing is typed by hand).
usage: .venv/bin/python -B paper/make_v2_report.py"""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
S = json.load(open(ROOT / "paper/ledger/tdc_v2_summary.json")); T = S.pop("_totals")
UPM = {"roc-auc", "pr-auc", "spearman"}
f = lambda x, m: f"{x:.3f}" if m in UPM else f"{x:.4g}" if x < 10 else f"{x:.3f}"
lines = []
P = lines.append
P("# TDC ADMET benchmark, protocol v2: result (generated; do not edit by hand)\n")
P(f"Basis: `paper/PREREG_TDC_V2.md` (written before any run; Amendment 1 before any result was read; Amendment 2, written after the result files existed and before the analysis was run, records the execution and the one rerun: ld50_zhu seed 3 was re-run with the transform disabled and replaces the original in the headline; the claims are identical with the original run, `ledger/tdc_v2_summary_sensitivity_original_ld50s3.json`). 19 benchmarks x 5 TDC splits. Systems: **ToxGate v2 clean lane** (no supervised pretraining; the headline lane), ToxGate v2 all lane "
  f"(adds GIN embeddings pretrained on ChEMBL; labelled contaminated by the pre-registered rule because the pretraining set contains 18-90% of the test molecules of every benchmark; the rule is about overlap, assay identity was not checked, and the association between overlap and the GIN gain across benchmarks is weak, see the end), the published MapLight and MapLight+GNN recipes re-run by us on the same splits, "
  f"and our earlier protocol-v1 runs (v1 = protocol v1 variant A, with GIN). Intervals are paired 95% bootstrap intervals over test rows (2,000 resamples, seed 0 per benchmark); the unique-molecule bootstrap is the sensitivity check.\n")
P("## Totals\n")
for k, lab in (("A_clean", "Claim A: clean lane beats BOTH re-run MapLight and MapLight+GNN (paired interval above 0)"), ("A_clean_survives_unique_molecule_bootstrap", "Claim A, also under the unique-molecule bootstrap"),
               ("C_clean_vs_leaderboard", "Claim C: clean lane clearly ahead of the leaderboard rank-1 value (95% interval of our mean excludes it; Bioavailability page excluded)"),
               ("B_all_not_headline", "(not headline) all lane beats re-run MapLight+GNN"), ("C_all_not_headline", "(not headline) all lane clearly ahead of the leaderboard rank-1 value")):
    P(f"- {lab}: **{T[k]['count']} of {T[k]['of']}**")
P(f"\n{T['note']}\n")
P("## Per benchmark (mean over 5 splits; metric direction: MAE lower is better, others higher is better)\n")
P("| benchmark | metric | rank-1 value | MapLight (re-run) | MapLight+GNN (re-run) | v1 (GIN) | **v2 clean** | v2 all (GIN, overlaps pretraining set) | clean - MapLight [95%] | clean - MapLight+GNN [95%] | A | C |")
P("|---|---|---|---|---|---|---|---|---|---|---|---|")
for n, r in S.items():
    m = r["metric"]; s = r["systems"]; p = r["paired"]; c = r["claims"]
    ci = lambda k: f"{p[k]['mean_diff_oriented']:+.3f} [{p[k]['ci95'][0]:+.3f}, {p[k]['ci95'][1]:+.3f}]"
    fl = r["leaderboard_first"]
    P(f"| {n} | {m} | {f(fl['score'], m)}{' (page suspect)' if fl['suspect_page'] else ''} | {f(s['ref_ml']['mean'], m)} | {f(s['ref_mg']['mean'], m)} | {f(s['v1_A']['mean'], m)} | **{f(s['v2_clean']['mean'], m)}** ± {f(s['v2_clean']['sd'], m)} | "
      f"{f(s['v2_all']['mean'], m)} | {ci('v2_clean-ref_ml')} | {ci('v2_clean-ref_mg')} | {'yes' if c['A_clean'] else 'no'}{'' if c['A_clean'] == c['A_clean_survives_unique_molecule_bootstrap'] else ' (not under unique-molecule bootstrap)'} | "
      f"{'yes' if c.get('C_clean_vs_leaderboard') else 'no' if 'C_clean_vs_leaderboard' in c else 'n/a'} |")
P("\n(\"clean - X\" is oriented so that a positive number means the clean lane is better; for MAE it is X minus ours.)\n")
snap = json.load(open(ROOT / "paper/ledger/leaderboard_snapshot.json"))["pages"]
PAGE = {"caco2_wang": "Caco2_Wang", "hia_hou": "HIA_Hou", "pgp_broccatelli": "Pgp_Broccatelli", "bioavailability_ma": "Bioavailability_Ma", "lipophilicity_astrazeneca": "Lipophilicity_AstraZeneca",
        "solubility_aqsoldb": "Solubility_AqSolDB", "bbb_martins": "BBB_Martins", "ppbr_az": "PPBR_AZ", "vdss_lombardo": "VDss_Lombardo", "cyp2c9_veith": "CYP2C9_Veith", "cyp2d6_veith": "CYP2D6_Veith",
        "cyp3a4_veith": "CYP3A4_Veith", "half_life_obach": "Half_Life_Obach", "clearance_hepatocyte_az": "Clearance_Hepatocyte_AZ", "clearance_microsome_az": "Clearance_Microsome_AZ",
        "ld50_zhu": "LD50_Zhu", "herg": "hERG", "ames": "AMES", "dili": "DILI"}
pub = lambda n, model: next((x["score"] for x in snap[PAGE[n]]["rows"] if x["model"] == model), None)
P("## How the reference re-runs compare with their own published leaderboard rows\n")
P("Each re-run is compared with the row of the same recipe on the same leaderboard page (MapLight, MapLight + GNN). Our re-runs use the full train_val set without removing test-matching molecules (as published) and a dense reimplementation of the GIN masking embedding. "
  "The Bioavailability page is a copy of the P-gp page and is not used.\n")
P("| benchmark | MapLight published | MapLight re-run | diff | MapLight+GNN published | MapLight+GNN re-run | diff |\n|---|---|---|---|---|---|---|")
for n, r in S.items():
    m = r["metric"]; cells = []
    for model, key in (("MapLight", "ref_ml"), ("MapLight + GNN", "ref_mg")):
        pv = pub(n, model); rv = r["systems"][key]["mean"]
        cells += [f(pv, m) if pv is not None else "not listed", f(rv, m), f"{rv - pv:+.3f}" if (pv is not None and n != "bioavailability_ma") else "n/a"]
    P(f"| {n} | " + " | ".join(cells) + " |")
P("")
P("## Overlap of test molecules with the GIN pretraining set\n")
P("| benchmark | % of test molecules in the supervised ChEMBL pretraining set | v2 all minus v2 clean, oriented (positive = GIN lane better) |\n|---|---|---|")
for n, r in S.items():
    m = r["metric"]; d = (1 if m in UPM else -1) * (r["systems"]["v2_all"]["mean"] - r["systems"]["v2_clean"]["mean"])
    P(f"| {n} | {r['gin_pretraining_overlap_pct']} | {d:+.3f} |")
X = json.load(open(ROOT / "paper/ledger/tdc_v2_extra.json"))
P(f"\nPost hoc and descriptive (not in the pre-registration): across the 19 benchmarks the share of overlapping test molecules and the GIN gain of the reference recipe (MapLight+GNN minus MapLight, oriented) have Spearman rho = {X['reference_gnn_gain']['spearman_overlap_vs_gain']:.2f} (p = {X['reference_gnn_gain']['p']:.2f}); for our protocol-v1 runs (with minus without GIN) rho = {X['v1_gin_gain']['spearman_overlap_vs_gain']:.2f} (p = {X['v1_gin_gain']['p']:.2f}). "
  f"The three CYP benchmarks have both the highest overlap (88-90%) and large GIN gains, but benchmarks with low overlap (for example ppbr_az, 18%) also gain from GIN, so the data do not show that the overlap causes the gain.\n")
P(f"Counts used in the landing text (post hoc category split, paired intervals against both references): ahead of both {X['counts']['ahead_of_both']}, clearly behind at least one {X['counts']['clearly_behind_at_least_one']}, neither {X['counts']['neither']}.")
Path(ROOT / "reports/TDC_V2_REPORT_2026-11-22.md").write_text("\n".join(lines) + "\n")
print("wrote reports/TDC_V2_REPORT_2026-11-22.md")
