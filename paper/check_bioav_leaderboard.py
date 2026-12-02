"""Evidence about the Bioavailability_Ma leaderboard page (public pages only).

1. In the leaderboard snapshot, how many rows (model, score, std) of the Bioavailability page also appear, identically, on the P-gp page?
2. What does the ZairaChem repository's own benchmark table (public README) report for Bioavailability_Ma, next to what the Bioavailability page lists for ZairaChem?
Writes ledger/bioav_leaderboard_check.json.  Run: .venv/bin/python -B paper/check_bioav_leaderboard.py
"""
import hashlib, json, re, urllib.request
from datetime import datetime, timezone
from pathlib import Path
P = Path(__file__).resolve().parent
snap = json.load(open(P / "ledger/leaderboard_snapshot.json"))["pages"]
bio = [(r["model"], r["score"], r["std"]) for r in snap["Bioavailability_Ma"]["rows"]]
pgp = [(r["model"], r["score"], r["std"]) for r in snap["Pgp_Broccatelli"]["rows"]]
shared = [r for r in bio if r in pgp]
url = "https://raw.githubusercontent.com/ersilia-os/zaira-chem-tdc/main/README.md"
txt = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "paper-fetch/1.0"}), timeout=40).read().decode("utf-8", "ignore")
m = re.search(r"\|\s*Bioavailability_Ma\s*\|\s*AUROC\s*\|\s*([0-9.]+)\s*±\s*([0-9.]+)", txt)
mp = re.search(r"\|\s*Pgp_Broccatelli\s*\|\s*AUROC\s*\|\s*([0-9.]+)\s*±\s*([0-9.]+)", txt)
zb = [r for r in bio if r[0] == "ZairaChem"]
out = {"retrieved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "page_rows_bioavailability": len(bio), "page_rows_pgp": len(pgp), "rows_identical_on_both_pages": len(shared),
       "identical_rows": shared, "page_first": {"model": snap["Bioavailability_Ma"]["rows"][0]["model"], "score": snap["Bioavailability_Ma"]["rows"][0]["score"]},
       "zairachem_on_bioavailability_page": zb[0][1] if zb else None, "zairachem_readme_url": url, "zairachem_readme_sha16": hashlib.sha256(txt.encode()).hexdigest()[:16],
       "zairachem_readme_bioavailability": [float(m.group(1)), float(m.group(2))] if m else None, "zairachem_readme_pgp": [float(mp.group(1)), float(mp.group(2))] if mp else None,
       "note": "other public sources: a 2022 TDC table lists SimGCN 0.748 and XGBoost 0.700 for this benchmark (arXiv 2204.07532); a mirror site (benchmarklist.com, 2026-05-28) copies the 0.942 page"}
(P / "ledger/bioav_leaderboard_check.json").write_text(json.dumps(out, indent=1)); print({k: v for k, v in out.items() if k not in ("identical_rows",)})
