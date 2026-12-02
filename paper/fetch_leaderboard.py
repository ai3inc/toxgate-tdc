"""Snapshot of the public TDC ADMET leaderboard pages (inbound read of public pages only).

Writes ledger/leaderboard_snapshot.json: for each benchmark page the URL, retrieval time, sha16 of the fetched
HTML and every listed row (rank, model, contact, score, std). build_numbers.py reads the first-place values
from this snapshot, so 'first place' means rank 1 on the page on the retrieval date.
"""
import hashlib, json, re, urllib.request
from datetime import datetime, timezone
from pathlib import Path

P = Path(__file__).resolve().parent
PAGES = {  # TDC benchmark name -> page slug
    "Caco2_Wang": "01caco2", "HIA_Hou": "02hia", "Pgp_Broccatelli": "03pgp", "Bioavailability_Ma": "04bioav",
    "Lipophilicity_AstraZeneca": "05lipo", "Solubility_AqSolDB": "06aqsol", "BBB_Martins": "07bbb", "PPBR_AZ": "08ppbr",
    "VDss_Lombardo": "09vdss", "CYP2C9_Veith": "10cyp2c9i", "CYP2D6_Veith": "11cyp2d6i", "CYP3A4_Veith": "12cyp3a4i",
    "CYP2C9_Substrate_CarbonMangels": "13cyp2c9s", "CYP2D6_Substrate_CarbonMangels": "14cyp2d6s",
    "CYP3A4_Substrate_CarbonMangels": "15cyp3a4s", "Half_Life_Obach": "16halflife", "Clearance_Hepatocyte_AZ": "17clhepa",
    "Clearance_Microsome_AZ": "18clmicro", "LD50_Zhu": "19ld50", "hERG": "20herg", "AMES": "21ames", "DILI": "22dili",
}
cell = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.S)
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s)).strip()
out = {"retrieved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "source": "https://tdcommons.ai/benchmark/admet_group/", "pages": {}}
for name, slug in PAGES.items():
    url = f"https://tdcommons.ai/benchmark/admet_group/{slug}/"
    html = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "paper-fetch/1.0"}), timeout=40).read()
    text = html.decode("utf-8", "ignore")
    rows, metric = [], None
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", text, re.S):
        cs = [clean(c) for c in cell.findall(tr)]
        if len(cs) >= 6 and cs[0].isdigit():
            m = re.match(r"([0-9.]+)\s*(?:±|&#177;|±)\s*([0-9.]+)", cs[-1].replace("&#177;", "±"))
            if m:
                rows.append({"rank": int(cs[0]), "model": cs[1], "contact": cs[2], "score": float(m.group(1)), "std": float(m.group(2))})
        elif len(cs) >= 6 and cs[0].lower() == "rank":
            metric = cs[-1]
    out["pages"][name] = {"url": url, "sha16": hashlib.sha256(html).hexdigest()[:16], "metric_header": metric, "n_rows": len(rows), "rows": rows}
    r1 = rows[0] if rows else None
    print(f"{name:34s} rows {len(rows):3d} metric {metric}  rank1: {r1['model'] if r1 else None} {r1['score'] if r1 else None}")
import sys
(P / (sys.argv[1] if len(sys.argv) > 1 else "ledger/leaderboard_snapshot.json")).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
