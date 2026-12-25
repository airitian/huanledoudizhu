"""Decompose D-vs-B bidding gain by final-deal / identity change.

Reads the split auction CSV parts. Categories per profile:
same final deal & same landlord, same deal different landlord,
different final deal (redeal path diverged).
"""
import csv
import glob
import json
from pathlib import Path


def load(pattern):
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf8") as fh:
            rows.extend(csv.DictReader(fh))
    return rows


def main():
    rows = load("artifacts/audit_v2/auction_8000000_20000.part*.csv")
    out = {"rows": len(rows), "by_profile": {}}
    for profile in ("standard", "active", "tight"):
        cats = {}
        for r in rows:
            b = f"{profile}__B_current"
            d = f"{profile}__D_first_only"
            if r[b + "_deal_seed"] != r[d + "_deal_seed"]:
                cat = "different_final_deal"
            elif r[b + "_landlord"] != r[d + "_landlord"]:
                cat = "same_deal_identity_changed"
            else:
                cat = "same_deal_same_landlord"
            c = cats.setdefault(cat, dict(n=0, b_wins=0, d_wins=0, net=0))
            c["n"] += 1
            c["b_wins"] += int(r[b + "_win"])
            c["d_wins"] += int(r[d + "_win"])
            c["net"] += int(r[d + "_win"]) - int(r[b + "_win"])
        for c in cats.values():
            c["b_rate"] = round(c["b_wins"] / c["n"], 4)
            c["d_rate"] = round(c["d_wins"] / c["n"], 4)
        out["by_profile"][profile] = cats
    Path("artifacts/stage8/bidding_gain_decompose.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
