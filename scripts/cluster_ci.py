"""Cluster-bootstrap CI for pooled paired comparisons.

The same deal is played in three role strata, so pooled rows are not
independent. Resample whole deals (clusters of 3 role rows) with
replacement and recompute the pooled win-rate difference.
"""
import argparse
import csv
import json
import numpy as np
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--base", default="B_pure")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()
    rows = list(csv.DictReader(args.csv.open(encoding="utf8")))
    by_seed = defaultdict(list)
    for r in rows:
        by_seed[r["seed"]].append(r)
    seeds = sorted(by_seed)
    rng = np.random.default_rng(args.seed)
    out = {}
    for arm in args.arms:
        cluster_gain = np.array([
            sum(int(r[arm + "_win"]) - int(r[args.base + "_win"]) for r in by_seed[s])
            for s in seeds], dtype=float)
        cluster_n = np.array([len(by_seed[s]) for s in seeds], dtype=float)
        idx = rng.integers(0, len(seeds), size=(args.boot, len(seeds)))
        diffs = 100 * cluster_gain[idx].sum(axis=1) / cluster_n[idx].sum(axis=1)
        diffs.sort()
        observed = 100 * sum(int(r[arm + "_win"]) - int(r[args.base + "_win"])
                              for r in rows) / len(rows)
        out[arm] = dict(n_rows=len(rows), n_deals=len(seeds),
                        delta_pp=round(observed, 3),
                        cluster_ci95_pp=[round(diffs[int(0.025 * args.boot)], 3),
                                         round(diffs[int(0.975 * args.boot)], 3)])
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
