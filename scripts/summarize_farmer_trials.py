"""Audit the frozen farmer simulation batches and quantify paired changes."""
import csv
import json
from collections import Counter
from math import comb, sqrt
from pathlib import Path

LOGS = Path("experiments/farmer_history")


def read(name, first, count):
    with (LOGS / (name + ".csv")).open(encoding="utf8") as f:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    if [r["seed"] for r in rows] != list(range(first, first + count)):
        raise ValueError(f"Incomplete, duplicate or unordered deals in {name}")
    return rows


def pairs(rows, old, new):
    n = len(rows)
    a = sum(r[old] for r in rows)
    b = sum(r[new] for r in rows)
    gain = sum(r[old] == 0 and r[new] == 1 for r in rows)
    loss = sum(r[old] == 1 and r[new] == 0 for r in rows)
    k = gain + loss
    p = min(1., 2 * sum(comb(k, i) for i in range(min(gain, loss)+1)) / 2**k)
    return dict(n=n, before=a, after=b, gain=gain, loss=loss,
                delta_pp=round(100*(b-a)/n, 3), paired_exact_p=p)


def rate(wins, n):
    z = 1.959964
    p = wins / n
    mid = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return dict(wins=wins, n=n, pct=round(100*p, 2),
                wilson95_pct=[round(100*v, 2) for v in (mid-half, mid+half)])


def replay_stats(rows, paired):
    if [(r["seed"], r["win"], len(r["history"])) for r in rows] != [
            (r["seed"], r["wp"], r["wp_turns"]) for r in paired]:
        raise ValueError("Replay mismatch")
    events = [(r, c) for r in rows for c in r["checks"]]
    out = dict(checks=len(events), losses=sum(not r["win"] for r in rows),
               recoverable=len({r["seed"] for r,c in events if not r["win"] and c["win"]}),
               farmer_bombs=dict(sum((Counter(r["used"]) for r in rows), Counter())))
    for role, tag in sorted({(c["role"], c["tag"]) for _,c in events}):
        sample = [(r["win"], c["win"]) for r,c in events if (c["role"], c["tag"]) == (role, tag)]
        out[role+"_"+tag] = dict(n=len(sample), base_wins=sum(a for a,b in sample),
                                  gain=sample.count((0,1)), loss=sample.count((1,0)))
    return out


def main():
    original = read("hybrid_wp_router_paired", 1020000, 300)
    duplicate = read("hybrid_wp_router_paired_large", 1120000, 600)
    paired = read("legacy_wp_paired_large", 1140000, 600)
    screen = read("farmers_116", 1160000, 1000)
    # Duplicate arm contributes one WP observation per seed and no comparison.
    batches = [(original,"hybrid_wp"), (duplicate,"hybrid_wp"), (paired,"wp"), (screen,"base")]
    seeds = [r["seed"] for batch, _ in batches for r in batch]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Overlapping batches")
    wins = [sum(r[key] for r in batch) for batch, key in batches]
    result = dict(wp_batches=[rate(w,len(batch)) for w,(batch,_) in zip(wins,batches)],
                  wp_pool=rate(sum(wins),len(seeds)),
                  legacy_to_wp=pairs(paired,"legacy","wp"),
                  screening={m:pairs(screen,"base",m) for m in
                             ("down","up","both","up_press","up_feed","down_close")})
    for role in ("down", "up"):
        data = read(role+"_confirm_118", 1180000, 1200)
        result[role] = pairs(data,"base",role)
        result[role]["changed"] = sum(r["first_change_turn"] > 0 for r in data)
    with (LOGS/"wp_review_114.jsonl").open(encoding="utf8") as f:
        result["replay"] = replay_stats(list(map(json.loads,f)), paired)
    report = json.dumps(result, indent=2)
    (LOGS/"wp_farmer_metrics.json").write_text(report+"\n", encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
