"""Matched deals with a fixed seat. Compare pressure overrides, or the effect of rerobbing."""
import argparse
import csv
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from game.card_rules import FULL_DECK_COUNTS, ranks_to_env
from scripts import compare_classic as sim


def compare(job):
    seed, mode = job
    rng = random.Random(seed)
    deck = list(Counter(FULL_DECK_COUNTS).elements())
    while True:
        rng.shuffle(deck)
        hands = [deck[i:i+17] for i in (0, 17, 34)]
        bottom = deck[51:]
        if mode == "double":
            counts = Counter(ranks_to_env(hands[0]))
            if list(counts.values()).count(4) + int(20 in counts and 30 in counts) < 2:
                continue
        if mode == "rerob":
            if (sim.evaluator.decide_bid(hands[0], True, True).action != "rob"
                    or sim.evaluator.decide_bid(hands[1], True).action != "rob"):
                continue
        break
    sim.router.cache = {}
    sim.router.pressure_review = mode == "cover"
    sim.router.cover_finish = False
    landlord = 1 + seed % 2 if mode == "cover" else 1
    before = sim.play(hands, bottom, landlord, True, True)
    if mode == "rerob":
        sim.router.cache = {}
        after = sim.play(hands, bottom, 0, True, True)
        changes = 1
    elif mode == "cover":
        sim.router.cover_finish = True
        after = sim.play(hands, bottom, landlord, True, True, count_source="cover_finish")
        changes = after[2]
    else:
        sim.router.pressure_review = True
        after = sim.play(hands, bottom, 1, True, True, count_source="pressure_review")
        changes = after[2]
    return seed, before[0], after[0], before[1], after[1], changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["random", "double", "rerob", "cover"], required=True)
    parser.add_argument("--deals", type=int, default=1200)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow("seed before after bombs_before bombs_after overrides".split())
        jobs = ((i, args.mode) for i in range(args.seed, args.seed + args.deals))
        with ProcessPoolExecutor(args.workers, initializer=sim.setup) as pool:
            counts = Counter()
            for n, row in enumerate(pool.map(compare, jobs, chunksize=4), 1):
                writer.writerow(row)
                counts[row[1:3]] += 1
                counts["changed"] += int(row[5] > 0)
                if n % 100 == 0 or n == args.deals:
                    print(n, counts, flush=True)
                    f.flush()
