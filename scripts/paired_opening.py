"""Offline opening-bid comparison. Vary both opponents together, keeping their policy fixed across arms."""
import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from scripts import compare_landlord_variants as sim
from scripts.trial_wp_bid import hand_scores, outcome


# First call, challenge, counter-challenge. These are synthetic opponents.
PROFILES = {"standard": (.20, .40, .50), "active": (.10, .30, .50), "tight": (.30, .50, .60)}


def auction(scores, first, threshold, profile="standard"):
    our = (threshold, .40, .50)
    other = PROFILES[profile]
    caller = winner = None
    for offset in range(3):
        seat = (first + offset) % 3
        if caller is None:
            if scores[seat] > (our if seat == 0 else other)[0]:
                caller = winner = seat
        elif scores[seat] >= (our if seat == 0 else other)[1]:
            winner = seat
    if caller != winner and scores[caller] > (our if caller == 0 else other)[2]:
        winner = caller
    return winner


def select_deal(seed, first, threshold, profile="standard"):
    for attempt in range(32):
        # Each series owns a disjoint sequence of redeals, shared across policies.
        current = seed if not attempt else seed * 32 + attempt
        landlord = auction(hand_scores(current), (first + attempt) % 3, threshold, profile)
        if landlord is not None:
            return current, landlord, attempt
    raise RuntimeError(("too many redeals", seed))


def compare(seed, profile="standard"):
    first = seed % 3
    old = select_deal(seed, first, .20, profile)
    new = select_deal(seed, first, .10, profile)
    before = outcome(*old[:2])
    after = before if old == new else outcome(*new[:2])
    return seed, first, *old, *new, before, after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1450000)
    parser.add_argument("--deals", type=int, default=2400)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, default="standard")
    parser.add_argument("--configured-rules", action="store_true",
                        help="Use configured play rules. Random endgame search always stays off.")
    args = parser.parse_args()
    print(f"{args.profile=} {args.configured_rules=} {args.seed=} {args.deals=}", flush=True)
    run = partial(compare, profile=args.profile)
    if args.seed < 1 or not 0 < args.deals < args.seed * 31:
        parser.error("Choose positive, disjoint seed ranges")
    totals = Counter()
    with args.out.open("x", newline="", encoding="utf8") as stream, ProcessPoolExecutor(
            args.workers, initializer=sim.setup, initargs=("wp", args.configured_rules)) as pool:
        writer = csv.writer(stream)
        writer.writerow("seed first old_seed old_role old_redraw new_seed new_role new_redraw old_win new_win".split())
        for n, row in enumerate(pool.map(run, range(args.seed, args.seed+args.deals), chunksize=4), 1):
            writer.writerow(row)
            totals.update(dict(old=row[-2], new=row[-1], gain=int(row[-1] > row[-2]),
                               loss=int(row[-1] < row[-2])))
            if n % 100 == 0 or n == args.deals:
                stream.flush()
                print(n, totals, flush=True)


if __name__ == "__main__":
    main()
