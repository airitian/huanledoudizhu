"""Screen first-call thresholds using recorded WP landlord outcomes and paired redeals.

Assume one challenge, no re-rob. When we pass, the stronger opponent calls if
above 0.20. Only hands where someone calls and neither opponent robs can
compare both roles here. Keep the other hands out of the denominator.
"""
import argparse
import csv
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from game.card_rules import CardRules, FULL_DECK_COUNTS, env_to_ranks, ranks_to_env
from game.state import GameState
from scripts import compare_landlord_variants as sim
from scripts.farmer_replay import SEATS, deal
from scripts.replay_landlord_bombs import load_deals, play
from strategy.bid_double import compute_classic_hand_ev


def hand_scores(seed):
    deck = list(Counter(FULL_DECK_COUNTS).elements())
    random.Random(seed).shuffle(deck)
    return [compute_classic_hand_ev(ranks_to_env(deck[i:i+17])) for i in (0, 17, 34)]


def bid_case(seed, stress=False):
    scores = hand_scores(seed)
    opponent = 1 if scores[1] >= scores[2] else 2
    if stress:
        # Compare the same marginal hands across different opponent strengths.
        # Forced assignments here are scenarios, not predictions of who wins a bid.
        if not .1 < scores[0] <= .2:
            return None
    elif not .2 < scores[opponent] < .4:
        return None
    return scores[0], opponent, scores[opponent]


def outcome(seed, landlord):
    # Rotate the three 17-card packets, retaining seating order and the same bottom.
    states = deal(seed)
    bottom = states[0].bottom_cards_env
    hands = [st.my_hand_env for st in states]
    hands[0] = CardRules.subtract_cards(hands[0], bottom)
    states = [GameState() for _ in SEATS]
    for i, st in enumerate(states):
        hand = hands[(landlord+i) % 3] + (bottom if not i else [])
        if not st.initialize_round(env_to_ranks(hand), SEATS[-i], env_to_ranks(bottom)):
            raise ValueError((seed, st.desync_reason))
    sim.ROUTER.cache = {}
    result = play(seed, states=states)
    return int(bool(result["win"]) == (landlord == 0))


def compare(item):
    seed, expected, score, other, other_score = item
    farmer_win = outcome(seed, other)
    sim.ROUTER.cache = {}
    landlord_win = play(seed)["win"]
    if expected is not None and landlord_win != expected:
        raise ValueError(("baseline mismatch", seed))
    return seed, score, other, other_score, landlord_win, farmer_win


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--block-trial", type=Path)
    mode.add_argument("--stress-seed", type=int)
    parser.add_argument("--deals", type=int, default=5000)
    parser.add_argument("inputs", nargs="*", type=Path)
    args = parser.parse_args()
    stress = args.stress_seed is not None
    if stress:
        if args.inputs or args.deals < 1:
            parser.error("Supply a positive deal count and no prior CSVs for stress testing")
        records = [(s, None, "stress") for s in range(args.stress_seed, args.stress_seed+args.deals)]
    else:
        records = [(s, w, "screen") for s, w, _ in load_deals(args.inputs)]
        with args.block_trial.open(encoding="utf8") as stream:
            records.extend((int(r["seed"]), int(r["base"]), "validation") for r in csv.DictReader(stream))
    if len({r[0] for r in records}) != len(records):
        parser.error("duplicate deal")
    cases = {seed: group for seed, _, group in records}
    jobs = [(seed, win, *case) for seed, win, _ in records if (case := bid_case(seed, stress)) is not None]
    with args.out.open("x", newline="", encoding="utf8") as f, ProcessPoolExecutor(
            args.workers, initializer=sim.setup, initargs=("wp",)) as pool:
        writer = csv.writer(f)
        writer.writerow(["batch", "seed", "score", "other", "other_score", "call", "pass"])
        for n, row in enumerate(pool.map(compare, jobs, chunksize=4), 1):
            writer.writerow([cases[row[0]], *row])
            if n % 100 == 0 or n == len(jobs):
                print(n, len(jobs), flush=True)
                f.flush()


if __name__ == "__main__":
    main()
