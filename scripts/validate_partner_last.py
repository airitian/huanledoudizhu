"""Validate only the last-card pass on fresh deals. Start a branch at its first use."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

from scripts.farmer_replay import advance, deal, setup, sim
from scripts.validate_down_partner import decide


def compare(seed):
    states = deal(seed)
    sim.ROUTER.cache = {}
    sim.ROUTER.endgame_solver.sampling_seed = seed
    triggered = 0
    old_move = old_source = ""
    for turn in range(162):
        actor = turn % 3
        sim.ROUTER.partner_last_card = (not triggered and actor == 1)
        dec = decide(states, turn, False, 1)
        if dec.source == "partner_last_card":
            triggered = turn+1
            branch = deepcopy(states)
            advance(branch, turn, dec.cards_env)
            last = decide(branch, turn+1, False, 1)
            if dec.cards_env or branch[2].get_rival_move_env() or len(last.cards_env) != 1 or len(branch[2].my_hand_env) != 1:
                raise RuntimeError((seed, turn, last))
            sim.ROUTER.partner_last_card = False
            dec = decide(states, turn, False, 1)
            old_move = " ".join(dec.cards_ranks) or "pass"
            old_source = dec.source
        if len(dec.cards_env) == len(states[actor].my_hand_env):
            base = int(actor != 0)
            return seed, base, 1 if triggered else base, triggered, old_move, old_source
        advance(states, turn, dec.cards_env)
    raise RuntimeError("turn limit")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1230000)
    p.add_argument("--deals", type=int, default=1200)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with a.out.open("x", encoding="utf8", newline="") as f, ProcessPoolExecutor(a.workers, initializer=setup) as pool:
        writer = csv.writer(f)
        writer.writerow("seed base guard turn old_move old_source".split())
        hits = gained = 0
        for i, row in enumerate(pool.map(compare,range(a.seed,a.seed+a.deals)),1):
            writer.writerow(row)
            hits += int(row[3] != 0)
            gained += row[2]-row[1]
            if i % 100 == 0 or i == a.deals:
                f.flush()
                print(i, hits, gained, flush=True)


if __name__ == "__main__":
    main()
