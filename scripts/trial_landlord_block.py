"""Paired test of intercepting a farmer who has just gone down to one card."""
import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from game.card_rules import CardRules
from scripts import compare_landlord_variants as sim
from scripts.farmer_replay import advance, deal
from scripts.replay_landlord_bombs import play
from strategy.control import bomb


def compare(seed):
    router = sim.ROUTER
    router.cache = {}
    router.landlord_block_last = True
    states = deal(seed)
    history = []
    change = None
    for turn in range(162):
        st = states[turn % 3]
        decision = router.decide_play(st)
        move = decision.cards_env
        legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
        if decision.source == "rule_fallback" or not CardRules.is_legal_move(move, legal):
            raise ValueError((seed, turn, decision))
        if change is None and decision.note.startswith("landlord_block_last "):
            change = (turn, st.get_last_non_pass_seat(), int(bomb(move)), " ".join(map(str, move)))
        history.append(move)
        if len(move) == len(st.my_hand_env):
            win = int(turn % 3 == 0)
            break
        advance(states, turn, move)
    else:
        raise ValueError(("turn limit", seed))

    # The two policies are identical until the first overridden pass.
    if change is None:
        return seed, win, win, "", "", "", ""
    router.landlord_block_last = False
    base = play(seed, prefix=history[:change[0]])
    if base["history"][change[0]] != []:
        raise ValueError(("expected pass at divergence", seed))
    return seed, base["win"], win, *change


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--deals", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    totals = Counter()
    with args.out.open("x", newline="", encoding="utf8") as f, ProcessPoolExecutor(
            args.workers, initializer=sim.setup, initargs=("wp",)) as pool:
        writer = csv.writer(f)
        writer.writerow(["seed", "base", "block", "turn", "leader", "bomb", "move"])
        for n, row in enumerate(pool.map(compare, range(args.seed, args.seed+args.deals), chunksize=4), 1):
            writer.writerow(row)
            totals.update(dict(base=row[1], block=row[2], changed=int(row[3] != ""),
                               gained=int(row[2] > row[1]), lost=int(row[2] < row[1])))
            if n % 100 == 0 or n == args.deals:
                f.flush()
                print(n, totals, flush=True)


if __name__ == "__main__":
    main()
