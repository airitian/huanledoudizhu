"""Compare fixed farmer policies on unseen deals. Never modifies phone settings."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from game.card_rules import CardRules
from scripts.farmer_replay import advance, deal, setup, sim
from strategy.control import bomb

MODES = ("base", "down", "up", "both", "down_close", "up_feed", "up_press")


def choose(st, mode, router):
    down = st.my_role == "landlord_down"
    up = st.my_role == "landlord_up"
    router.down_partner_review = mode in ("down", "both")
    router.up_partner_review = mode in ("up", "both")
    router.pressure_review = mode == "up_press" and up
    dec = router.decide_play(st)
    if dec.source == "rule_fallback":
        raise RuntimeError(dec.note)
    move = dec.cards_env
    rival = st.get_rival_move_env()
    ld = st.num_cards_left[st.landlord_seat]
    if mode == "down_close" and down and rival and not move and ld <= 4 and not st.is_teammate_leading():
        legal = CardRules.generate_legal_moves(st.my_hand_env, rival)
        ranked = router.predict(st, legal, rank=True)
        for m, value in ranked:
            if m and not bomb(m) and ranked[0][1] - value <= 0.05:
                return m
    if mode == "up_feed" and up and not rival and dec.source == router.engine.name:
        mate = st.num_cards_left["left"]
        if mate in (1, 2) and ld > 2 and not bomb(move):
            legal = CardRules.generate_legal_moves(st.my_hand_env, [])
            feeds = [m for m in legal if len(m) == mate and not bomb(m) and m[0] < 14
                     and st.my_hand_env.count(m[0]) == mate]
            if feeds:
                return min(feeds)
    return move


def compare(job):
    seed, modes = job
    router = sim.ROUTER
    router.cache = {}
    # A given action history identifies a unique state within a fixed deal.
    memo = {}
    row = {"seed": seed}
    for mode in modes:
        states = deal(seed)
        path = ()
        for turn in range(162):
            actor = turn % 3
            st = states[actor]
            if path not in memo:
                memo[path] = choose(st, "base", router)
            move = memo[path]
            if ((actor == 1 and mode in ("down", "both", "down_close"))
                    or (actor == 2 and mode in ("up", "both", "up_press", "up_feed"))):
                move = choose(st, mode, router)
            if move != memo[path]:
                row[mode + "_changes"] = row.get(mode + "_changes", 0) + 1
            legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
            if not CardRules.is_legal_move(move, legal):
                raise ValueError((seed, mode, turn, move))
            if len(move) == len(st.my_hand_env):
                row[mode] = int(actor != 0)
                break
            advance(states, turn, move)
            path += (tuple(move),)
        else:
            raise RuntimeError("turn limit")
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--deals", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--variants", nargs="+", choices=MODES[1:], default=MODES[1:])
    a = p.parse_args()
    modes = ("base", *a.variants)
    fields = ["seed", *modes] + [m + "_changes" for m in a.variants]
    jobs = ((s, modes) for s in range(a.seed, a.seed + a.deals))
    with a.out.open("x", encoding="utf8", newline="") as f, ProcessPoolExecutor(a.workers, initializer=setup) as pool:
        writer = csv.DictWriter(f, fields, restval=0)
        writer.writeheader()
        wins = dict.fromkeys(modes, 0)
        for n, row in enumerate(pool.map(compare, jobs), 1):
            writer.writerow(row)
            for mode in modes:
                wins[mode] += row[mode]
            if n % 50 == 0 or n == a.deals:
                f.flush()
                print(n, wins, flush=True)


if __name__ == "__main__":
    main()
