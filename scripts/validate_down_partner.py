"""Evaluate a single farmer seat on fresh deals with its endgame solver active."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

from game.card_rules import CardRules
from scripts.farmer_replay import advance, deal, setup, sim
from strategy.control import RemainingCards


def decide(states, turn, review, seat):
    router = sim.ROUTER
    st = states[turn % 3]
    # Test our own seat with solver, keep opponents fast and deterministic.
    router.endgame_enabled = turn % 3 == seat
    router.cover_finish = True
    router.pressure_review = True
    router.down_partner_review = review and seat == 1
    router.up_partner_review = review and seat == 2
    dec = router.decide_play(st)
    legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
    if dec.source == "rule_fallback" or not CardRules.is_legal_move(dec.cards_env, legal):
        raise RuntimeError((turn, dec))
    return dec


def play(states, start, review, seat):
    branch = None
    for turn in range(start, 162):
        dec = decide(states, turn, review, seat)
        st = states[turn % 3]
        if (not review and branch is None and turn % 3 == seat
                and dec.source == "teammate_lead_protection"):
            # All preceding layers are identical. Reuse their result instead of
            # repeating a timed endgame search at this position.
            legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
            if seat == 2 and sim.ROUTER.exit_guard and st.num_cards_left["right"] <= 2:
                legal = RemainingCards(st).prevent_exit(st, legal)
            move = sim.ROUTER.predict(st, legal)[0]
            if move:
                if not CardRules.is_legal_move(move, legal):
                    raise RuntimeError((turn, move))
                changed = deepcopy(states)
                advance(changed, turn, move)
                branch = (changed, turn + 1)
        if len(dec.cards_env) == len(st.my_hand_env):
            return int(turn % 3 != 0), branch
        advance(states, turn, dec.cards_env)
    raise RuntimeError("turn limit")


def compare(job):
    seed, seat = job
    sim.ROUTER.cache = {}
    base, branch = play(deal(seed), 0, False, seat)
    if branch is None:
        return seed, base, base, 0
    after, _ = play(*branch, True, seat)
    return seed, base, after, branch[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1180000)
    p.add_argument("--role", choices=("down", "up"), default="down")
    p.add_argument("--deals", type=int, default=1200)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with a.out.open("x", newline="", encoding="utf8") as f, ProcessPoolExecutor(a.workers, initializer=setup) as pool:
        writer = csv.writer(f)
        writer.writerow(("seed", "base", a.role, "first_change_turn"))
        wins = [0, 0]
        jobs = ((s, 1 if a.role == "down" else 2) for s in range(a.seed, a.seed+a.deals))
        for i, row in enumerate(pool.map(compare, jobs), 1):
            writer.writerow(row)
            wins[0] += row[1]
            wins[1] += row[2]
            if i % 25 == 0 or i == a.deals:
                f.flush()
                print(i, wins, flush=True)


if __name__ == "__main__":
    main()
