"""Paired continuations of the public small-joker decision. Run from the project root."""
import argparse
import csv
from pathlib import Path
from itertools import combinations
from collections import Counter

from game.card_rules import CardRules, env_to_ranks, ranks_to_env
from game.state import GameState
from scripts import compare_classic as sim


HISTORY = ("44455", "TTTJJ", "3333", "", "", "7777KJ", "8888KT", "99994J", "", "", "2", "", "X")
POOL = ranks_to_env(list("556666QQQKKA222"))
SEATS = ("me", "right", "left")


def states_for(landlord):
    rest = [ranks_to_env(list("DAAAQ")), CardRules.subtract_cards(POOL, landlord), landlord]
    states = [GameState() for _ in SEATS]
    for i, state in enumerate(states):
        played = [rank for move in HISTORY[(i+1) % 3::3] for rank in move]
        if not state.initialize_round(played + env_to_ranks(rest[i]), SEATS[(2-i) % 3]):
            raise ValueError(state.desync_reason)
    for t, action in enumerate(HISTORY):
        update(states, (2+t) % 3, list(action))
    return states


def update(states, actor, ranks):
    for i, st in enumerate(states):
        if not st.record_play(SEATS[(actor-i) % 3], ranks):
            raise ValueError(st.desync_reason)


def play(landlord, cover):
    sim.router.cover_finish = cover
    states = states_for(landlord)
    for t in range(60):
        actor = t % 3
        st = states[actor]
        legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
        move = sim.router.decide_play(st).cards_env if actor == 0 else sim.router.predict(st, legal)[0]
        if t == 0 and move != ([30] if cover else []):
            raise ValueError(move)
        if not CardRules.is_legal_move(move, legal):
            raise ValueError(move)
        if len(st.my_hand_env) == len(move):
            return int(actor != 2)
        update(states, actor, env_to_ranks(move))
    raise RuntimeError("turn limit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("logs/strategy_review/cover.csv"))
    args = parser.parse_args()
    sim.setup()
    weights = Counter(combinations(POOL, 8))
    print("unique hands", len(weights), "allocations", sum(weights.values()), flush=True)
    with args.out.open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow("landlord weight before after".split())
        wins = [0, 0]
        for hand, n in weights.items():
            sim.router.cache = {}
            pair = [play(list(hand), enabled) for enabled in (False, True)]
            writer.writerow([" ".join(env_to_ranks(hand)), n, *pair])
            wins = [a+n*b for a, b in zip(wins, pair)]
        print("weighted wins", wins)
