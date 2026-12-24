"""Replay eligible archived last-card passes and verify the partner's actual next turn."""
import csv
import json
from copy import deepcopy
from pathlib import Path

from game.card_rules import CardRules
from scripts.farmer_replay import advance, deal, setup, sim
from scripts.validate_down_partner import decide


def eligible():
    with Path("logs/wp_review_114.jsonl").open(encoding="utf8") as f:
        for row in map(json.loads, f):
            history = row["history"]
            for turn in range(4, len(history), 3):
                if history[turn-1] or not history[turn-2] or sum(map(len, history[2:turn:3])) != 16:
                    continue
                states = deal(row["seed"])
                for i, move in enumerate(history[:turn]):
                    advance(states, i, move)
                st = states[1]
                legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
                if len(legal) > 1 and not any(len(m) == len(st.my_hand_env) for m in legal):
                    yield row["seed"], turn, states


def finish(states, start, guard):
    states = deepcopy(states)
    sim.ROUTER.partner_last_card = guard
    for turn in range(start, 162):
        st = states[turn % 3]
        dec = decide(states, turn, False, 1)
        if turn == start:
            first = dec
        if len(dec.cards_env) == len(st.my_hand_env):
            return first, int(turn % 3 != 0), turn-start
        advance(states, turn, dec.cards_env)
    raise RuntimeError("turn limit")


def main():
    setup()
    with Path("logs/partner_last_card.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow("seed turn before_source before_move before_win after_win before_ms after_ms".split())
        for seed, turn, states in eligible():
            sim.ROUTER.cache = {}
            sim.ROUTER.endgame_solver.sampling_seed = seed
            old, before, _ = finish(states, turn, False)
            new, after, elapsed = finish(states, turn, True)
            if new.source != "partner_last_card" or new.cards_env or elapsed != 1 or not after:
                raise ValueError((seed, turn, new, after, elapsed))
            writer.writerow([seed, turn+1, old.source, " ".join(old.cards_ranks) or "pass",
                             before, after, old.latency_ms, new.latency_ms])
            f.flush()
            print(seed, old.source, old.cards_ranks, before, after, flush=True)


if __name__ == "__main__":
    main()
