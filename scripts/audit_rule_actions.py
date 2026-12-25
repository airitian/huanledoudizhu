"""Count retained-rule triggers and how often they change the model action.

Plays seat 0 with the configured router (G candidate) against pure WP,
and at every seat-0 decision also computes the pure WP argmax on the
same state. A rule "changes the action" when the router source is that
rule and its move differs from the model argmax.
"""
import argparse
import json
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import torch

from game.card_rules import CardRules, FULL_DECK_COUNTS, env_to_ranks
from game.state import GameState
from strategy.engine_adapter import DouZeroAdapter
from strategy.router import StrategyRouter
from utils.config_loader import load_config

ENGINE = ROUTER = None


def setup():
    global ENGINE, ROUTER
    torch.set_num_threads(1)
    paths = {r: f"models/douzero_official/douzero_WP/{r}.ckpt"
             for r in ("landlord", "landlord_up", "landlord_down")}
    ENGINE = DouZeroAdapter(paths, device="cpu")
    ROUTER = StrategyRouter(load_config("config").strategy)
    ROUTER.endgame_enabled = False


def play(job):
    seed, landlord = job
    deck = [r for r, c in FULL_DECK_COUNTS.items() for _ in range(c)]
    random.Random(seed).shuffle(deck)
    hands = [deck[i:i + 17] for i in (0, 17, 34)]
    bottom = deck[51:]
    seats = ("me", "right", "left")
    states = [GameState() for _ in range(3)]
    for i, st in enumerate(states):
        cards = hands[i] + bottom if i == landlord else hands[i]
        st.initialize_round(cards, seats[(landlord - i) % 3], bottom)
    sources, changed, latency = Counter(), Counter(), Counter()
    for turn in range(162):
        actor = (landlord + turn) % 3
        st = states[actor]
        legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
        if actor == 0:
            t0 = time.monotonic()
            decision = ROUTER.decide_play(st)
            latency[decision.source] += (time.monotonic() - t0) * 1000
            sources[decision.source] += 1
            model_move = ENGINE.act(st.to_douzero_infoset(), legal)[0]
            if sorted(decision.cards_env) != sorted(model_move):
                changed[decision.source] += 1
            move = decision.cards_env
        else:
            move = ENGINE.act(st.to_douzero_infoset(), legal)[0]
        if len(move) == len(st.my_hand_env):
            break
        ranks = env_to_ranks(move)
        for i, ob in enumerate(states):
            ob.record_play(seats[(actor - i) % 3], ranks, source="audit")
    return sources, changed, latency


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deals", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=6200000)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    jobs = [(s, landlord) for s in range(args.seed, args.seed + args.deals)
            for landlord in (0, 2, 1)]
    sources, changed, latency = Counter(), Counter(), Counter()
    with ProcessPoolExecutor(args.workers, initializer=setup) as pool:
        for s, c, lat in pool.map(play, jobs, chunksize=2):
            sources.update(s); changed.update(c); latency.update(lat)
    print(json.dumps({
        "deals": args.deals, "games": len(jobs),
        "sources": dict(sources), "changed_vs_model": dict(changed),
        "mean_latency_ms_by_source": {
            k: round(latency[k] / sources[k], 3) for k in sources},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
