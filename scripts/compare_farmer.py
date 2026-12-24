"""Paired offline deals, one farmer changes policy. No bidding, vision or solver."""
import argparse
from collections import Counter
import random

from game.card_rules import CardRules, FULL_DECK_COUNTS, env_to_ranks
from game.state import GameState
from strategy.router import StrategyRouter
from utils.config_loader import load_config


def play(deal, farmer, router, old, cache):
    # Seat 0 is landlord. Each player sees only their own cards and public history.
    states = [GameState() for _ in range(3)]
    seats = ("me", "right", "left")
    for i, state in enumerate(states):
        if not state.initialize_round(deal[i], seats[-i]):
            raise ValueError(state.desync_reason)
    history = []
    for turn in range(162):
        i = turn % 3
        st = states[i]
        legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
        if i == farmer and old and [] in legal and st.is_teammate_leading():
            move = next((m for m in legal if len(m) == len(st.my_hand_env)), [])
        elif i == farmer and not old:
            decision = router.decide_play(st)
            if decision.source == "rule_fallback":
                raise RuntimeError(decision.note)
            move = decision.cards_env
        else:
            # Both other players use the same model in both branches.
            key = tuple(history)
            if key not in cache:
                cache[key] = router.engine.act(st.to_douzero_infoset(), legal)[0]
            move = cache[key]
        if not CardRules.is_legal_move(move, legal):
            raise ValueError(move)
        history.append(tuple(move))
        if len(move) == len(st.my_hand_env):
            return i != 0
        for j, observer in enumerate(states):
            if not observer.record_play(seats[(i-j) % 3], env_to_ranks(move)):
                raise ValueError(observer.desync_reason)
    raise RuntimeError("turn limit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deals", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args()
    cfg = load_config("config").strategy
    cfg["endgame"]["enabled"] = False
    router = StrategyRouter(cfg)
    if not all(router.engine.is_ready(r) for r in ("landlord", "landlord_up", "landlord_down")):
        raise RuntimeError("All three role weights required")
    results = Counter()
    for n in range(args.deals):
        deck = [rank for rank, count in FULL_DECK_COUNTS.items() for _ in range(count)]
        random.Random(args.seed + n).shuffle(deck)
        deal = deck[:20], deck[20:37], deck[37:]
        cache = {}
        farmer = 1 + n % 2
        old, new = (play(deal, farmer, router, legacy, cache) for legacy in (True, False))
        results[farmer, old, new] += 1
        if (n + 1) % 50 == 0 or n + 1 == args.deals:
            print("deals", n + 1, "seed", args.seed, "(seat, old win, new win)", dict(results), flush=True)


if __name__ == "__main__":
    main()
