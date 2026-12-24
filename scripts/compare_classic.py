"""Paired comparison on identical shuffled deals. Run with python -m scripts.compare_classic."""
import argparse
import csv
import random
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from game.card_rules import CardRules, FULL_DECK_COUNTS, env_to_ranks
from game.state import GameState
from strategy.bid_double import BidDoubleEvaluator
from strategy.control import bomb
from strategy.router import StrategyRouter
from utils.config_loader import load_config
from strategy.candidate_reranker import choose_ranked_action


class OfflineRouter(StrategyRouter):
    """Synchronous inference. Share identical model inputs only within one deal and role."""
    def predict(self, state, legal, rank=False, apply_rerank=True):
        key = (tuple(tuple(e.cards_env) for e in state.play_history), tuple(map(tuple, legal)))
        if key not in self.cache:
            self.cache[key] = self.engine.rank_actions(state.to_douzero_infoset(), legal)
        ranked = self.cache[key]
        rerank_role = os.environ.get("DDZ_RERANK_ROLE", "")
        if (rank or not apply_rerank or not getattr(self, "use_reranker", False)
                or (rerank_role and state.my_role != rerank_role)):
            return ranked if rank else ranked[0]
        chosen = choose_ranked_action(state, ranked, margin=float(os.environ.get("DDZ_RERANK_MARGIN", "0.012")))
        return chosen[:2]

    def _call_engine_with_timeout(self, state, legal_moves, rank=False):
        return self.predict(state, legal_moves, rank)


def setup():
    global router, evaluator
    import torch
    torch.set_num_threads(1)
    cfg = load_config("config").strategy
    cfg["endgame"]["enabled"] = False
    router = OfflineRouter(cfg)
    # Offline ablations should not discard a valid model result because the
    # first process-local Torch call is cold. This does not alter mobile config.
    router.turn_hard_limit_s = 30.0
    router.pressure_review = False  # Preserve the original ablation baseline.
    router.cover_finish = False
    router.use_reranker = bool(int(os.environ.get("DDZ_RERANK", "0")))
    evaluator = BidDoubleEvaluator(cfg["bid_double"])
    if not all(router.engine.is_ready(r) for r in ("landlord", "landlord_up", "landlord_down")):
        raise RuntimeError(router.engine_load_errors)


def play(hands, bottom, landlord, control, guard, hold=False, count_source="bomb_finish"):
    router.bomb_control, router.exit_guard = control, guard
    router.hold_bombs = hold
    states = [GameState() for _ in range(3)]
    seats = ("me", "right", "left")
    for i, state in enumerate(states):
        cards = hands[i] + bottom if i == landlord else hands[i]
        if not state.initialize_round(cards, seats[(landlord-i) % 3], bottom):
            raise ValueError(state.desync_reason)
    bombs = lines = 0
    for t in range(162):
        actor = (landlord+t) % 3
        st = states[actor]
        legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
        if actor == 0:
            decision = router.decide_play(st)
            if decision.source == "rule_fallback":
                raise RuntimeError(decision.note)
            move = decision.cards_env
            bombs += int(bomb(move))
            lines += int(decision.source == count_source)
        else:
            # Opponents remain the unmodified DouZero baseline.
            move = router.predict(st, legal, apply_rerank=False)[0]
        if not CardRules.is_legal_move(move, legal):
            raise ValueError(move)
        if len(move) == len(st.my_hand_env):
            return int((actor == landlord) == (landlord == 0)), bombs, lines
        ranks = env_to_ranks(move)
        for i, observer in enumerate(states):
            if not observer.record_play(seats[(actor-i) % 3], ranks):
                raise ValueError(observer.desync_reason)
    raise RuntimeError("turn limit")


def compare(job):
    seed, competitive = job
    deck = [r for r, count in FULL_DECK_COUNTS.items() for _ in range(count)]
    random.Random(seed).shuffle(deck)
    hands = [deck[i:i+17] for i in (0, 17, 34)]
    bottom = deck[51:]
    bid = evaluator.decide_bid(hands[0])
    # Under no_call one of the two opponents takes the bottom. No counterbids.
    other = 1 + seed % 2
    take = bid.action == "call"
    if competitive:
        # Single challenge proxy: strongest opponent gets priority at rob_threshold.
        bids = {i: evaluator.decide_bid(hands[i], someone_called=True) for i in (1, 2)}
        other = max((other, 3-other), key=lambda i: bids[i].score)
        take = take and bids[other].action != "rob"
    router.cache = {}
    base = play(hands, bottom, other, False, False)
    if take:
        router.cache = {}
        landlord = 0
        bid_only = play(hands, bottom, landlord, False, False)
    else:
        landlord, bid_only = other, base
    with_bomb = play(hands, bottom, landlord, True, False)
    final = play(hands, bottom, landlord, True, True) if landlord == 1 else with_bomb
    held = play(hands, bottom, landlord, True, True, True)
    return (seed, other, bid.action, bid.score, base[0], bid_only[0], with_bomb[0],
            final[0], bid_only[1], with_bomb[1], final[1], final[2], landlord, held[0], held[1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deals", type=int, default=2400)
    p.add_argument("--seed", type=int, default=750000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--competitive", action="store_true")
    p.add_argument("--out", type=Path, default=Path("logs/paired_classic.csv"))
    args = p.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("seed other bid score base bid_only bomb guard bid_bombs bomb_bombs "
                         "guard_bombs lines landlord held held_bombs").split())
        seeds = ((n, args.competitive) for n in range(args.seed, args.seed + args.deals))
        with ProcessPoolExecutor(args.workers, initializer=setup) as pool:
            wins = [0]*4
            for n, row in enumerate(pool.map(compare, seeds, chunksize=4), 1):
                writer.writerow(row)
                wins = [a+b for a,b in zip(wins, row[4:8])]
                if n % 100 == 0 or n == args.deals:
                    print(n, "wins", wins, flush=True)
                    f.flush()


if __name__ == "__main__":
    main()
