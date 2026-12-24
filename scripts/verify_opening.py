"""Replay recorded auctions through the single-game bid handler with ideal detections."""
import argparse
import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from game.card_rules import FULL_DECK_COUNTS, env_to_ranks, ranks_to_env
from scripts.paired_opening import PROFILES
from scripts.summarize_opening import load_runs
from strategy.bid_double import BidDoubleEvaluator, BidRound
from utils.config_loader import load_config


PROMPTS = {stage: {k: SimpleNamespace(confidence=1.) for k in (stage, 'no_'+stage)}
           for stage in ('call', 'rob')}


def replay(seed, first, evaluators, actions):
    deck = list(Counter(FULL_DECK_COUNTS).elements())
    random.Random(seed).shuffle(deck)
    hands = [env_to_ranks(ranks_to_env(deck[i:i+17]))[::-1] for i in (0, 17, 34)]
    rounds = [BidRound() for _ in hands]

    def tap(seat, stage):
        book = rounds[seat]
        decision = book.propose(evaluators[seat], hands[seat], PROMPTS[stage])
        if decision is None:
            raise ValueError((seed, seat, stage, hands[seat]))
        book.commit(hands[seat], decision.action)
        if seat == 0:
            actions[decision.action] += 1
        return decision.action == stage

    caller = leader = None
    for seat in (first, (first + 1) % 3, (first + 2) % 3):
        if caller is None:
            if tap(seat, 'call'):
                caller = leader = seat
        elif tap(seat, 'rob'):
            leader = seat
    if caller != leader and tap(caller, 'rob'):
        leader = caller
    return leader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=PROFILES)
    parser.add_argument('paths', nargs='+', type=Path)
    args = parser.parse_args()
    cfg = load_config('config').strategy['bid_double']
    call, rob, rerob = PROFILES[args.profile]
    opponent = BidDoubleEvaluator(dict(cfg, call_threshold=call, rob_threshold=rob, rerob_threshold=rerob))
    pairs = load_runs(args.paths)
    for arm, me in [('old', BidDoubleEvaluator(dict(cfg, call_threshold=.20))), ('new', BidDoubleEvaluator(cfg))]:
        actions = Counter()
        for r in pairs:
            for attempt in range(r[arm + '_redraw'] + 1):
                seed = r['seed'] if not attempt else r['seed']*32 + attempt
                winner = replay(seed, (r['first'] + attempt) % 3, [me, opponent, opponent], actions)
                expected = r[arm + '_role'] if seed == r[arm + '_seed'] else None
                if winner != expected:
                    raise ValueError((seed, arm, winner, expected))
        print(args.profile, arm, me.call_th, len(pairs), 'matched', dict(actions), flush=True)


if __name__ == '__main__':
    main()
