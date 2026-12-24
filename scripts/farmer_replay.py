"""Offline paired farmer experiments. Run from the project with python -m scripts.farmer_replay."""
import argparse
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from game.card_rules import CardRules, FULL_DECK_COUNTS, env_to_ranks
from game.state import GameState
from scripts import run_legacy_wp_paired as sim
from strategy.control import bomb

SEATS = ("me", "right", "left")
ROLES = ("landlord", "down", "up")


def setup():
    import torch
    torch.set_num_threads(1)
    sim.setup("wp")


def deal(seed):
    deck = list(Counter(FULL_DECK_COUNTS).elements())
    random.Random(seed).shuffle(deck)
    states = [GameState() for _ in SEATS]
    for i, st in enumerate(states):
        hand = deck[17*i:17*i+17] + (deck[51:] if not i else [])
        if not st.initialize_round(hand, SEATS[-i], deck[51:]):
            raise ValueError(st.desync_reason)
    return states


def advance(states, turn, move):
    ranks = env_to_ranks(move)
    for i, st in enumerate(states):
        if not st.record_play(SEATS[(turn-i) % 3], ranks):
            raise ValueError(st.desync_reason)


def alternatives(st, legal, move):
    """One-action counterfactuals only. No access to either other seat's hand."""
    rival = st.get_rival_move_env()
    ld = st.num_cards_left[st.landlord_seat]
    mate = st.num_cards_left["right" if st.my_role == "landlord_down" else "left"]
    if len(legal) < 2 or len(move) == len(st.my_hand_env):
        return
    ranked = None

    def best(predicate):
        nonlocal ranked
        if ranked is None:
            ranked = sim.ROUTER.predict(st, legal, rank=True)
        return next((m for m, _ in ranked if predicate(m)), None)

    if bomb(move):
        yield ("rocket" if len(move) == 2 else "quad"), best(lambda m: not bomb(m))
    elif any(bomb(m) for m in legal) and ld <= 5:
        yield "try_bomb", best(bomb)
    if rival and st.is_teammate_leading():
        if not move:
            yield "take_partner", best(lambda m: m and not bomb(m))
        elif [] in legal:
            yield "yield_partner", []
    elif rival and ld <= 6:
        if not move:
            yield "cover", best(lambda m: m and not bomb(m))
        elif not bomb(move) and [] in legal:
            yield "pass", []
    elif not rival and mate in (1, 2):
        feeds = [m for m in legal if len(m) == mate and not bomb(m)]
        if feeds:
            yield "feed", min(feeds)
    if not rival and ld <= 5 and len(move) == ld:
        yield "change_size", best(lambda m: m and len(m) != ld and not bomb(m))


def play(seed, prefix=(), inspect=False):
    states = deal(seed)
    history, checks, used = [], {}, Counter()
    for turn in range(162):
        actor = turn % 3
        st = states[actor]
        legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
        if turn < len(prefix):
            move = prefix[turn]
        else:
            dec = sim.ROUTER.decide_play(st)
            if dec.source == "rule_fallback":
                raise RuntimeError((seed, turn, dec.note))
            move = dec.cards_env
            if inspect and actor:
                role = ROLES[actor]
                if bomb(move):
                    used[role + ("_rocket" if len(move) == 2 else "_quad")] += 1
                for tag, alt in alternatives(st, legal, move):
                    if alt is None or move == alt:
                        continue
                    # One latest decision per category and seat, all actual bomb plays.
                    key = (role, tag, turn if tag in ("quad", "rocket") else None)
                    checks[key] = dict(role=role, tag=tag, turn=turn, action=move, alt=alt,
                                       hand=st.my_hand_env.copy(), rival=st.get_rival_move_env(),
                                       ld=st.num_cards_left[st.landlord_seat],
                                       mate=st.num_cards_left[SEATS[actor]], source=dec.source)
        if not CardRules.is_legal_move(move, legal):
            raise ValueError((seed, turn, move))
        history.append(move)
        if len(move) == len(st.my_hand_env):
            return dict(seed=seed, win=int(actor != 0), history=history, used=used,
                        checks=list(checks.values()))
        advance(states, turn, move)
    raise RuntimeError("turn limit")


def replay(seed):
    sim.ROUTER.cache = {}
    base = play(seed, inspect=True)
    for check in base["checks"]:
        prefix = base["history"][:check["turn"]] + [check["alt"]]
        branch = play(seed, prefix)
        check["win"] = branch["win"]
        check["tail"] = branch["history"][len(prefix):]
    return base


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1140000)
    p.add_argument("--deals", type=int, default=600)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with a.out.open("x", encoding="utf8") as f, ProcessPoolExecutor(a.workers, initializer=setup) as pool:
        wins = 0
        for n, row in enumerate(pool.map(replay, range(a.seed, a.seed+a.deals)), 1):
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
            wins += row["win"]
            if n % 25 == 0 or n == a.deals:
                f.flush()
                print(n, wins, flush=True)


if __name__ == "__main__":
    main()
