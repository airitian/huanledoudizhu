"""Stage-6: seat 0 pure DouZero WP vs different-strength opponents.

Fixed landlord seat strata, same deals for every opponent type. Opponent
types are reported separately and never pooled across conditions:
- rule: both opponents use the local rule fallback policy
- adp: both opponents use DouZero ADP weights
- wp: both opponents use DouZero WP weights (mirror baseline)
- mixed_adp_rule: next seat ADP, previous seat rule
Weights are identified by SHA256 in the summary.
"""
import argparse
import csv
import hashlib
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from game.card_rules import CardRules, FULL_DECK_COUNTS, env_to_ranks
from game.state import GameState
from strategy.engine_adapter import DouZeroAdapter
from strategy.rule_fallback import choose_rule_move

ENGINES = {}
TYPES = ("rule", "adp", "wp", "mixed_adp_rule", "resnet", "mixed_resnet_wp")
ROLE_OF_SEAT0 = {0: "landlord", 2: "landlord_down", 1: "landlord_up"}


def setup():
    torch.set_num_threads(1)
    for name in ("WP", "ADP"):
        paths = {r: f"models/douzero_official/douzero_{name}/{r}.ckpt"
                 for r in ("landlord", "landlord_up", "landlord_down")}
        engine = DouZeroAdapter(paths, device="cpu")
        if engine.load_errors:
            raise RuntimeError(engine.load_errors)
        ENGINES[name.lower()] = engine
    paths = {r: f"models/resnet_fullauto/resnet_{r}.ckpt"
             for r in ("landlord", "landlord_up", "landlord_down")}
    engine = DouZeroAdapter(paths, device="cpu")
    if engine.load_errors:
        raise RuntimeError(engine.load_errors)
    ENGINES["resnet"] = engine


def policy_for(opponent_type, actor):
    if opponent_type == "mixed_adp_rule":
        return "adp" if actor == 1 else "rule"
    if opponent_type == "mixed_resnet_wp":
        return "resnet" if actor == 1 else "wp"
    return opponent_type


def play(seed, landlord, opponent_type):
    deck = [r for r, c in FULL_DECK_COUNTS.items() for _ in range(c)]
    random.Random(seed).shuffle(deck)
    hands = [deck[i:i + 17] for i in (0, 17, 34)]
    bottom = deck[51:]
    seats = ("me", "right", "left")
    states = [GameState() for _ in range(3)]
    for i, st in enumerate(states):
        cards = hands[i] + bottom if i == landlord else hands[i]
        if not st.initialize_round(cards, seats[(landlord - i) % 3], bottom):
            raise RuntimeError(st.desync_reason)
    for turn in range(162):
        actor = (landlord + turn) % 3
        st = states[actor]
        legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
        policy = "wp" if actor == 0 else policy_for(opponent_type, actor)
        if policy == "rule":
            mate_left = 17
            if st.my_role in ("landlord_up", "landlord_down"):
                mate_seat = st.role_to_seat["landlord_down" if st.my_role == "landlord_up" else "landlord_up"]
                mate_left = st.num_cards_left[mate_seat]
            opp_left = min(st.num_cards_left[s] for s in ("left", "right")
                           if st.seat_to_role[s] == "landlord") if st.my_role != "landlord" else min(
                               st.num_cards_left["left"], st.num_cards_left["right"])
            move = choose_rule_move(st.my_hand_env, legal, st.my_role,
                                    st.is_teammate_leading(), opp_left, mate_left)
        else:
            move = ENGINES[policy].act(st.to_douzero_infoset(), legal)[0]
        if not CardRules.is_legal_move(move, legal):
            raise RuntimeError((seed, landlord, opponent_type, turn, move))
        if len(move) == len(st.my_hand_env):
            return int((actor == landlord) == (landlord == 0)), turn + 1
        ranks = env_to_ranks(move)
        for i, ob in enumerate(states):
            if not ob.record_play(seats[(actor - i) % 3], ranks, source="stage6"):
                raise RuntimeError(ob.desync_reason)
    raise RuntimeError(("turn limit", seed, landlord, opponent_type))


def compare(job):
    seed, types = job
    rows = []
    for landlord in (0, 2, 1):
        row = {"seed": seed, "landlord_seat": landlord, "seat0_role": ROLE_OF_SEAT0[landlord]}
        for t in types:
            win, turns = play(seed, landlord, t)
            row[t + "_win"] = win; row[t + "_turns"] = turns
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deals", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=6300000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--types", nargs="+", choices=TYPES, default=list(TYPES))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["seed", "landlord_seat", "seat0_role"]
    for t in args.types:
        fields += [t + "_win", t + "_turns"]
    rows = []; start = time.monotonic()
    with args.out.open("x", newline="", encoding="utf8") as f, ProcessPoolExecutor(
            args.workers, initializer=setup) as pool:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        jobs = ((s, tuple(args.types)) for s in range(args.seed, args.seed + args.deals))
        for n, deal_rows in enumerate(pool.map(compare, jobs, chunksize=2), 1):
            for row in deal_rows:
                writer.writerow(row); rows.append(row)
            if n % 250 == 0 or n == args.deals:
                f.flush(); print(n, "/", args.deals, round(time.monotonic() - start, 1), flush=True)
    hashes = {}
    for name in ("WP", "ADP"):
        for r in ("landlord", "landlord_up", "landlord_down"):
            path = Path(f"models/douzero_official/douzero_{name}/{r}.ckpt")
            hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    summary = dict(seed=args.seed, deals=args.deals, types=args.types,
                   seconds=round(time.monotonic() - start, 1), weights_sha256=hashes, by_role={})
    for role in ("landlord", "landlord_down", "landlord_up"):
        subset = [r for r in rows if r["seat0_role"] == role]
        summary["by_role"][role] = {
            t: dict(n=len(subset), seat0_wins=sum(r[t + "_win"] for r in subset),
                    seat0_rate=round(sum(r[t + "_win"] for r in subset) / len(subset), 4))
            for t in args.types}
    with args.out.with_suffix(".summary.json").open("x", encoding="utf8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
