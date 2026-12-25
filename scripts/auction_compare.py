"""Paired auction-threshold comparison with pure WP play for all seats.

Seat 0 uses a candidate (first_call, rob, re_rob) threshold triple;
opponents use a fixed profile. Same initial deal sequence and redeal
sequence for every arm. Outcomes are cached by (deal seed, landlord seat)
within a worker. Simulated cross-identity win rate only.
"""
import argparse
import csv
import json
import math
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from game.card_rules import CardRules, FULL_DECK_COUNTS, env_to_ranks
from game.state import GameState
from scripts.trial_wp_bid import hand_scores
from strategy.engine_adapter import DouZeroAdapter

ENGINE = None
CACHE = {}
PROFILES = {"standard": (0.20, 0.40, 0.50), "active": (0.10, 0.30, 0.50),
            "tight": (0.30, 0.50, 0.60)}


def setup():
    global ENGINE
    torch.set_num_threads(1)
    paths = {r: f"models/douzero_official/douzero_WP/{r}.ckpt"
             for r in ("landlord", "landlord_up", "landlord_down")}
    ENGINE = DouZeroAdapter(paths, device="cpu")
    if ENGINE.load_errors:
        raise RuntimeError(ENGINE.load_errors)


def auction(scores, first, ours, profile):
    """Return (winner, seat0_called, seat0_robbed, seat0_rerobbed)."""
    other = PROFILES[profile]
    caller = winner = None
    seat0_called = seat0_robbed = seat0_rerobbed = 0
    for offset in range(3):
        seat = (first + offset) % 3
        thresholds = ours if seat == 0 else other
        if caller is None:
            if scores[seat] > thresholds[0]:
                caller = winner = seat
                if seat == 0:
                    seat0_called = 1
        elif scores[seat] >= thresholds[1]:
            winner = seat
            if seat == 0:
                seat0_robbed = 1
    if caller is not None and caller != winner:
        thresholds = ours if caller == 0 else other
        if scores[caller] > thresholds[2]:
            winner = caller
            if caller == 0:
                seat0_rerobbed = 1
    return winner, seat0_called, seat0_robbed, seat0_rerobbed


def select_deal(seed, first, ours, profile):
    for attempt in range(32):
        current = seed if not attempt else seed * 32 + attempt
        landlord, called, robbed, rerobbed = auction(
            hand_scores(current), (first + attempt) % 3, ours, profile)
        if landlord is not None:
            return current, landlord, attempt, called, robbed, rerobbed
    raise RuntimeError(("too many redeals", seed))


def outcome(seed, landlord):
    key = (seed, landlord)
    if key in CACHE:
        return CACHE[key]
    deck = [r for r, c in FULL_DECK_COUNTS.items() for _ in range(c)]
    random.Random(seed).shuffle(deck)
    hands = [deck[i:i + 17] for i in (0, 17, 34)]
    bottom = deck[51:]
    seats = ("me", "right", "left")
    states = [GameState() for _ in range(3)]
    for i, st in enumerate(states):
        packet = hands[(landlord + i) % 3]
        cards = packet + bottom if i == 0 else packet
        # states[0] is landlord, states[1] down, states[2] up; seat0's camp
        # depends on which packet seat 0 holds, handled by caller mapping.
        if not st.initialize_round(cards, seats[-i], bottom):
            raise RuntimeError(st.desync_reason)
    result = None
    bombs = rockets = 0
    for turn in range(162):
        actor = turn % 3
        st = states[actor]
        legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
        move = ENGINE.act(st.to_douzero_infoset(), legal)[0]
        if len(move) == 4 and len(set(move)) == 1:
            bombs += 1
        elif sorted(move) == [20, 30]:
            rockets += 1
        if len(move) == len(st.my_hand_env):
            result = int(actor == 0)  # landlord camp win
            break
        ranks = env_to_ranks(move)
        for i, ob in enumerate(states):
            if not ob.record_play(seats[(actor - i) % 3], ranks, source="auction"):
                raise RuntimeError(ob.desync_reason)
    if result is None:
        raise RuntimeError(("turn limit", seed, landlord))
    CACHE[key] = (result, bombs, rockets)
    return CACHE[key]


def compare(job):
    seed, arms, profiles = job
    first = seed % 3
    row = {"seed": seed, "first": first}
    for profile in profiles:
        for name, thresholds in arms:
            deal_seed, landlord, redraw, called, robbed, rerobbed = select_deal(
                seed, first, thresholds, profile)
            landlord_win, bombs, rockets = outcome(deal_seed, landlord)
            seat0_win = landlord_win if landlord == 0 else 1 - landlord_win
            prefix = f"{profile}__{name}"
            row[prefix + "_win"] = seat0_win
            row[prefix + "_landlord"] = landlord
            row[prefix + "_redraw"] = redraw
            row[prefix + "_deal_seed"] = deal_seed
            row[prefix + "_called"] = called
            row[prefix + "_robbed"] = robbed
            row[prefix + "_rerobbed"] = rerobbed
            row[prefix + "_bombs"] = bombs
            row[prefix + "_rockets"] = rockets
    return row


def paired(rows, base, arm):
    n = len(rows)
    bw = sum(r[base + "_win"] for r in rows); aw = sum(r[arm + "_win"] for r in rows)
    gain = sum(r[arm + "_win"] > r[base + "_win"] for r in rows)
    loss = sum(r[arm + "_win"] < r[base + "_win"] for r in rows)
    delta = (aw - bw) / n
    ci = None
    if min(gain, loss) >= 10:
        half = 1.96 * math.sqrt(((gain + loss) / n - delta ** 2) / (n - 1))
        ci = [round(100 * (delta - half), 3), round(100 * (delta + half), 3)]
    return dict(n=n, base_wins=bw, arm_wins=aw, base_rate=round(bw / n, 4),
                arm_rate=round(aw / n, 4), gain=gain, loss=loss,
                delta_pp=round(100 * delta, 3), approximate_ci95_pp=ci)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deals", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=6400000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    ap.add_argument("--arm", action="append", required=True,
                    help="name:first,rob,rerob e.g. current:0.10,0.40,0.50")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    arms = []
    for spec in args.arm:
        name, values = spec.split(":")
        arms.append((name, tuple(float(v) for v in values.split(","))))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["seed", "first"]
    for profile in args.profiles:
        for name, _ in arms:
            fields += [f"{profile}__{name}_win", f"{profile}__{name}_landlord",
                       f"{profile}__{name}_redraw", f"{profile}__{name}_deal_seed",
                       f"{profile}__{name}_called", f"{profile}__{name}_robbed",
                       f"{profile}__{name}_rerobbed", f"{profile}__{name}_bombs",
                       f"{profile}__{name}_rockets"]
    rows = []; start = time.monotonic()
    with args.out.open("x", newline="", encoding="utf8") as f, ProcessPoolExecutor(
            args.workers, initializer=setup) as pool:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        jobs = ((s, tuple(arms), tuple(args.profiles))
                for s in range(args.seed, args.seed + args.deals))
        for n, row in enumerate(pool.map(compare, jobs, chunksize=2), 1):
            writer.writerow(row); rows.append(row)
            if n % 250 == 0 or n == args.deals:
                f.flush(); print(n, "/", args.deals, round(time.monotonic() - start, 1), flush=True)
    summary = dict(seed=args.seed, deals=args.deals, arms=dict(arms),
                   seconds=round(time.monotonic() - start, 1), by_profile={})
    base_name = arms[0][0]
    for profile in args.profiles:
        entry = {}
        for name, _ in arms:
            prefix = f"{profile}__{name}"
            roles = {}
            for landlord in (0, 1, 2):
                subset = [r for r in rows if r[prefix + "_landlord"] == landlord]
                roles[str(landlord)] = dict(
                    n=len(subset),
                    seat0_rate=round(sum(r[prefix + "_win"] for r in subset) / len(subset), 4)
                    if subset else None)
            entry[name] = dict(
                win_rate=round(sum(r[prefix + "_win"] for r in rows) / len(rows), 4),
                landlord_rate=round(sum(r[prefix + "_landlord"] == 0 for r in rows) / len(rows), 4),
                redraw_mean=round(sum(r[prefix + "_redraw"] for r in rows) / len(rows), 4),
                redraw_any_rate=round(sum(r[prefix + "_redraw"] > 0 for r in rows) / len(rows), 4),
                farmer_rate=round(sum(r[prefix + "_landlord"] != 0 for r in rows) / len(rows), 4),
                seat0_call_rate=round(sum(r[prefix + "_called"] for r in rows) / len(rows), 4),
                seat0_rob_rate=round(sum(r[prefix + "_robbed"] for r in rows) / len(rows), 4),
                seat0_rerob_rate=round(sum(r[prefix + "_rerobbed"] for r in rows) / len(rows), 4),
                bombs_per_game=round(sum(r[prefix + "_bombs"] for r in rows) / len(rows), 4),
                rockets_per_game=round(sum(r[prefix + "_rockets"] for r in rows) / len(rows), 4),
                by_landlord_seat=roles,
                vs_base=paired(rows, f"{profile}__{base_name}", prefix) if name != base_name else None)
        summary["by_profile"][profile] = entry
    with args.out.with_suffix(".summary.json").open("x", encoding="utf8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
