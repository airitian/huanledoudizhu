"""Stage-3 paired comparison: official vs pure WP vs modified router.

Same shuffled deal and landlord seat in every arm. Seat 0 is the tested
player (role stratum: landlord / landlord_down / landlord_up); the other
two seats always play local pure DouZero WP. Only seat 0 changes:

- A_official: official kwai/DouZero legal moves + feature encoding
  (reimplemented in scripts.audit_official_parity), WP argmax.
- B_pure: local legal moves + local encoding, WP argmax, no router rules.
- C_modified_no_endgame: seat 0 uses the configured StrategyRouter with
  the random endgame solver disabled.
- D_modified_full: seat 0 uses the full configured router incl. endgame.
- E_legacy_pure: like B, but seat 0's infoset uses the pre-fix
  last_move_dict semantics (pass does not overwrite), quantifying that bug.

Endgame solver sampling seed is fixed to the deal seed for reproducibility
(formal play leaves it time-based). Outcomes are seat-0 camp wins.
Simulated win rate only: no bidding, vision, clicking or real opponents.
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

import numpy as np
import torch

from game.card_rules import CardRules, FULL_DECK_COUNTS, env_to_ranks
from game.state import GameState
from scripts.audit_official_parity import official_encode, official_legal
from scripts.compare_classic import OfflineRouter
from strategy.control import bomb
from utils.config_loader import load_config

ROUTER = None
ARMS = ("A_official", "B_pure", "C_modified_no_endgame", "D_modified_full", "E_legacy_pure",
        "C_no_teammate", "C_no_partner_last", "C_no_pressure_cover", "C_no_bomb_exit_two",
        "B_plus_teammate_only", "B_plus_rules_no_teammate",
        "R_no_pressure_cover", "R_no_bomb_exit_two", "R_partner_last_only", "F_candidate", "F_candidate_endgame",
        "R_exit_only", "R_bomb_two_only", "R_pressure_cover_only", "G_candidate", "G_candidate_endgame",
        "R_pressure_only", "R_cover_only", "R_bomb_only", "R_two_only")
# Router flag overrides for ablation arms (seat 0 only, endgame off).
_ALL_RULES = dict(teammate_protection=True, partner_last_card=True, pressure_review=True,
                  cover_finish=True, bomb_control=True, exit_guard=True, two_turn_finish=True)
ARM_FLAGS = {
    "C_modified_no_endgame": dict(_ALL_RULES),
    "D_modified_full": dict(_ALL_RULES),
    "C_no_teammate": dict(_ALL_RULES, teammate_protection=False),
    "C_no_partner_last": dict(_ALL_RULES, partner_last_card=False),
    "C_no_pressure_cover": dict(_ALL_RULES, pressure_review=False, cover_finish=False),
    "C_no_bomb_exit_two": dict(_ALL_RULES, bomb_control=False, exit_guard=False, two_turn_finish=False),
    "B_plus_teammate_only": dict(teammate_protection=True, partner_last_card=False,
                                 pressure_review=False, cover_finish=False, bomb_control=False,
                                 exit_guard=False, two_turn_finish=False),
    "B_plus_rules_no_teammate": dict(_ALL_RULES, teammate_protection=False, partner_last_card=False),
    "R_no_pressure_cover": dict(_ALL_RULES, teammate_protection=False, partner_last_card=False,
                                pressure_review=False, cover_finish=False),
    "R_no_bomb_exit_two": dict(_ALL_RULES, teammate_protection=False, partner_last_card=False,
                               bomb_control=False, exit_guard=False, two_turn_finish=False),
    "R_partner_last_only": dict(teammate_protection=False, partner_last_card=True,
                                pressure_review=False, cover_finish=False, bomb_control=False,
                                exit_guard=False, two_turn_finish=False),
    "F_candidate": dict(_ALL_RULES, teammate_protection=False),
    "F_candidate_endgame": dict(_ALL_RULES, teammate_protection=False),
    "R_exit_only": dict(dict(teammate_protection=False, partner_last_card=False, pressure_review=False, cover_finish=False, bomb_control=False, exit_guard=False, two_turn_finish=False), exit_guard=True),
    "R_bomb_two_only": dict(dict(teammate_protection=False, partner_last_card=False, pressure_review=False, cover_finish=False, bomb_control=False, exit_guard=False, two_turn_finish=False), bomb_control=True, two_turn_finish=True),
    "R_pressure_cover_only": dict(dict(teammate_protection=False, partner_last_card=False, pressure_review=False, cover_finish=False, bomb_control=False, exit_guard=False, two_turn_finish=False), pressure_review=True, cover_finish=True),
    "G_candidate": dict(dict(teammate_protection=False, partner_last_card=False, pressure_review=False, cover_finish=False, bomb_control=False, exit_guard=False, two_turn_finish=False), partner_last_card=True, pressure_review=True, cover_finish=True,
                        bomb_control=True, two_turn_finish=True),
    "R_pressure_only": dict(dict(teammate_protection=False, partner_last_card=False, pressure_review=False, cover_finish=False, bomb_control=False, exit_guard=False, two_turn_finish=False), pressure_review=True),
    "R_cover_only": dict(dict(teammate_protection=False, partner_last_card=False, pressure_review=False, cover_finish=False, bomb_control=False, exit_guard=False, two_turn_finish=False), cover_finish=True),
    "R_bomb_only": dict(dict(teammate_protection=False, partner_last_card=False, pressure_review=False, cover_finish=False, bomb_control=False, exit_guard=False, two_turn_finish=False), bomb_control=True),
    "R_two_only": dict(dict(teammate_protection=False, partner_last_card=False, pressure_review=False, cover_finish=False, bomb_control=False, exit_guard=False, two_turn_finish=False), two_turn_finish=True),
    "G_candidate_endgame": dict(dict(teammate_protection=False, partner_last_card=False, pressure_review=False, cover_finish=False, bomb_control=False, exit_guard=False, two_turn_finish=False), partner_last_card=True, pressure_review=True, cover_finish=True,
                        bomb_control=True, two_turn_finish=True),
}
ROLE_OF_SEAT0 = {0: "landlord", 2: "landlord_down", 1: "landlord_up"}


class CleanRouter(OfflineRouter):
    """Synchronous inference with an exact infoset-keyed prediction cache."""

    def predict(self, state, legal, rank=False, apply_rerank=True):
        info = state.to_douzero_infoset()
        key = (info["player_position"], tuple(info["player_hand_cards"]),
               tuple(info["other_hand_cards"]), tuple(info["last_move"]),
               tuple(tuple(info["played_cards"][r]) for r in ("landlord", "landlord_down", "landlord_up")),
               tuple(tuple(info["last_move_dict"][r]) for r in ("landlord", "landlord_down", "landlord_up")),
               tuple(info["num_cards_left_dict"][r] for r in ("landlord", "landlord_down", "landlord_up")),
               info["bomb_num"], tuple(tuple(m) for m in info["card_play_action_seq"]),
               tuple(tuple(m) for m in legal))
        if key not in self.cache:
            self.cache[key] = self.engine.rank_actions(info, legal)
        ranked = self.cache[key]
        return ranked if rank else ranked[0]


def setup():
    global ROUTER
    torch.set_num_threads(1)
    cfg = load_config("config").strategy
    cfg["timing"]["turn_hard_limit_s"] = 60.0
    ROUTER = CleanRouter(cfg)
    ROUTER.engine_timeout_s = 30.0
    ROUTER.cache = {}
    if not all(ROUTER.engine.is_ready(r) for r in ("landlord", "landlord_up", "landlord_down")):
        raise RuntimeError(ROUTER.engine_load_errors)


def official_move(state, rival):
    legal = official_legal(state.my_hand_env, rival)
    info = state.to_douzero_infoset()
    z, x = official_encode(info, legal)
    model = ROUTER.engine.models[state.my_role]
    with torch.inference_mode():
        values = model(torch.from_numpy(z), torch.from_numpy(x),
                       return_value=True)["values"].flatten().numpy()
    return list(legal[int(np.argmax(values))])


def play(seed, landlord, arm):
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
        st.legacy_last_move_dict = arm == "E_legacy_pure" and i == 0
    ROUTER.endgame_enabled = arm in ("D_modified_full", "F_candidate_endgame", "G_candidate_endgame")
    if arm in ARM_FLAGS:
        for flag, value in ARM_FLAGS[arm].items():
            setattr(ROUTER, flag, value)
    ROUTER.endgame_solver.sampling_seed = seed
    sources = Counter(); latencies = []; bombs = rockets = 0
    for turn in range(162):
        actor = (landlord + turn) % 3
        st = states[actor]
        rival = st.get_rival_move_env()
        legal = CardRules.generate_legal_moves(st.my_hand_env, rival)
        t0 = time.perf_counter()
        if actor == 0 and arm == "A_official":
            move = official_move(st, rival); source = "official_wp"
        elif actor == 0 and (arm == "D_modified_full" or arm in ARM_FLAGS):
            dec = ROUTER.decide_play(st); move = dec.cards_env; source = dec.source
        else:
            move = ROUTER.predict(st, legal)[0]; source = "pure_wp"
        if actor == 0:
            latencies.append((time.perf_counter() - t0) * 1000)
            sources[source] += 1
            if bomb(move):
                if len(move) == 2: rockets += 1
                else: bombs += 1
        check_legal = official_legal(st.my_hand_env, rival) if (actor == 0 and arm == "A_official") else legal
        if not CardRules.is_legal_move(move, check_legal):
            raise RuntimeError((seed, landlord, arm, turn, st.my_role, move))
        if len(move) == len(st.my_hand_env):
            win = int((actor == landlord) == (landlord == 0))
            return dict(win=win, turns=turn + 1, sources=dict(sources),
                        latencies=latencies, bombs=bombs, rockets=rockets)
        ranks = env_to_ranks(move)
        for i, ob in enumerate(states):
            if not ob.record_play(seats[(actor - i) % 3], ranks, source="stage3"):
                raise RuntimeError(ob.desync_reason)
    raise RuntimeError(("turn limit", seed, landlord, arm))


def compare(job):
    seed, arms = job
    rows = []
    for landlord in (0, 2, 1):
        row = {"seed": seed, "landlord_seat": landlord, "seat0_role": ROLE_OF_SEAT0[landlord],
               "_latencies": {}, "_sources": {}}
        for arm in arms:
            result = play(seed, landlord, arm)
            row[arm + "_win"] = result["win"]
            row[arm + "_turns"] = result["turns"]
            row[arm + "_bombs"] = result["bombs"]
            row[arm + "_rockets"] = result["rockets"]
            row["_latencies"][arm] = result["latencies"]
            row["_sources"][arm] = result["sources"]
        rows.append(row)
    return rows


def paired(rows, base, arm):
    n = len(rows)
    base_wins = sum(r[base + "_win"] for r in rows)
    arm_wins = sum(r[arm + "_win"] for r in rows)
    gain = sum(r[arm + "_win"] > r[base + "_win"] for r in rows)
    loss = sum(r[arm + "_win"] < r[base + "_win"] for r in rows)
    delta = (arm_wins - base_wins) / n if n else 0.0
    ci = None
    if n > 1 and min(gain, loss) >= 10:
        half = 1.96 * math.sqrt(((gain + loss) / n - delta ** 2) / (n - 1))
        ci = [round(100 * (delta - half), 3), round(100 * (delta + half), 3)]
    return dict(n=n, base_wins=base_wins, arm_wins=arm_wins,
                base_rate=round(base_wins / n, 4) if n else None,
                arm_rate=round(arm_wins / n, 4) if n else None,
                gain=gain, loss=loss, delta_pp=round(100 * delta, 3),
                approximate_ci95_pp=ci)


def latency_stats(values):
    if not values:
        return None
    arr = np.array(values)
    return dict(decisions=len(values), mean_ms=round(float(arr.mean()), 3),
                p95_ms=round(float(np.percentile(arr, 95)), 3),
                p99_ms=round(float(np.percentile(arr, 99)), 3),
                max_ms=round(float(arr.max()), 3),
                over_500ms=int((arr > 500).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deals", type=int, default=5000)
    p.add_argument("--seed", type=int, default=6200000)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.deals < 1 or args.seed < 0 or "B_pure" not in args.arms:
        p.error("positive --deals, non-negative --seed, B_pure arm required")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["seed", "landlord_seat", "seat0_role"]
    for arm in args.arms:
        fields += [arm + "_win", arm + "_turns", arm + "_bombs", arm + "_rockets"]
    rows = []; start = time.monotonic()
    with args.out.open("x", newline="", encoding="utf8") as f, ProcessPoolExecutor(
            args.workers, initializer=setup) as pool:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        jobs = ((s, tuple(args.arms)) for s in range(args.seed, args.seed + args.deals))
        for n, deal_rows in enumerate(pool.map(compare, jobs, chunksize=2), 1):
            for row in deal_rows:
                writer.writerow(row); rows.append(row)
            if n % 250 == 0 or n == args.deals:
                f.flush()
                print(n, "/", args.deals, "elapsed", round(time.monotonic() - start, 1), flush=True)
    comparisons = [("B_pure", a) for a in args.arms if a != "B_pure"]
    if "C_modified_no_endgame" in args.arms and "D_modified_full" in args.arms:
        comparisons.append(("C_modified_no_endgame", "D_modified_full"))
    summary = dict(seed=args.seed, deals=args.deals, arms=args.arms,
                   seconds=round(time.monotonic() - start, 1), by_role={}, pooled={},
                   latency={}, sources={}, bombs={})
    for role in ("landlord", "landlord_down", "landlord_up"):
        subset = [r for r in rows if r["seat0_role"] == role]
        summary["by_role"][role] = {f"{a}_vs_{b}": paired(subset, b, a) for b, a in comparisons}
    for b, a in comparisons:
        summary["pooled"][f"{a}_vs_{b}"] = paired(rows, b, a)
    for arm in args.arms:
        summary["latency"][arm] = latency_stats(
            [v for r in rows for v in r["_latencies"][arm]])
        counter = Counter()
        for r in rows:
            counter.update(r["_sources"][arm])
        summary["sources"][arm] = dict(counter)
        bomb_games = [r for r in rows if r[arm + "_bombs"] + r[arm + "_rockets"] > 0]
        summary["bombs"][arm] = dict(
            seat0_bombs=sum(r[arm + "_bombs"] for r in rows),
            seat0_rockets=sum(r[arm + "_rockets"] for r in rows),
            games_with_bomb_or_rocket=len(bomb_games),
            win_rate_in_those_games=round(
                sum(r[arm + "_win"] for r in bomb_games) / len(bomb_games), 4) if bomb_games else None)
    with args.out.with_suffix(".summary.json").open("x", encoding="utf8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
