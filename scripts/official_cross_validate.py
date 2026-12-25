"""Cross-validate local GameState against official kwai/DouZero GameEnv.

Official side uses the unmodified upstream code (pinned commit recorded
in the report) with its own GameEnv/InfoSet/get_obs. Local side uses
game.state.GameState + strategy encoder. Same initial deal and same
action history (local pure WP argmax) drive both; every position is
compared field by field. No local reimplementation on the official side.
"""
import argparse
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

OFFICIAL = os.environ.get("DOUZERO_OFFICIAL_SRC", "../douzero_official_src")
sys.path.insert(0, str(Path(OFFICIAL).resolve()))

from douzero.env.game import GameEnv  # noqa: E402
from douzero.env.env import get_obs  # noqa: E402
from douzero.env.move_detector import get_move_type  # noqa: E402
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location(
    "official_models", Path(OFFICIAL).resolve() / "douzero/dmc/models.py")
_om = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_om)
LandlordLstmModel, FarmerLstmModel = _om.LandlordLstmModel, _om.FarmerLstmModel

from game.card_rules import CardRules, FULL_DECK_COUNTS, env_to_ranks, ranks_to_env  # noqa: E402
from game.state import GameState  # noqa: E402
from strategy.douzero_models import encode_douzero_obs  # noqa: E402
from strategy.engine_adapter import DouZeroAdapter  # noqa: E402

ENGINE = None
OFFICIAL_MODELS = {}
TYPE_NAMES = {4:"bomb",5:"rocket",10:"plane_no_wing",
              11:"plane_single_wing",12:"plane_pair_wing",
              13:"four_with_two_singles",14:"four_with_two_pairs",15:"wrong"}
ROLES = ("landlord", "landlord_down", "landlord_up")  # turn order


class QueueAgent:
    def __init__(self):
        self.action = []

    def act(self, infoset):
        return self.action


def setup():
    global ENGINE
    torch.set_num_threads(1)
    paths = {r: f"models/douzero_official/douzero_WP/{r}.ckpt" for r in ROLES}
    ENGINE = DouZeroAdapter(paths, device="cpu")
    for r in ROLES:
        m = LandlordLstmModel() if r == "landlord" else FarmerLstmModel()
        m.load_state_dict(torch.load(paths[r], map_location="cpu"))
        m.eval()
        OFFICIAL_MODELS[r] = m
    if ENGINE.load_errors:
        raise RuntimeError(ENGINE.load_errors)


def norm(actions):
    return sorted(tuple(sorted(a)) for a in actions)


def special(move):
    return TYPE_NAMES.get(get_move_type(sorted(move))["type"])


def play(seed):
    deck = ranks_to_env([r for r, c in FULL_DECK_COUNTS.items() for _ in range(c)])
    random.Random(seed).shuffle(deck)
    packets = [deck[i:i + 17] for i in (0, 17, 34)]
    bottom = deck[51:]
    hands = {ROLES[i]: sorted(packets[i] + bottom) if i == 0 else sorted(packets[i])
             for i in range(3)}
    agents = {r: QueueAgent() for r in ROLES}
    env = GameEnv(agents)
    env.card_play_init({**hands, "three_landlord_cards": list(bottom)})
    seats = ("me", "right", "left")
    states = [GameState() for _ in range(3)]
    for i, st in enumerate(states):
        cards = packets[i] + bottom if i == 0 else packets[i]
        st.initialize_round(env_to_ranks(cards), seats[-i], env_to_ranks(bottom))
    mismatches, coverage = [], Counter()
    positions = 0
    for turn in range(162):
        actor = turn % 3
        role = ROLES[actor]
        off = env.game_infoset
        local = states[actor].to_douzero_infoset()
        legal_local = CardRules.generate_legal_moves(
            states[actor].my_hand_env, states[actor].get_rival_move_env())
        stage = "early" if turn < 15 else "mid" if turn < 35 else "late"
        coverage[(role, stage)] += 1
        positions += 1

        def cmp(field, a, b):
            if a != b:
                mismatches.append(dict(seed=seed, turn=turn, role=role,
                                       field=field, official=str(a)[:200],
                                       local=str(b)[:200]))

        cmp("player_position", off.player_position, local["player_position"])
        _off, _loc = set(norm(off.legal_actions)), set(norm(legal_local))
        if _off != _loc:
            mismatches.append(dict(seed=seed, turn=turn, role=role,
                                   field="legal_actions",
                                   official_only=[list(a) for a in sorted(_off - _loc)][:20],
                                   local_only=[list(a) for a in sorted(_loc - _off)][:20],
                                   hand=sorted(states[actor].my_hand_env),
                                   rival=sorted(states[actor].get_rival_move_env())))
        cmp("last_move", sorted(off.last_move), sorted(local["last_move"]))
        cmp("last_move_dict",
            {k: sorted(v) for k, v in off.last_move_dict.items()},
            {k: sorted(v) for k, v in local["last_move_dict"].items()})
        cmp("card_play_action_seq", [sorted(a) for a in off.card_play_action_seq],
            [sorted(a) for a in local["card_play_action_seq"]])
        cmp("other_hand_cards", sorted(off.other_hand_cards),
            sorted(local["other_hand_cards"]))
        cmp("num_cards_left_dict", off.num_cards_left_dict,
            local["num_cards_left_dict"])
        cmp("played_cards", {k: sorted(v) for k, v in off.played_cards.items()},
            {k: sorted(v) for k, v in local["played_cards"].items()})
        cmp("three_landlord_cards", sorted(off.three_landlord_cards),
            sorted(local["three_landlord_cards"]))
        cmp("bomb_num", off.bomb_num, local["bomb_num"])
        # model inputs: official get_obs vs local encoder, same legal order
        obs = get_obs(off)
        x_off, z_off = obs["x_batch"], obs["z_batch"]
        # local encoder expects infoset dict; feed official legal order
        z_loc, x_loc = encode_douzero_obs(local, [list(a) for a in off.legal_actions])
        if x_off.shape != x_loc.shape or not np.allclose(x_off, x_loc, atol=1e-6):
            mismatches.append(dict(seed=seed, turn=turn, role=role, field="x_batch",
                                   official=str(x_off.shape), local=str(x_loc.shape),
                                   max_diff=float(np.abs(x_off - x_loc).max())
                                   if x_off.shape == x_loc.shape else None))
        if z_off.shape != z_loc.shape or not np.allclose(z_off, z_loc, atol=1e-6):
            mismatches.append(dict(seed=seed, turn=turn, role=role, field="z_batch",
                                   official=str(z_off.shape), local=str(z_loc.shape),
                                   max_diff=float(np.abs(z_off - z_loc).max())
                                   if z_off.shape == z_loc.shape else None))
        # scores + choice on official legal order, both encodings
        with torch.no_grad():
            off_scores = OFFICIAL_MODELS[role](
                torch.from_numpy(z_off).float(),
                torch.from_numpy(x_off).float(),
                return_value=True)["values"].numpy().ravel()
            ranked_local = ENGINE.rank_actions(local, legal_local)
            loc_by_action = {tuple(sorted(a)): s for a, s in ranked_local}
            loc_scores = [loc_by_action.get(tuple(sorted(a)), 0.0)
                          for a in off.legal_actions]
            if len(legal_local) == 1:
                coverage[("single_legal_zero_score",)] += 1
        # align by action content (official legal order may contain dups)
        off_map, loc_map = {}, {}
        for a, s in zip(off.legal_actions, off_scores):
            off_map.setdefault(tuple(sorted(a)), s)
        for a, s in zip(off.legal_actions, loc_scores):
            loc_map.setdefault(tuple(sorted(a)), s)
        diffs = [abs(off_map[k] - loc_map[k]) for k in off_map]
        coverage[("score_max_abs_err",)] = max(
            coverage.get(("score_max_abs_err",), 0.0), max(diffs))
        coverage[("score_err_sum",)] = coverage.get(("score_err_sum",), 0.0) + sum(diffs)
        coverage[("score_n",)] = coverage.get(("score_n",), 0) + len(diffs)
        coverage[("dup_actions",)] = coverage.get(("dup_actions",), 0) + (
            len(off.legal_actions) - len(off_map))
        def topk(m, k):
            return [a for a, _ in sorted(m.items(), key=lambda kv: -kv[1])[:k]]
        if topk(off_map, 1) == topk(loc_map, 1):
            coverage[("top1_agree",)] += 1
        if set(topk(off_map, 3)) == set(topk(loc_map, 3)):
            coverage[("top3_agree",)] += 1
        ranked = sorted(off_map.values(), reverse=True)
        if len(ranked) > 1 and ranked[0] - ranked[1] < 1e-6:
            coverage[("tie_top",)] += 1
        move_local, scores_local = ENGINE.act(local, legal_local)
        if tuple(sorted(move_local)) == topk(off_map, 1)[0]:
            coverage[("choice_agree",)] += 1
        else:
            mismatches.append(dict(seed=seed, turn=turn, role=role,
                                   field="choice", official=list(topk(off_map,1)[0]),
                                   local=list(move_local),
                                   hand=sorted(states[actor].my_hand_env)))
        # drive both with local choice
        move = list(move_local)
        sp = special(move)
        if sp:
            coverage[("special", sp)] += 1
        if not move:
            coverage[("special", "pass")] += 1
            if len(off.card_play_action_seq) >= 1 and not off.card_play_action_seq[-1]:
                coverage[("special", "consecutive_pass")] += 1
        if not off.last_move:
            coverage[("special", "free_lead")] += 1
        if len(move) == len(states[actor].my_hand_env):
            break
        agents[role].action = list(move)
        env.step()
        ranks = env_to_ranks(move)
        for i, ob in enumerate(states):
            if not ob.record_play(seats[(actor - i) % 3], ranks, source="xval"):
                mismatches.append(dict(seed=seed, turn=turn, role=role,
                                       field="record_play", official="ok",
                                       local=ob.desync_reason))
                return positions, coverage, mismatches
    return positions, coverage, mismatches


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--positions", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=9000000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    total, coverage, mismatches, games = 0, Counter(), [], 0
    seed = args.seed
    while total < args.positions:
        batch = list(range(seed, seed + 30))
        seed += 30
        with ProcessPoolExecutor(args.workers, initializer=setup) as pool:
            for pos, cov, mis in pool.map(play, batch):
                total += pos
                games += 1
                for k, v in cov.items():
                    if k == ("score_max_abs_err",):
                        coverage[k] = max(coverage.get(k, 0.0), v)
                    else:
                        coverage[k] = coverage.get(k, 0) + v
                mismatches.extend(mis)
    result = dict(positions=total, games=games,
                  coverage={str(k): float(v) for k, v in sorted(coverage.items(), key=lambda kv: str(kv[0]))},
                  mismatch_count=len(mismatches),
                  mismatches=mismatches[:50])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({k: result[k] for k in ("positions", "games", "mismatch_count")},
                     ensure_ascii=False))
    print(result["coverage"])


if __name__ == "__main__":
    main()
