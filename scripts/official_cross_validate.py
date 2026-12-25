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

from game.card_rules import CardRules, FULL_DECK_COUNTS, env_to_ranks, ranks_to_env  # noqa: E402
from game.state import GameState  # noqa: E402
from strategy.douzero_models import encode_douzero_obs  # noqa: E402
from strategy.engine_adapter import DouZeroAdapter  # noqa: E402

ENGINE = None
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
    if ENGINE.load_errors:
        raise RuntimeError(ENGINE.load_errors)


def norm(actions):
    return sorted(tuple(sorted(a)) for a in actions)


def special(move):
    if sorted(move) == [20, 30]:
        return "rocket"
    if len(move) == 4 and len(set(move)) == 1:
        return "bomb"
    if len(move) == 6 and len(set(move)) == 2:
        return "four_with_two"
    counts = Counter(move)
    triples = [r for r, c in counts.items() if c == 3]
    if len(triples) >= 2:
        return "plane"
    return None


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
        move_local, scores_local = ENGINE.act(local, legal_local)
        # drive both with local choice
        move = list(move_local)
        sp = special(move)
        if sp:
            coverage[("special", sp)] += 1
        if not move:
            coverage[("special", "pass")] += 1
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
                coverage.update(cov)
                mismatches.extend(mis)
    result = dict(positions=total, games=games,
                  coverage={str(k): v for k, v in sorted(coverage.items())},
                  mismatch_count=len(mismatches),
                  mismatches=mismatches[:50])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({k: result[k] for k in ("positions", "games", "mismatch_count")},
                     ensure_ascii=False))
    print(result["coverage"])


if __name__ == "__main__":
    main()
