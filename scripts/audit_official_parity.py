"""Parity audit against kwai/DouZero official inference semantics.

The official-side legal-move generation and feature encoding below are an
independent reimplementation from the public kwai/DouZero sources
(douzero/env/{game,env,move_generator,move_detector,move_selector}.py),
written for comparison only. Positions come from pure-WP self-play with a
fixed landlord. For each position we compare, local vs official:
legal action sets, x/z feature tensors, model scores (shared-history vs
full batch), and the argmax action. Legacy last_move_dict semantics
(pass does not overwrite) are also scored to quantify that difference.
"""
import argparse
import collections
import itertools
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from game.card_rules import CardRules, FULL_DECK_COUNTS, env_to_ranks
from game.state import GameState
from strategy.douzero_models import encode_douzero_obs
from utils.config_loader import load_config
from strategy.engine_adapter import create_engine_adapter

# ---------- official move generation (reimplemented) ----------
def _select(cards, n):
    return [list(c) for c in itertools.combinations(cards, n)]

class OfficialMoves:
    def __init__(self, cards):
        self.cards = list(cards)
        self.counts = collections.Counter(cards)
    def singles(self): return [[c] for c in set(self.cards)]
    def pairs(self): return [[c, c] for c, n in self.counts.items() if n >= 2]
    def triples(self): return [[c] * 3 for c, n in self.counts.items() if n >= 3]
    def bombs(self): return [[c] * 4 for c, n in self.counts.items() if n == 4]
    def rocket(self): return [[20, 30]] if 20 in self.cards and 30 in self.cards else []
    def _serial(self, ranks, min_len, repeat, repeat_num=0):
        ranks = sorted(set(ranks)); moves = []
        runs, start = [], 0
        for i in range(1, len(ranks) + 1):
            if i == len(ranks) or ranks[i] - ranks[i - 1] != 1:
                runs.append(ranks[start:i]); start = i
        for run in runs:
            lengths = [repeat_num] if repeat_num else range(min_len, len(run) + 1)
            for length in lengths:
                if length < min_len or length > len(run):
                    continue
                for i in range(len(run) - length + 1):
                    moves.append(sorted(run[i:i + length] * repeat))
        return moves
    def serial_single(self, n=0): return self._serial(self.cards, 5, 1, n)
    def serial_pair(self, n=0): return self._serial([c for c, k in self.counts.items() if k >= 2], 3, 2, n)
    def serial_triple(self, n=0): return self._serial([c for c, k in self.counts.items() if k >= 3], 2, 3, n)
    def type_3_1(self): return [t + s for s in self.singles() for t in self.triples() if s[0] != t[0]]
    def type_3_2(self): return [t + p for p in self.pairs() for t in self.triples() if p[0] != t[0]]
    def serial_3_1(self, n=0):
        out = []
        for s3 in self.serial_triple(n):
            rest = [c for c in self.cards if c not in set(s3)]
            out += [s3 + w for w in _select(rest, len(set(s3)))]
        return [k for k, _ in itertools.groupby(out)]
    def serial_3_2(self, n=0):
        out = []
        pair_ranks = sorted(c for c, k in self.counts.items() if k >= 2)
        for s3 in self.serial_triple(n):
            cand = [c for c in pair_ranks if c not in set(s3)]
            out += [sorted(s3 + w * 2) for w in _select(cand, len(set(s3)))]
        return out
    def type_4_2(self):
        out = []
        for fc in [c for c, k in self.counts.items() if k == 4]:
            out += [[fc] * 4 + w for w in _select([c for c in self.cards if c != fc], 2)]
        return [k for k, _ in itertools.groupby(out)]
    def type_4_22(self):
        out = []
        for fc in [c for c, k in self.counts.items() if k == 4]:
            cand = [c for c, k in self.counts.items() if c != fc and k >= 2]
            out += [[fc] * 4 + [w[0], w[0], w[1], w[1]] for w in _select(cand, 2)]
        return out
    def gen_moves(self):
        moves = []
        for fn in (self.singles, self.pairs, self.triples, self.bombs, self.rocket,
                   self.type_3_1, self.type_3_2, self.serial_single, self.serial_pair,
                   self.serial_triple, self.serial_3_1, self.serial_3_2,
                   self.type_4_2, self.type_4_22):
            moves += fn()
        return moves

def official_move_type(move):
    """(type, rank, len) following official move_detector."""
    move = sorted(move); size = len(move); counts = collections.Counter(move)
    if size == 0: return (0, None, 1)
    if size == 1: return (1, move[0], 1)
    if size == 2:
        if move[0] == move[1]: return (2, move[0], 1)
        if move == [20, 30]: return (5, None, 1)
        return (15, None, 1)
    if size == 3:
        return (3, move[0], 1) if len(counts) == 1 else (15, None, 1)
    if size == 4:
        if len(counts) == 1: return (4, move[0], 1)
        if len(counts) == 2 and (move[0] == move[1] == move[2] or move[1] == move[2] == move[3]):
            return (6, move[1], 1)
        return (15, None, 1)
    if all(move[i + 1] - move[i] == 1 for i in range(size - 1)):
        return (8, move[0], size)
    if size == 5:
        return (7, move[2], 1) if len(counts) == 2 else (15, None, 1)
    by_count = collections.Counter(counts.values())
    if size == 6 and by_count.get(4) == 1 and (by_count.get(2) == 1 or by_count.get(1) == 2):
        return (13, move[2], 1)
    if size == 8 and ((by_count.get(4) == 1 and by_count.get(2) == 2) or by_count.get(4) == 2):
        return (14, max(c for c, n in counts.items() if n == 4), 1)
    ranks = sorted(counts)
    cont = all(ranks[i + 1] - ranks[i] == 1 for i in range(len(ranks) - 1))
    if len(counts) == by_count.get(2) and cont:
        return (9, ranks[0], len(ranks))
    if len(counts) == by_count.get(3) and cont:
        return (10, ranks[0], len(ranks))
    if by_count.get(3, 0) >= 2:
        serial3 = sorted(c for c, n in counts.items() if n == 3)
        single = [c for c, n in counts.items() if n == 1]
        pair = [c for c, n in counts.items() if n == 2]
        if any(n not in (1, 2, 3) for n in counts.values()):
            return (15, None, 1)
        def is_cont(seq): return all(seq[i + 1] - seq[i] == 1 for i in range(len(seq) - 1))
        if is_cont(serial3):
            if len(serial3) == len(single) + len(pair) * 2:
                return (11, serial3[0], len(serial3))
            if len(serial3) == len(pair) and len(counts) == len(serial3) * 2:
                return (12, serial3[0], len(serial3))
        if len(serial3) == 4:
            if is_cont(serial3[1:]): return (11, serial3[1], 3)
            if is_cont(serial3[:-1]): return (11, serial3[0], 3)
    return (15, None, 1)

def official_legal(hand, rival):
    mg = OfficialMoves(hand)
    rtype, rrank, rlen = official_move_type(rival)
    if rtype == 0:
        return mg.gen_moves()
    gen = {1: mg.singles, 2: mg.pairs, 3: mg.triples, 4: mg.bombs,
           6: mg.type_3_1, 7: mg.type_3_2, 13: mg.type_4_2, 14: mg.type_4_22}
    if rtype in gen:
        moves = [m for m in gen[rtype]() if official_move_type(m)[1] > rrank]
    elif rtype == 8:
        moves = [m for m in mg.serial_single(rlen) if m[0] > rrank]
    elif rtype == 9:
        moves = [m for m in mg.serial_pair(rlen) if m[0] > rrank]
    elif rtype == 10:
        moves = [m for m in mg.serial_triple(rlen) if m[0] > rrank]
    elif rtype == 11:
        moves = [m for m in mg.serial_3_1(rlen)
                 if max(c for c, n in collections.Counter(m).items() if n == 3) >
                 max(c for c, n in collections.Counter(rival).items() if n == 3)]
    elif rtype == 12:
        moves = [m for m in mg.serial_3_2(rlen)
                 if max(c for c, n in collections.Counter(m).items() if n == 3) >
                 max(c for c, n in collections.Counter(rival).items() if n == 3)]
    else:
        moves = []
    if rtype not in (4, 5):
        moves += mg.bombs()
    if rtype != 5:
        moves += mg.rocket()
    moves.append([])
    return moves

# ---------- official feature encoding (reimplemented) ----------
CARD2COL = {3: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7, 11: 8, 12: 9, 13: 10, 14: 11, 17: 12}
ONES = {0: [0, 0, 0, 0], 1: [1, 0, 0, 0], 2: [1, 1, 0, 0], 3: [1, 1, 1, 0], 4: [1, 1, 1, 1]}

def off_cards2array(cards):
    if not cards:
        return np.zeros(54, dtype=np.float32)
    matrix = np.zeros((4, 13), dtype=np.float32); jokers = np.zeros(2, dtype=np.float32)
    for card, n in collections.Counter(cards).items():
        if card < 20: matrix[:, CARD2COL[card]] = ONES[n]
        elif card == 20: jokers[0] = 1
        elif card == 30: jokers[1] = 1
    return np.concatenate((matrix.flatten("F"), jokers))

def off_one_hot(n, max_n):
    out = np.zeros(max_n, dtype=np.float32); out[n - 1] = 1; return out

def official_encode(info, legal):
    pos = info["player_position"]; n = len(legal)
    def rep(v): return np.repeat(v[np.newaxis, :], n, axis=0)
    action_batch = np.zeros((n, 54), dtype=np.float32)
    for i, a in enumerate(legal):
        action_batch[i] = off_cards2array(a)
    bomb = np.zeros(15, dtype=np.float32); bomb[info["bomb_num"]] = 1
    if pos == "landlord":
        x = np.hstack((rep(off_cards2array(info["player_hand_cards"])),
                       rep(off_cards2array(info["other_hand_cards"])),
                       rep(off_cards2array(info["last_move"])),
                       rep(off_cards2array(info["played_cards"]["landlord_up"])),
                       rep(off_cards2array(info["played_cards"]["landlord_down"])),
                       rep(off_one_hot(info["num_cards_left_dict"]["landlord_up"], 17)),
                       rep(off_one_hot(info["num_cards_left_dict"]["landlord_down"], 17)),
                       rep(bomb), action_batch))
    else:
        mate = "landlord_down" if pos == "landlord_up" else "landlord_up"
        x = np.hstack((rep(off_cards2array(info["player_hand_cards"])),
                       rep(off_cards2array(info["other_hand_cards"])),
                       rep(off_cards2array(info["played_cards"]["landlord"])),
                       rep(off_cards2array(info["played_cards"][mate])),
                       rep(off_cards2array(info["last_move"])),
                       rep(off_cards2array(info["last_move_dict"]["landlord"])),
                       rep(off_cards2array(info["last_move_dict"][mate])),
                       rep(off_one_hot(info["num_cards_left_dict"]["landlord"], 20)),
                       rep(off_one_hot(info["num_cards_left_dict"][mate], 17)),
                       rep(bomb), action_batch))
    seq = [list(s) for s in info["card_play_action_seq"][-15:]]
    seq = [[]] * (15 - len(seq)) + seq
    z = np.zeros((15, 54), dtype=np.float32)
    for i, s in enumerate(seq):
        z[i] = off_cards2array(s)
    z = z.reshape(5, 162)
    return np.repeat(z[np.newaxis], n, axis=0), x

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--positions", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=6100000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = load_config("config").strategy
    engine = create_engine_adapter(cfg["engine"])
    if engine.load_errors:
        raise RuntimeError(engine.load_errors)
    stats = collections.Counter(); examples = []
    role_stage = collections.Counter(); max_score_diff = 0.0; legacy_argmax_diff = 0
    seed = args.seed; positions = 0; t0 = time.monotonic()
    while positions < args.positions:
        deck = [r for r, c in FULL_DECK_COUNTS.items() for _ in range(c)]
        random.Random(seed).shuffle(deck); seed += 1
        hands = [deck[i:i + 17] for i in (0, 17, 34)]; bottom = deck[51:]
        seats = ("me", "right", "left"); states = [GameState() for _ in range(3)]
        for i, st in enumerate(states):
            st.initialize_round(hands[i] + bottom if i == 0 else hands[i], seats[-i], bottom)
        for turn in range(162):
            actor = turn % 3; st = states[actor]
            rival = st.get_rival_move_env()
            local_legal = CardRules.generate_legal_moves(st.my_hand_env, rival)
            if positions < args.positions:
                info = st.to_douzero_infoset()
                off_legal = official_legal(st.my_hand_env, rival)
                local_set = {tuple(sorted(m)) for m in local_legal}
                off_set = {tuple(sorted(m)) for m in off_legal}
                stats["positions"] += 1
                role_stage[(st.my_role, "early" if turn < 10 else "mid" if turn < 25 else "late")] += 1
                if local_set != off_set:
                    stats["legal_set_mismatch"] += 1
                    if len(examples) < 20:
                        examples.append(dict(seed=seed - 1, turn=turn, role=st.my_role,
                                             hand=st.my_hand_env, rival=rival,
                                             only_official=[list(m) for m in sorted(off_set - local_set)][:10],
                                             only_local=[list(m) for m in sorted(local_set - off_set)][:10]))
                # Features on the shared legal list (local order).
                z_local, x_local = encode_douzero_obs(info, local_legal, shared_history=False)
                z_off, x_off = official_encode(info, local_legal)
                if not (np.array_equal(z_local, z_off) and np.array_equal(x_local, x_off)):
                    stats["feature_mismatch"] += 1
                model = engine.models[st.my_role]
                with torch.inference_mode():
                    v_local = model(torch.from_numpy(z_local[:1]), torch.from_numpy(x_local),
                                    return_value=True)["values"].flatten().numpy()
                    v_off = model(torch.from_numpy(z_off), torch.from_numpy(x_off),
                                  return_value=True)["values"].flatten().numpy()
                diff = float(np.max(np.abs(v_local - v_off))) if len(v_local) else 0.0
                max_score_diff = max(max_score_diff, diff)
                if int(np.argmax(v_local)) != int(np.argmax(v_off)):
                    stats["argmax_mismatch"] += 1
                # Legacy last_move_dict impact on farmer decisions.
                if st.my_role != "landlord":
                    st.legacy_last_move_dict = True
                    legacy_info = st.to_douzero_infoset(); st.legacy_last_move_dict = False
                    if legacy_info["last_move_dict"] != info["last_move_dict"]:
                        stats["legacy_last_move_differs"] += 1
                        z_leg, x_leg = encode_douzero_obs(legacy_info, local_legal, shared_history=True)
                        with torch.inference_mode():
                            v_leg = model(torch.from_numpy(z_leg), torch.from_numpy(x_leg),
                                          return_value=True)["values"].flatten().numpy()
                        if int(np.argmax(v_leg)) != int(np.argmax(v_local)):
                            legacy_argmax_diff += 1
                positions += 1
            move = engine.act(st.to_douzero_infoset(), local_legal)[0]
            if len(move) == len(st.my_hand_env):
                break
            ranks = env_to_ranks(move)
            for i, ob in enumerate(states):
                if not ob.record_play(seats[(actor - i) % 3], ranks, source="audit"):
                    raise RuntimeError(ob.desync_reason)
    report = dict(positions=positions, seed_start=args.seed, games=seed - args.seed,
                  seconds=round(time.monotonic() - t0, 1), stats=dict(stats),
                  legacy_argmax_diff=legacy_argmax_diff, max_score_diff=max_score_diff,
                  role_stage={f"{k[0]}/{k[1]}": v for k, v in sorted(role_stage.items())},
                  legal_mismatch_examples=examples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "legal_mismatch_examples"},
                     ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
