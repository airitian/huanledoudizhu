"""第 1.5 级: 残局精确算杀求解器 (Alpha-Beta 剪枝 + PIMC 信念采样，硬预算 < 1.5 秒)。

方案第 20、24 页口径:
- 触发条件: 总余牌 <= max_total_left (或己方余牌较少且存在对手明牌，信息接近完全)。
- 精确信息局 (如已知两家残局手牌或对手明牌): 直接运行 Alpha-Beta 极小极大搜索，带置换表记忆。
- 非完全信息残局: 基于未知牌库与对手剩余张数进行 PIMC 随机信念采样，若某动作在全部样本下均必胜
  (或胜率显著领先且未超时)，直接返回算杀解；超时或无必胜解则返回 None，由策略路由回落强基座结果。
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from game.card_rules import CardRules, TYPE_4_BOMB, TYPE_5_KING_BOMB, get_move_type


ROLE_NEXT: Dict[str, str] = {
    "landlord": "landlord_down",
    "landlord_down": "landlord_up",
    "landlord_up": "landlord",
}


class _SearchTimeout(Exception):
    pass


@dataclass
class EndgameResult:
    action_env: List[int]
    win_rate: float
    guaranteed_win: bool
    nodes_visited: int
    elapsed_s: float
    # M11: 实际跑完评估的世界数 / 采样世界总数; 仅 completed == total 时胜率可采纳
    completed_worlds: int = 0
    total_worlds: int = 0


class EndgameSolver:
    def __init__(
        self,
        timeout_s: float = 1.5,
        pimc_samples: int = 6,
        max_depth: int = 18,
        sampling_seed: Optional[int] = None,
    ) -> None:
        self.timeout_s = timeout_s
        self.pimc_samples = max(1, pimc_samples)
        self.max_depth = max_depth
        self.sampling_seed = sampling_seed

    def solve(
        self,
        my_role: str,
        my_hand_env: Sequence[int],
        rival_move_env: Sequence[int],
        last_non_pass_role: Optional[str],
        num_left_by_role: Dict[str, int],
        unknown_cards_env: Sequence[int],
        known_mingpai_by_role: Optional[Dict[str, List[int]]] = None,
        timeout_override_s: Optional[float] = None,
    ) -> Optional[EndgameResult]:
        if my_role not in ROLE_NEXT:
            return None

        start = time.monotonic()
        budget = min(self.timeout_s, timeout_override_s) if timeout_override_s is not None else self.timeout_s
        deadline = start + max(0.05, budget)

        legal_moves = CardRules.generate_legal_moves(my_hand_env, rival_move_env)
        if not legal_moves:
            return None
        if len(legal_moves) == 1:
            only = list(legal_moves[0])
            if only and len(only) == len(my_hand_env):
                # 唯一动作即一手出完, 真必胜
                return EndgameResult(only, 1.0, True, 1, time.monotonic() - start,
                                     completed_worlds=1, total_worlds=1)
            if not only:
                # M11: 唯一合法动作是让牌, 不是胜利 — 不得返回虚假 win_rate=1.0,
                # 胜率未知, 交回调用方回落
                return None
            # 唯一非空动作未必必胜, 走正常采样评估 (不走捷径)

        # 一步必胜捷径
        for m in legal_moves:
            if len(m) == len(my_hand_env):
                return EndgameResult(list(m), 1.0, True, 1, time.monotonic() - start,
                                     completed_worlds=1, total_worlds=1)

        worlds = self._sample_worlds(
            my_role=my_role,
            my_hand_env=my_hand_env,
            num_left_by_role=num_left_by_role,
            unknown_cards_env=unknown_cards_env,
            known_mingpai_by_role=known_mingpai_by_role or {},
        )
        if not worlds:
            return None

        # 排序候选动作: 长牌型与能快速清手的优先，pass 放后
        ordered_moves = self._order_moves(legal_moves)
        win_counts: Dict[Tuple[int, ...], int] = {tuple(m): 0 for m in ordered_moves}
        total_nodes = 0
        completed_worlds = 0

        for world in worlds:
            if time.monotonic() >= deadline:
                break
            memo: Dict[Tuple, int] = {}
            try:
                for m in ordered_moves:
                    if time.monotonic() >= deadline:
                        raise _SearchTimeout()
                    next_hands = dict(world)
                    next_hands[my_role] = tuple(CardRules.subtract_cards(world[my_role], m))
                    if not next_hands[my_role]:
                        win_counts[tuple(m)] += 1
                        continue
                    next_last_move = tuple(m) if m else tuple(rival_move_env)
                    next_leader = my_role if m else last_non_pass_role
                    next_turn = ROLE_NEXT[my_role]
                    if next_leader == next_turn:
                        next_last_move = ()

                    val, nodes = self._alpha_beta(
                        turn=next_turn,
                        my_role=my_role,
                        hands=next_hands,
                        last_move=next_last_move,
                        leader=next_leader,
                        alpha=-2,
                        beta=2,
                        depth=1,
                        deadline=deadline,
                        memo=memo,
                    )
                    total_nodes += nodes
                    if val > 0:
                        win_counts[tuple(m)] += 1
                completed_worlds += 1
            except _SearchTimeout:
                break

        if completed_worlds == 0:
            return None
        # M11: 必须跑完全部采样世界才可按胜率采纳; 超时只跑完一部分时返回 None 回落
        if completed_worlds != len(worlds):
            return None

        # 平局决胜: 剩余牌最少优先, 其次炸弹用得最少 (不再只比谁出的牌最长)
        def _tie_key(k: Tuple[int, ...]) -> Tuple[int, int, int]:
            info = get_move_type(k)
            is_bomb = 1 if info["type"] in (TYPE_4_BOMB, TYPE_5_KING_BOMB) else 0
            return (win_counts[k], len(k), -is_bomb)

        best_key = max(win_counts.keys(), key=_tie_key)
        best_wins = win_counts[best_key]
        win_rate = best_wins / completed_worlds
        guaranteed = (best_wins == completed_worlds) and (completed_worlds == len(worlds))

        # 仅当找到高把握必胜解或明确领先解时采纳，否则返回 None 回落基座
        if best_wins == 0:
            return None

        return EndgameResult(
            action_env=list(best_key),
            win_rate=round(win_rate, 4),
            guaranteed_win=guaranteed,
            nodes_visited=total_nodes,
            elapsed_s=round(time.monotonic() - start, 4),
            completed_worlds=completed_worlds,
            total_worlds=len(worlds),
        )

    def _sample_worlds(
        self,
        my_role: str,
        my_hand_env: Sequence[int],
        num_left_by_role: Dict[str, int],
        unknown_cards_env: Sequence[int],
        known_mingpai_by_role: Dict[str, List[int]],
    ) -> List[Dict[str, Tuple[int, ...]]]:
        other_roles = [r for r in ("landlord", "landlord_up", "landlord_down") if r != my_role]
        r1, r2 = other_roles[0], other_roles[1]
        n1 = num_left_by_role.get(r1, 0)
        n2 = num_left_by_role.get(r2, 0)

        if n1 + n2 != len(unknown_cards_env):
            return []

        k1 = sorted(known_mingpai_by_role.get(r1, []))
        k2 = sorted(known_mingpai_by_role.get(r2, []))

        # M10: 明牌先固定到所属方, 只对剩余未知牌采样; 明牌非法
        # (不是未知牌子集, 或超张) 时直接返回 [], 不做无约束采样兜底
        if len(k1) > n1 or len(k2) > n2:
            return []
        try:
            remaining_pool = list(CardRules.subtract_cards(unknown_cards_env, k1))
            remaining_pool = list(CardRules.subtract_cards(remaining_pool, k2))
        except ValueError:
            return []
        m1 = n1 - len(k1)
        m2 = n2 - len(k2)
        if len(remaining_pool) != m1 + m2:
            return []

        # 任一家剩余待分配为 0 (含两家皆已确定): 唯一确定世界
        if m1 == 0 or m2 == 0:
            return [{
                my_role: tuple(sorted(my_hand_env)),
                r1: tuple(sorted(k1 + remaining_pool[:m1])),
                r2: tuple(sorted(k2 + remaining_pool[m1:])),
            }]

        # PIMC 信念采样: 只对剩余未知牌采样, 明牌固定不动;
        # 默认使用当前时间。离线同牌对照可指定相同的采样种子。
        seed = (
            hash((
                tuple(sorted(unknown_cards_env)),
                tuple(sorted(my_hand_env)),
                n1, n2, tuple(k1), tuple(k2),
            ))
            ^ (time.time_ns() if self.sampling_seed is None else self.sampling_seed)
        ) & ((1 << 64) - 1)
        rng = random.Random(seed)
        worlds: List[Dict[str, Tuple[int, ...]]] = []
        for _ in range(self.pimc_samples):
            shuffled = list(remaining_pool)
            rng.shuffle(shuffled)
            h1 = tuple(sorted(k1 + shuffled[:m1]))
            h2 = tuple(sorted(k2 + shuffled[m1:m1 + m2]))
            worlds.append({my_role: tuple(sorted(my_hand_env)), r1: h1, r2: h2})
        return worlds

    @staticmethod
    def _is_same_side(role_a: str, role_b: str) -> bool:
        return (role_a == "landlord") == (role_b == "landlord")

    @staticmethod
    def _order_moves(moves: Sequence[Sequence[int]]) -> List[List[int]]:
        def key(m: Sequence[int]):
            if not m:
                return (2, 0, 0)
            info = get_move_type(m)
            is_bomb = 1 if info["type"] in (TYPE_4_BOMB, TYPE_5_KING_BOMB) else 0
            return (is_bomb, -len(m), info["rank"])
        return [list(m) for m in sorted(moves, key=key)]

    def _alpha_beta(
        self,
        turn: str,
        my_role: str,
        hands: Dict[str, Tuple[int, ...]],
        last_move: Tuple[int, ...],
        leader: Optional[str],
        alpha: int,
        beta: int,
        depth: int,
        deadline: float,
        memo: Dict[Tuple, int],
    ) -> Tuple[int, int]:
        if time.monotonic() >= deadline:
            raise _SearchTimeout()

        # 终局判定
        for r, h in hands.items():
            if not h:
                return (1 if self._is_same_side(r, my_role) else -1), 1

        if depth >= self.max_depth:
            return 0, 1

        effective_rival = () if (leader == turn or leader is None) else last_move
        # M11: 置换表键包含剩余搜索深度 — 深度截断值 (depth>=max_depth 返回 0)
        # 与同局面足深度值不同, 混用会污染剪枝
        state_key = (turn, hands["landlord"], hands["landlord_up"], hands["landlord_down"], effective_rival, leader, depth)
        if state_key in memo:
            return memo[state_key], 1

        legal = self._order_moves(CardRules.generate_legal_moves(hands[turn], effective_rival))
        maximizing = self._is_same_side(turn, my_role)
        nodes = 1

        if maximizing:
            best = -2
            for m in legal:
                nh = dict(hands)
                nh[turn] = tuple(CardRules.subtract_cards(hands[turn], m)) if m else hands[turn]
                n_last = tuple(m) if m else effective_rival
                n_leader = turn if m else leader
                val, sub_nodes = self._alpha_beta(
                    ROLE_NEXT[turn], my_role, nh, n_last, n_leader, alpha, beta, depth + 1, deadline, memo
                )
                nodes += sub_nodes
                if val > best:
                    best = val
                if best > alpha:
                    alpha = best
                if alpha >= beta or best == 1:
                    break
            memo[state_key] = best
            return best, nodes

        best = 2
        for m in legal:
            nh = dict(hands)
            nh[turn] = tuple(CardRules.subtract_cards(hands[turn], m)) if m else hands[turn]
            n_last = tuple(m) if m else effective_rival
            n_leader = turn if m else leader
            val, sub_nodes = self._alpha_beta(
                ROLE_NEXT[turn], my_role, nh, n_last, n_leader, alpha, beta, depth + 1, deadline, memo
            )
            nodes += sub_nodes
            if val < best:
                best = val
            if best < beta:
                beta = best
            if alpha >= beta or best == -1:
                break
        memo[state_key] = best
        return best, nodes
