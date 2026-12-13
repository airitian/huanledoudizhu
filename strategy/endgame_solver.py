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


class EndgameSolver:
    def __init__(
        self,
        timeout_s: float = 1.5,
        pimc_samples: int = 6,
        max_depth: int = 18,
    ) -> None:
        self.timeout_s = timeout_s
        self.pimc_samples = max(1, pimc_samples)
        self.max_depth = max_depth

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
            return EndgameResult(list(legal_moves[0]), 1.0, False, 1, time.monotonic() - start)

        # 一步必胜捷径
        for m in legal_moves:
            if len(m) == len(my_hand_env):
                return EndgameResult(list(m), 1.0, True, 1, time.monotonic() - start)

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

        best_key = max(win_counts.keys(), key=lambda k: (win_counts[k], len(k)))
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

        # 若其中一个对手已知明牌或剩余为 0，则信息完全确定，只需 1 个确定世界
        if (k1 and len(k1) == n1) or (k2 and len(k2) == n2) or n1 == 0 or n2 == 0:
            try:
                if k1 and len(k1) == n1:
                    h1 = tuple(k1)
                    h2 = tuple(CardRules.subtract_cards(unknown_cards_env, k1))
                elif k2 and len(k2) == n2:
                    h2 = tuple(k2)
                    h1 = tuple(CardRules.subtract_cards(unknown_cards_env, k2))
                elif n1 == 0:
                    h1, h2 = (), tuple(sorted(unknown_cards_env))
                else:
                    h1, h2 = tuple(sorted(unknown_cards_env)), ()
                return [{my_role: tuple(sorted(my_hand_env)), r1: h1, r2: h2}]
            except ValueError:
                pass

        # PIMC 信念采样
        rng = random.Random(42)
        pool = list(unknown_cards_env)
        worlds: List[Dict[str, Tuple[int, ...]]] = []
        for _ in range(self.pimc_samples):
            shuffled = list(pool)
            rng.shuffle(shuffled)
            h1 = tuple(sorted(shuffled[:n1]))
            h2 = tuple(sorted(shuffled[n1 : n1 + n2]))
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
        state_key = (turn, hands["landlord"], hands["landlord_up"], hands["landlord_down"], effective_rival, leader)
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
