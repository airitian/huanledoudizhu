"""残局求解器: 严格必胜与采样胜率严格区分。

口径 (G06 假必胜修复):
- ``guaranteed_win=True`` 只允许两种情形: (1) 一手走完立即结束;
  (2) 对全部与公开信息相容的合法分配逐一验证, 该动作在每个分配下
  (完全信息续弈) 都获胜。更大炸弹、王炸、对手一手走完等反例分配
  都在枚举范围内, 任一反例即否定必胜。
- 有限次 PIMC 采样 (默认 6 个世界) 即使全胜也只是采样胜率
  (``proof="sampled"``, ``guaranteed_win=False``), 绝不标必胜。
- 小残局 (不同分配数不超过 ``exact_max_worlds``) 在时间允许时做完整
  分配评估, 胜率按分配的多重性加权 (``proof="exhaustive"``);
  中等残局 (不超过 ``exhaustive_max_worlds``) 先采样排序, 再对
  采样中未输过的候选逐一做完整分配验证找反例/证必胜, 危险分配
  (更大炸弹/王炸/一手走完) 优先检查以便尽快找到反例。
- 分配空间过大或验证超时: 只返回采样概率或 None 回退, 不返回
  部分验证的"必胜"。所有路径都受 deadline 约束。
"""
from __future__ import annotations

import itertools
import math
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from game.card_rules import (
    CardRules,
    TYPE_4_BOMB,
    TYPE_5_KING_BOMB,
    TYPE_15_WRONG,
    can_beat,
    get_move_type,
)


ROLE_NEXT: Dict[str, str] = {
    "landlord": "landlord_down",
    "landlord_down": "landlord_up",
    "landlord_up": "landlord",
}

# 枚举分配时允许检查的下标组合上限; 超过则不做完整验证, 只采样。
_EXHAUSTIVE_COMBINATION_CAP = 32768


class _SearchTimeout(Exception):
    pass


@dataclass
class EndgameResult:
    action_env: List[int]
    # exhaustive: 全部合法分配的加权胜率; sampled: 采样胜率; 必胜为 1.0
    win_rate: float
    # 仅一手走完或完整分配验证全部获胜时为 True; 采样全胜恒为 False
    guaranteed_win: bool
    nodes_visited: int
    elapsed_s: float
    # 实际跑完评估的世界数 / 世界总数; 仅 completed == total 时胜率可采纳。
    # exhaustive 时为不同合法分配数, sampled 时为采样世界数。
    completed_worlds: int = 0
    total_worlds: int = 0
    # "immediate_finish" | "exhaustive" | "sampled"
    proof: str = "sampled"
    # 是否经过完整合法分配验证 (一手走完视为平凡地完整)
    exhaustive: bool = False
    # 采样胜率 (与 exhaustive 胜率分开记录; 未采样时为 None)
    sampled_win_rate: Optional[float] = None
    # 返回动作实际完整检查过的不同分配数 / 合法分配总数 (未做完整验证时 checked 可小于 total)
    allocations_checked: int = 0
    allocations_total: int = 0


@dataclass
class _AllocationSpace:
    other_roles: Tuple[str, str]
    known: Dict[str, List[int]]
    remaining_pool: List[int]
    remaining_counts: Tuple[int, int]


@dataclass
class _Evaluation:
    """一组世界下每个候选动作的胜/负/未知计数 (可带权重)。"""

    wins: Dict[Tuple[int, ...], float] = field(default_factory=dict)
    losses: Dict[Tuple[int, ...], float] = field(default_factory=dict)
    unknowns: Dict[Tuple[int, ...], float] = field(default_factory=dict)
    nodes: int = 0
    completed_worlds: int = 0


class EndgameSolver:
    def __init__(
        self,
        timeout_s: float = 1.5,
        pimc_samples: int = 6,
        max_depth: int = 18,
        sampling_seed: Optional[int] = None,
        exhaustive_max_worlds: int = 1024,
        exact_max_worlds: int = 256,
    ) -> None:
        self.timeout_s = timeout_s
        self.pimc_samples = max(1, pimc_samples)
        self.max_depth = max_depth
        self.sampling_seed = sampling_seed
        # 不同合法分配数超过此上限时不做完整验证, 只给采样概率
        self.exhaustive_max_worlds = max(0, exhaustive_max_worlds)
        # 不同合法分配数不超过此上限时做完整分配加权评估; 0 表示禁用
        self.exact_max_worlds = max(0, exact_max_worlds)

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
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
        if budget <= 0:
            return None
        deadline = start + budget

        legal_moves = CardRules.generate_legal_moves(my_hand_env, rival_move_env)
        if not legal_moves:
            return None
        if len(legal_moves) == 1 and not legal_moves[0]:
            # 唯一合法动作是让牌, 不是胜利 — 胜率未知, 交回调用方回落
            return None

        # 一步必胜捷径: 一手走完与对手分配无关, 是真必胜
        for m in legal_moves:
            if m and len(m) == len(my_hand_env):
                return EndgameResult(
                    list(m), 1.0, True, 1, time.monotonic() - start,
                    completed_worlds=1, total_worlds=1,
                    proof="immediate_finish", exhaustive=True,
                )

        space = self._allocation_space(
            my_role, num_left_by_role, unknown_cards_env, known_mingpai_by_role or {},
        )
        if space is None:
            return None

        ordered_moves = self._order_moves(legal_moves)
        total_cards = len(my_hand_env) + len(unknown_cards_env)
        # 完整验证需要搜到终局: 每出一手至多夹 2 次过牌, 出牌手数不超过总牌数,
        # 故 3*total+3 层足够到达终局, 不会把深度截断误判为胜/负。
        exact_depth = max(self.max_depth, 3 * total_cards + 3)
        memo: Dict[Tuple, int] = {}

        # 枚举全部合法分配 (空间过大或枚举超时则为 None, 退回采样)
        allocations: Optional[List[Tuple[Dict[str, Tuple[int, ...]], int]]] = None
        if self.exhaustive_max_worlds > 0 and time.monotonic() < deadline:
            allocations = self._enumerate_allocations(
                my_role, my_hand_env, space, deadline,
            )

        # 小残局: 完整分配加权评估 (精确胜率 + 必胜判定)。
        # 只用一部分预算, 超时后留时间给采样概率/回退。
        if (
            allocations is not None
            and 0 < self.exact_max_worlds
            and len(allocations) <= self.exact_max_worlds
            # 工作量上限随预算缩放; 超限时改走采样排序 + 候选完整验证,
            # 必胜判定不受影响, 只是胜率退回采样口径
            and len(allocations) * len(ordered_moves) <= max(64, int(budget * 256))
        ):
            exact_deadline = start + budget * 0.7 if budget >= 0.2 else deadline
            exact = self._evaluate_worlds(
                allocations, ordered_moves, my_role, rival_move_env,
                last_non_pass_role, exact_deadline, memo, exact_depth,
            )
            if exact is not None:
                return self._result_from_evaluation(
                    exact, ordered_moves, start,
                    total_worlds=len(allocations),
                    total_weight=float(sum(w for _, w in allocations)),
                    proof="exhaustive", exhaustive=True,
                    allocations_checked=len(allocations),
                    allocations_total=len(allocations),
                )
            if time.monotonic() >= deadline:
                return None
            # 完整评估超时: 落到采样 + (时间允许时) 候选完整验证

        # 采样评估: 只产生采样胜率, 永不标必胜。
        # 若之后还要做完整验证, 给采样留一半预算。
        sampled: Optional[_Evaluation] = None
        sampled_worlds: List[Dict[str, Tuple[int, ...]]] = []
        if time.monotonic() < deadline:
            worlds = self._sample_worlds(
                my_role=my_role,
                my_hand_env=my_hand_env,
                num_left_by_role=num_left_by_role,
                unknown_cards_env=unknown_cards_env,
                known_mingpai_by_role=known_mingpai_by_role or {},
            )
            if not worlds:
                return None
            sampled_worlds = worlds
            if allocations is not None and budget >= 0.2:
                sample_deadline = min(deadline, start + budget * 0.5)
                # 完整评估已消耗过预算时, 采样至少可用到 deadline 前
                sample_deadline = max(sample_deadline, min(deadline, time.monotonic() + budget * 0.25))
            else:
                sample_deadline = deadline
            sampled = self._evaluate_worlds(
                [(w, 1) for w in worlds], ordered_moves, my_role,
                rival_move_env, last_non_pass_role, sample_deadline,
                memo, self.max_depth,
            )

        # 完整分配验证: 只验证采样全胜的候选 (采样中输过或未证明获胜的
        # 候选不值得花完整验证预算; 真必胜候选在采样世界中必然全胜,
        # 深度截断造成的未知只会漏检必胜, 不会误报)。
        # 采样未完成时按启发式顺序验证全部候选, 这是剩余预算的唯一用途。
        verify_nodes = 0
        checked_by_move: Dict[Tuple[int, ...], int] = {}
        if allocations is not None and time.monotonic() < deadline:
            if sampled is not None:
                eligible = [
                    m for m in self._rank_moves(sampled, ordered_moves)
                    if sampled.wins.get(tuple(m), 0) >= len(sampled_worlds)
                ]
            else:
                eligible = list(ordered_moves)
            nodes = sampled.nodes if sampled is not None else 0
            for move in eligible:
                if time.monotonic() >= deadline:
                    break
                status, checked, vnodes = self._verify_candidate(
                    move, allocations, my_role, rival_move_env,
                    last_non_pass_role, deadline, memo, exact_depth,
                )
                nodes += vnodes
                verify_nodes += vnodes
                checked_by_move[tuple(move)] = checked
                if status == "proven":
                    sampled_rate = None
                    if sampled is not None and sampled_worlds:
                        sampled_rate = round(
                            sampled.wins.get(tuple(move), 0) / len(sampled_worlds), 4,
                        )
                    return EndgameResult(
                        action_env=list(move),
                        win_rate=1.0,
                        guaranteed_win=True,
                        nodes_visited=nodes,
                        elapsed_s=round(time.monotonic() - start, 4),
                        completed_worlds=len(allocations),
                        total_worlds=len(allocations),
                        proof="exhaustive",
                        exhaustive=True,
                        sampled_win_rate=sampled_rate,
                        allocations_checked=checked,
                        allocations_total=len(allocations),
                    )
                # refuted: 已找到反例分配, 该候选不是必胜, 继续看下一个
                # timeout: 时间不够严格验证, 落到采样概率/回退
                if status == "timeout":
                    break

        if sampled is None or not sampled_worlds:
            return None
        return self._result_from_evaluation(
            sampled, ordered_moves, start,
            total_worlds=len(sampled_worlds),
            total_weight=float(len(sampled_worlds)),
            proof="sampled", exhaustive=False,
            allocations_checked=0,
            allocations_total=len(allocations) if allocations is not None else 0,
            extra_nodes=verify_nodes,
            checked_by_move=checked_by_move,
        )

    def _result_from_evaluation(
        self,
        evaluation: _Evaluation,
        ordered_moves: List[List[int]],
        start: float,
        total_worlds: int,
        total_weight: float,
        proof: str,
        exhaustive: bool,
        allocations_checked: int,
        allocations_total: int,
        extra_nodes: int = 0,
        checked_by_move: Optional[Dict[Tuple[int, ...], int]] = None,
    ) -> Optional[EndgameResult]:
        if total_weight <= 0 or evaluation.completed_worlds != total_worlds:
            return None
        ranked = self._rank_moves(evaluation, ordered_moves)
        best = ranked[0]
        best_wins = evaluation.wins.get(tuple(best), 0)
        if best_wins == 0:
            return None
        win_rate = best_wins / total_weight
        # 必胜只认完整分配评估下全部获胜; 采样全胜 (proof="sampled") 恒为 False
        guaranteed = bool(exhaustive and proof == "exhaustive" and best_wins >= total_weight)
        return EndgameResult(
            action_env=list(best),
            win_rate=round(win_rate, 4),
            guaranteed_win=guaranteed,
            nodes_visited=evaluation.nodes + extra_nodes,
            elapsed_s=round(time.monotonic() - start, 4),
            completed_worlds=evaluation.completed_worlds,
            total_worlds=total_worlds,
            proof=proof,
            exhaustive=exhaustive,
            sampled_win_rate=round(win_rate, 4) if proof == "sampled" else None,
            allocations_checked=(
                checked_by_move.get(tuple(best), allocations_checked)
                if checked_by_move else allocations_checked
            ),
            allocations_total=allocations_total,
        )

    @staticmethod
    def _rank_moves(
        evaluation: _Evaluation, ordered_moves: List[List[int]],
    ) -> List[List[int]]:
        def key(m: List[int]) -> Tuple[float, float, int, int]:
            info = get_move_type(m)
            is_bomb = 1 if info["type"] in (TYPE_4_BOMB, TYPE_5_KING_BOMB) else 0
            return (
                evaluation.wins.get(tuple(m), 0),
                -evaluation.losses.get(tuple(m), 0),
                len(m),
                -is_bomb,
            )

        return sorted(ordered_moves, key=key, reverse=True)

    # ------------------------------------------------------------------
    # 分配空间: 枚举 / 采样
    # ------------------------------------------------------------------
    def _allocation_space(
        self,
        my_role: str,
        num_left_by_role: Dict[str, int],
        unknown_cards_env: Sequence[int],
        known_mingpai_by_role: Dict[str, List[int]],
    ) -> Optional[_AllocationSpace]:
        other_roles = [r for r in ("landlord", "landlord_up", "landlord_down") if r != my_role]
        r1, r2 = other_roles[0], other_roles[1]
        n1 = num_left_by_role.get(r1, 0)
        n2 = num_left_by_role.get(r2, 0)
        if n1 < 0 or n2 < 0 or n1 + n2 != len(unknown_cards_env):
            return None

        k1 = sorted(known_mingpai_by_role.get(r1, []))
        k2 = sorted(known_mingpai_by_role.get(r2, []))
        # 明牌先固定到所属方, 只对剩余未知牌分配; 明牌非法
        # (不是未知牌子集, 或超张) 时直接返回 None, 不做无约束兜底
        if len(k1) > n1 or len(k2) > n2:
            return None
        try:
            remaining_pool = list(CardRules.subtract_cards(unknown_cards_env, k1))
            remaining_pool = list(CardRules.subtract_cards(remaining_pool, k2))
        except ValueError:
            return None
        m1 = n1 - len(k1)
        m2 = n2 - len(k2)
        if len(remaining_pool) != m1 + m2:
            return None
        return _AllocationSpace(
            other_roles=(r1, r2),
            known={r1: k1, r2: k2},
            remaining_pool=remaining_pool,
            remaining_counts=(m1, m2),
        )

    def _enumerate_allocations(
        self,
        my_role: str,
        my_hand_env: Sequence[int],
        space: _AllocationSpace,
        deadline: float,
    ) -> Optional[List[Tuple[Dict[str, Tuple[int, ...]], int]]]:
        """枚举全部不同合法分配及其多重性; 空间过大/超时返回 None。"""
        r1, r2 = space.other_roles
        m1, _m2 = space.remaining_counts
        pool = space.remaining_pool
        if math.comb(len(pool), m1) > _EXHAUSTIVE_COMBINATION_CAP:
            return None
        weights: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], int] = {}
        for i, idx in enumerate(itertools.combinations(range(len(pool)), m1)):
            if i % 1024 == 1023 and time.monotonic() >= deadline:
                return None
            chosen = set(idx)
            h1 = tuple(sorted(space.known[r1] + [pool[j] for j in idx]))
            h2 = tuple(sorted(space.known[r2] + [pool[j] for j in range(len(pool)) if j not in chosen]))
            key = (h1, h2)
            weights[key] = weights.get(key, 0) + 1
            if len(weights) > self.exhaustive_max_worlds:
                return None
        my_hand = tuple(sorted(my_hand_env))
        return [
            ({my_role: my_hand, r1: h1, r2: h2}, weight)
            for (h1, h2), weight in sorted(weights.items())
        ]

    def _sample_worlds(
        self,
        my_role: str,
        my_hand_env: Sequence[int],
        num_left_by_role: Dict[str, int],
        unknown_cards_env: Sequence[int],
        known_mingpai_by_role: Dict[str, List[int]],
    ) -> List[Dict[str, Tuple[int, ...]]]:
        space = self._allocation_space(
            my_role, num_left_by_role, unknown_cards_env, known_mingpai_by_role,
        )
        if space is None:
            return []
        r1, r2 = space.other_roles
        k1, k2 = space.known[r1], space.known[r2]
        m1, m2 = space.remaining_counts
        remaining_pool = space.remaining_pool
        n1 = num_left_by_role.get(r1, 0)
        n2 = num_left_by_role.get(r2, 0)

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

    # ------------------------------------------------------------------
    # 世界评估与完整验证
    # ------------------------------------------------------------------
    def _evaluate_worlds(
        self,
        worlds: List[Tuple[Dict[str, Tuple[int, ...]], int]],
        ordered_moves: List[List[int]],
        my_role: str,
        rival_move_env: Sequence[int],
        last_non_pass_role: Optional[str],
        deadline: float,
        memo: Dict[Tuple, int],
        max_depth: int,
    ) -> Optional[_Evaluation]:
        """评估全部世界 x 全部候选; 任一世界未跑完返回 None (不采纳部分结果)。"""
        evaluation = _Evaluation(
            wins={tuple(m): 0.0 for m in ordered_moves},
            losses={tuple(m): 0.0 for m in ordered_moves},
            unknowns={tuple(m): 0.0 for m in ordered_moves},
        )
        try:
            for world, weight in worlds:
                for move in ordered_moves:
                    if time.monotonic() >= deadline:
                        raise _SearchTimeout()
                    val, nodes = self._move_value(
                        move, world, my_role, rival_move_env,
                        last_non_pass_role, deadline, memo, max_depth,
                    )
                    evaluation.nodes += nodes
                    key = tuple(move)
                    if val > 0:
                        evaluation.wins[key] += weight
                    elif val < 0:
                        evaluation.losses[key] += weight
                    else:
                        evaluation.unknowns[key] += weight
                evaluation.completed_worlds += 1
        except _SearchTimeout:
            return None
        return evaluation

    def _verify_candidate(
        self,
        move: List[int],
        allocations: List[Tuple[Dict[str, Tuple[int, ...]], int]],
        my_role: str,
        rival_move_env: Sequence[int],
        last_non_pass_role: Optional[str],
        deadline: float,
        memo: Dict[Tuple, int],
        max_depth: int,
    ) -> Tuple[str, int, int]:
        """完整验证一个候选: 返回 (proven|refuted|timeout, 已检查分配数, 节点数)。

        危险分配优先 (对手更大炸弹/王炸/一手走完), 以便尽快找到反例;
        全部合法分配都获胜才算 proven, 任一分配输或未知即 refuted。
        """
        ordered = sorted(
            allocations,
            key=lambda item: self._world_threat(item[0], my_role, move),
            reverse=True,
        )
        nodes = 0
        checked = 0
        try:
            for world, _weight in ordered:
                if time.monotonic() >= deadline:
                    raise _SearchTimeout()
                val, sub_nodes = self._move_value(
                    move, world, my_role, rival_move_env,
                    last_non_pass_role, deadline, memo, max_depth,
                )
                nodes += sub_nodes
                checked += 1
                if val <= 0:
                    return "refuted", checked, nodes
        except _SearchTimeout:
            return "timeout", checked, nodes
        return "proven", checked, nodes

    def _world_threat(
        self,
        world: Dict[str, Tuple[int, ...]],
        my_role: str,
        candidate: Sequence[int],
    ) -> float:
        """对手威胁分: 王炸/炸弹/一手走完/一手压住候选并走完的分配优先检查。"""
        score = 0.0
        cand_info = get_move_type(candidate) if candidate else None
        cand_is_bomb = cand_info is not None and cand_info["type"] in (
            TYPE_4_BOMB, TYPE_5_KING_BOMB,
        )
        for role, hand in world.items():
            if self._is_same_side(role, my_role) or not hand:
                continue
            counts = Counter(hand)
            if counts.get(20, 0) and counts.get(30, 0):
                score += 200.0  # 王炸可压任何候选
            for rank, cnt in counts.items():
                if cnt == 4:
                    if cand_info is not None and cand_info["type"] == TYPE_4_BOMB \
                            and rank > cand_info["rank"]:
                        score += 150.0 + rank  # 更大炸弹可直接反压候选炸弹
                    elif candidate and not cand_is_bomb:
                        score += 80.0 + rank  # 炸弹可压普通候选
                    else:
                        score += 20.0 + rank  # 压不住候选的炸弹威胁较低
            if get_move_type(hand)["type"] != TYPE_15_WRONG:
                if candidate and can_beat(hand, candidate):
                    score += 200.0 + len(hand)  # 一手压住候选并直接走完
                elif not candidate:
                    score += 120.0 + len(hand)  # 候选过牌后对手领出即可走完
                elif cand_is_bomb:
                    score += 10.0  # 压不住候选炸弹的一手牌型暂时拿不到牌权
                else:
                    score += 60.0 + len(hand)  # 整手一手牌型, 拿到牌权即可走完
        return score

    def _move_value(
        self,
        move: Sequence[int],
        world: Dict[str, Tuple[int, ...]],
        my_role: str,
        rival_move_env: Sequence[int],
        last_non_pass_role: Optional[str],
        deadline: float,
        memo: Dict[Tuple, int],
        max_depth: int,
    ) -> Tuple[int, int]:
        next_hands = dict(world)
        next_hands[my_role] = tuple(CardRules.subtract_cards(world[my_role], move))
        if not next_hands[my_role]:
            return 1, 1
        next_last_move = tuple(move) if move else tuple(rival_move_env)
        next_leader = my_role if move else last_non_pass_role
        next_turn = ROLE_NEXT[my_role]
        if next_leader == next_turn:
            next_last_move = ()
        return self._exact_value(
            turn=next_turn,
            my_role=my_role,
            hands=next_hands,
            last_move=next_last_move,
            leader=next_leader,
            depth=1,
            deadline=deadline,
            memo=memo,
            max_depth=max_depth,
        )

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

    @staticmethod
    def _order_search_moves(
        moves: List[List[int]], hand_len: int, maximizing: bool,
    ) -> List[List[int]]:
        """搜索内排序: 走完的一手优先; 极小方优先炸弹/王炸找反例, 过牌最后。"""
        def key(m: List[int]):
            if not m:
                return (3, 0, 0)
            # 廉价判定炸弹/王炸即可排序, 不必逐手解析牌型
            is_bomb = (len(m) == 4 and m[0] == m[-1]) or m == [20, 30]
            finishes = len(m) == hand_len
            if maximizing:
                return (0 if finishes else 1, 1 if is_bomb else 0, -len(m))
            return (0 if finishes else 1, 0 if is_bomb else 1, -m[-1])

        return sorted(moves, key=key)

    def _exact_value(
        self,
        turn: str,
        my_role: str,
        hands: Dict[str, Tuple[int, ...]],
        last_move: Tuple[int, ...],
        leader: Optional[str],
        depth: int,
        deadline: float,
        memo: Dict[Tuple, int],
        max_depth: int,
    ) -> Tuple[int, int]:
        """完全信息续弈的精确三值搜索: 1 我方胜 / -1 我方负 / 0 深度内未知。

        只缓存已证明的胜/负值 (极大方找到胜、极小方找到负、或全部子节点
        同值), 深度截断的未知值不进缓存, 避免剪枝界被当精确值复用而
        产生假必胜。
        """
        if time.monotonic() >= deadline:
            raise _SearchTimeout()

        for r, h in hands.items():
            if not h:
                return (1 if self._is_same_side(r, my_role) else -1), 1

        if depth >= max_depth:
            return 0, 1

        effective_rival = () if (leader == turn or leader is None) else last_move
        state_key = (
            my_role, turn,
            hands["landlord"], hands["landlord_up"], hands["landlord_down"],
            effective_rival, leader,
        )
        if state_key in memo:
            return memo[state_key], 1
        if len(memo) > 200_000:
            memo.clear()  # 只丢已证明值的缓存, 不影响正确性, 限制内存占用

        maximizing = self._is_same_side(turn, my_role)
        legal = self._order_search_moves(
            CardRules.generate_legal_moves(hands[turn], effective_rival),
            len(hands[turn]), maximizing,
        )
        nodes = 1
        unknown = False

        if maximizing:
            for m in legal:
                nh = dict(hands)
                nh[turn] = tuple(CardRules.subtract_cards(hands[turn], m)) if m else hands[turn]
                val, sub_nodes = self._exact_value(
                    ROLE_NEXT[turn], my_role, nh,
                    tuple(m) if m else effective_rival,
                    turn if m else leader,
                    depth + 1, deadline, memo, max_depth,
                )
                nodes += sub_nodes
                if val == 1:
                    memo[state_key] = 1
                    return 1, nodes
                if val == 0:
                    unknown = True
            result = 0 if unknown else -1
            if result == -1:
                memo[state_key] = -1
            return result, nodes

        for m in legal:
            nh = dict(hands)
            nh[turn] = tuple(CardRules.subtract_cards(hands[turn], m)) if m else hands[turn]
            val, sub_nodes = self._exact_value(
                ROLE_NEXT[turn], my_role, nh,
                tuple(m) if m else effective_rival,
                turn if m else leader,
                depth + 1, deadline, memo, max_depth,
            )
            nodes += sub_nodes
            if val == -1:
                memo[state_key] = -1
                return -1, nodes
            if val == 0:
                unknown = True
        result = 0 if unknown else 1
        if result == 1:
            memo[state_key] = 1
        return result, nodes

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
        """兼容旧调用签名; 内部走精确三值搜索 (alpha/beta 不再使用)。"""
        return self._exact_value(
            turn, my_role, hands, last_move, leader,
            depth, deadline, memo, self.max_depth,
        )
