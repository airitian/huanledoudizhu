"""第 3 级: 零依赖纯规则兜底策略 (<0.02s，永远返回合法动作)。

严格遵守方案第 21 & 24 页规则:
1. 没牌可压就不出;
2. 自由出牌先出最长的非炸弹牌型，单张从小往大出，大牌留着控场;
3. 要压就出最小能压过的非炸弹牌型 (对方报单/剩 1-2 张时全力顶大或炸弹拦截);
4. 农民且队友刚出牌且牌权在队友时，一般不压 (除非自己能一手出完);
   但地主余牌 <=2, 或我是地主上家 (我之后就是地主, 让牌等于把压制
   机会交给地主) 时不无条件让牌, 走正常跟牌兜底 (审计 2026-12-26)。
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence

from game.card_rules import (
    MIN_SINGLE_CARDS,
    TYPE_0_PASS,
    TYPE_1_SINGLE,
    TYPE_2_PAIR,
    TYPE_4_BOMB,
    TYPE_5_KING_BOMB,
    get_move_type,
)


def _move_cost(move_env: Sequence[int]) -> tuple:
    info = get_move_type(move_env)
    m_type = info["type"]
    is_bomb = 1 if m_type in (TYPE_4_BOMB, TYPE_5_KING_BOMB) else 0
    return (is_bomb, info["rank"], len(move_env))


def choose_rule_move(
    hand_env: Sequence[int],
    legal_moves: Sequence[Sequence[int]],
    my_role: str = "unknown",
    teammate_leading: bool = False,
    opp_min_left: int = 17,
    teammate_left: int = 17,
    landlord_left: int = None,
) -> List[int]:
    # For a farmer opp_min_left is the landlord's remaining count (router
    # and eval_opponents both pass it that way); landlord_left overrides.
    if landlord_left is None:
        landlord_left = opp_min_left
    if not legal_moves:
        return []

    hand_len = len(hand_env)
    non_pass = [list(m) for m in legal_moves if m]
    can_pass = any(len(m) == 0 for m in legal_moves)

    # 1. 能一手走完，立刻出完
    for m in non_pass:
        if len(m) == hand_len:
            return m

    # 2. 没牌可压就不出
    if not non_pass:
        return []

    # 3. 跟牌阶段
    if can_pass:
        # 规则 4: 农民且队友刚出牌，默认不压; 例外: 地主余牌 <=2 时
        # 让牌可能直接送走地主, 我是地主上家时让牌后地主紧接着压队友,
        # 这两种情况不无条件让牌, 落到下面的正常跟牌兜底。
        if (my_role in ("landlord_up", "landlord_down") and teammate_leading
                and landlord_left > 2 and my_role != "landlord_up"):
            return []

        normal = [m for m in non_pass if get_move_type(m)["type"] not in (TYPE_4_BOMB, TYPE_5_KING_BOMB)]
        bombs = [m for m in non_pass if get_move_type(m)["type"] in (TYPE_4_BOMB, TYPE_5_KING_BOMB)]

        # 对手报单 (剩 1-2 张) 时的紧急拦截: 用最小能压过的普通牌,
        # 避免浪费大牌/炸弹; 无普通牌可压时才考虑炸弹
        if opp_min_left <= 2:
            if normal:
                return min(normal, key=_move_cost)
            if bombs:
                return min(bombs, key=_move_cost)
            return []

        # 常规跟牌: 用最小能压过的普通牌，避免轻易浪费王/2/炸弹
        if normal:
            best = min(normal, key=_move_cost)
            return best

        # 手牌较少时允许开炸夺回牌权
        if bombs and hand_len <= 7:
            return min(bombs, key=_move_cost)
        return []

    # 4. 自由出牌阶段
    normal = [m for m in non_pass if get_move_type(m)["type"] not in (TYPE_4_BOMB, TYPE_5_KING_BOMB)]
    pool = normal if normal else non_pass

    # 农民队友剩 1-2 张时，优先送最小单张或最小对子接应
    if my_role in ("landlord_up", "landlord_down") and teammate_left <= 2:
        if teammate_left == 1:
            singles = [m for m in pool if get_move_type(m)["type"] == TYPE_1_SINGLE]
            if singles:
                return min(singles, key=lambda m: m[0])
        elif teammate_left == 2:
            pairs = [m for m in pool if get_move_type(m)["type"] == TYPE_2_PAIR]
            if pairs:
                return min(pairs, key=lambda m: m[0])

    # 对手剩 1 张时，优先走非单张 (对子/三带/顺子)，不送小单张
    if opp_min_left == 1:
        non_singles = [m for m in pool if get_move_type(m)["type"] != TYPE_1_SINGLE]
        if non_singles:
            return max(non_singles, key=lambda m: (len(m), -get_move_type(m)["rank"]))
        return max(pool, key=lambda m: m[0])

    # 常规自由出牌: 先走最长链减少手数，同长度出点数最小的;
    # 但不要为了一条长顺把手牌拆得只剩 2/王单张 (无小牌接应必被动),
    # 有长度接近 (只短一手) 且更稳妥的走法时优先选它
    def _leaves_only_high_singles(move: Sequence[int]) -> bool:
        rem = Counter(hand_env)
        for c in move:
            rem[c] -= 1
        rest = [c for c, n in rem.items() for _ in range(n) if n > 0]
        # 只剩一张 2/王无妨 (一手强单即可走完); 危险的是剩多张互不相连的高单
        return len(rest) >= 2 and all(c >= 17 for c in rest)  # 17=2, 20=小王, 30=大王

    best = max(pool, key=lambda m: (len(m), -get_move_type(m)["rank"]))
    if len(best) >= MIN_SINGLE_CARDS and _leaves_only_high_singles(best):
        safer = [
            m for m in pool
            if len(m) >= len(best) - 1 and not _leaves_only_high_singles(m)
        ]
        if safer:
            return max(safer, key=lambda m: (len(m), -get_move_type(m)["rank"]))
    return best
