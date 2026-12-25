"""斗地主牌型解析、比较与全量合法动作生成器。

编码严格对齐 kwai/DouZero 与 DouZero_For_HLDDZ_FullAuto:
3->3, 4->4, 5->5, 6->6, 7->7, 8->8, 9->9, 10->10,
J->11, Q->12, K->13, A->14, 2->17, SJ(小王/X)->20, BJ(大王/D)->30
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# 标准 15 类点数顺序 (从小到大)
ALL_RANKS: Tuple[str, ...] = (
    "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "SJ", "BJ"
)

RANK_TO_ENV: Dict[str, int] = {
    "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10,
    "J": 11, "Q": 12, "K": 13, "A": 14, "2": 17, "SJ": 20, "BJ": 30,
}

ENV_TO_RANK: Dict[int, str] = {v: k for k, v in RANK_TO_ENV.items()}

# DouZero / DouZero_For_HLDDZ_FullAuto 兼容字符映射
REAL_CHAR_TO_RANK: Dict[str, str] = {
    "3": "3", "4": "4", "5": "5", "6": "6", "7": "7", "8": "8", "9": "9",
    "T": "10", "10": "10", "J": "J", "Q": "Q", "K": "K", "A": "A", "2": "2",
    "X": "SJ", "SJ": "SJ", "小王": "SJ", "D": "BJ", "BJ": "BJ", "大王": "BJ",
}

RANK_TO_REAL_CHAR: Dict[str, str] = {
    "3": "3", "4": "4", "5": "5", "6": "6", "7": "7", "8": "8", "9": "9",
    "10": "T", "J": "J", "Q": "Q", "K": "K", "A": "A", "2": "2", "SJ": "X", "BJ": "D",
}

FULL_DECK_COUNTS: Dict[str, int] = {
    r: (1 if r in ("SJ", "BJ") else 4) for r in ALL_RANKS
}

# 牌型常量 (与 kwai/DouZero move_detector 对齐)
TYPE_0_PASS = 0
TYPE_1_SINGLE = 1
TYPE_2_PAIR = 2
TYPE_3_TRIPLE = 3
TYPE_4_BOMB = 4
TYPE_5_KING_BOMB = 5
TYPE_6_3_1 = 6
TYPE_7_3_2 = 7
TYPE_8_SERIAL_SINGLE = 8
TYPE_9_SERIAL_PAIR = 9
TYPE_10_SERIAL_TRIPLE = 10
TYPE_11_SERIAL_3_1 = 11
TYPE_12_SERIAL_3_2 = 12
TYPE_13_4_2 = 13
TYPE_14_4_22 = 14
TYPE_15_WRONG = 15

MIN_SINGLE_CARDS = 5
MIN_PAIRS = 3
MIN_TRIPLES = 2


def normalize_rank(token: str) -> str:
    key = token.strip().upper()
    if key in REAL_CHAR_TO_RANK:
        return REAL_CHAR_TO_RANK[key]
    if token.strip() in REAL_CHAR_TO_RANK:
        return REAL_CHAR_TO_RANK[token.strip()]
    raise ValueError(f"非法牌面点数: {token!r}")


def ranks_to_env(ranks: Sequence[str]) -> List[int]:
    return sorted(RANK_TO_ENV[normalize_rank(r)] for r in ranks)


def env_to_ranks(env_cards: Sequence[int]) -> List[str]:
    return [ENV_TO_RANK[c] for c in sorted(env_cards)]


def is_valid_card_multiset(ranks: Iterable[str]) -> bool:
    counts = Counter()
    total = 0
    for r in ranks:
        try:
            nr = normalize_rank(r)
        except ValueError:
            return False
        counts[nr] += 1
        total += 1
        if counts[nr] > FULL_DECK_COUNTS[nr]:
            return False
    return total <= 54


def _is_continuous(sorted_unique: List[int]) -> bool:
    if not sorted_unique:
        return False
    if sorted_unique[-1] >= 17:  # 2, 小王, 大王不能入顺子/连对/飞机
        return False
    return all(sorted_unique[i + 1] - sorted_unique[i] == 1 for i in range(len(sorted_unique) - 1))


def get_move_type(env_cards: Sequence[int]) -> Dict[str, int]:
    """解析牌型，返回 {"type": int, "rank": int, "len": int}。"""
    cards = sorted(env_cards)
    n = len(cards)
    if n == 0:
        return {"type": TYPE_0_PASS, "rank": 0, "len": 0}

    counts = Counter(cards)
    unique = sorted(counts.keys())

    if n == 1:
        return {"type": TYPE_1_SINGLE, "rank": cards[0], "len": 1}
    if n == 2:
        if cards == [20, 30]:
            return {"type": TYPE_5_KING_BOMB, "rank": 30, "len": 2}
        if len(unique) == 1:
            return {"type": TYPE_2_PAIR, "rank": cards[0], "len": 2}
        return {"type": TYPE_15_WRONG, "rank": 0, "len": 0}
    if n == 3:
        if len(unique) == 1:
            return {"type": TYPE_3_TRIPLE, "rank": cards[0], "len": 3}
        return {"type": TYPE_15_WRONG, "rank": 0, "len": 0}
    if n == 4:
        if len(unique) == 1:
            return {"type": TYPE_4_BOMB, "rank": cards[0], "len": 4}
        triples = [r for r, c in counts.items() if c == 3]
        if len(triples) == 1:
            return {"type": TYPE_6_3_1, "rank": triples[0], "len": 4}
        return {"type": TYPE_15_WRONG, "rank": 0, "len": 0}

    # 5 张及以上
    if n == 5:
        triples = [r for r, c in counts.items() if c == 3]
        pairs = [r for r, c in counts.items() if c == 2]
        if len(triples) == 1 and len(pairs) == 1:
            return {"type": TYPE_7_3_2, "rank": triples[0], "len": 5}

    # 单顺
    if n >= MIN_SINGLE_CARDS and len(unique) == n and _is_continuous(unique):
        return {"type": TYPE_8_SERIAL_SINGLE, "rank": unique[0], "len": n}

    # 连对
    if n >= MIN_PAIRS * 2 and n % 2 == 0 and all(c == 2 for c in counts.values()) and _is_continuous(unique):
        return {"type": TYPE_9_SERIAL_PAIR, "rank": unique[0], "len": n // 2}

    # 纯飞机 (连续三张)
    if n >= MIN_TRIPLES * 3 and n % 3 == 0 and all(c == 3 for c in counts.values()) and _is_continuous(unique):
        return {"type": TYPE_10_SERIAL_TRIPLE, "rank": unique[0], "len": n // 3}

    # 四带二单 (n=6)
    if n == 6:
        quads = [r for r, c in counts.items() if c == 4]
        if len(quads) == 1:
            return {"type": TYPE_13_4_2, "rank": quads[0], "len": 6}

    # 四带二对 (n=8)
    if n == 8:
        quads = [r for r, c in counts.items() if c == 4]
        if len(quads) == 1:
            rem = [c for r, c in counts.items() if r != quads[0]]
            # M2: 仅接受两个各不相同的对子; 剩余四张同点 (炸弹拆成两个同点对子) 不合法;
            # 两个四张 (如 [7777,8888]) 亦不合法, 不得把另一炸弹拆对当翼
            if sorted(rem) == [2, 2]:
                return {"type": TYPE_14_4_22, "rank": quads[0], "len": 8}

    # 飞机带单翼 (k*4)
    if n >= MIN_TRIPLES * 4 and n % 4 == 0:
        k = n // 4
        cand = sorted(r for r, c in counts.items() if c >= 3 and r < 17)
        for i in range(len(cand) - k + 1):
            seq = cand[i : i + k]
            if not _is_continuous(seq):
                continue
            rem = counts.copy()
            for r in seq:
                rem[r] -= 3
            # Wings are k single cards: they may share a rank (e.g.
            # 333444+55), matching kwai/DouZero and the classic rule
            # "三顺+同数量的单牌", but may not use a body rank.
            wing_ranks = [r for r, v in rem.items() if v > 0]
            if sum(rem.values()) == k and not any(r in seq for r in wing_ranks):
                return {"type": TYPE_11_SERIAL_3_1, "rank": seq[0], "len": k}

    # 飞机带双翼 (k*5)
    if n >= MIN_TRIPLES * 5 and n % 5 == 0:
        k = n // 5
        cand = sorted(r for r, c in counts.items() if c >= 3 and r < 17)
        for i in range(len(cand) - k + 1):
            seq = cand[i : i + k]
            if not _is_continuous(seq):
                continue
            rem_counts = counts.copy()
            for r in seq:
                rem_counts[r] -= 3
            # M2: 翼对必须是 k 个各不相同的对子: 不得与飞机本体同点,
            # 炸弹拆成两个同点对子 (如 [333,444,5555] 误认 55/55 为翼) 不合法
            wing_ranks = [r for r, v in rem_counts.items() if v > 0]
            if (
                len(wing_ranks) == k
                and all(rem_counts[r] == 2 for r in wing_ranks)
                and not any(r in seq for r in wing_ranks)
            ):
                return {"type": TYPE_12_SERIAL_3_2, "rank": seq[0], "len": k}

    return {"type": TYPE_15_WRONG, "rank": 0, "len": 0}


def can_beat(move: Sequence[int], rival_move: Sequence[int]) -> bool:
    """判断 move 是否合法且能压过 rival_move。"""
    m_info = get_move_type(move)
    if m_info["type"] == TYPE_15_WRONG:
        return False
    if not rival_move:
        return m_info["type"] != TYPE_0_PASS

    r_info = get_move_type(rival_move)
    # M28: 对手牌型非法 (TYPE_15_WRONG) 或为空 (TYPE_0_PASS) 时不可被压制
    if r_info["type"] in (TYPE_15_WRONG, TYPE_0_PASS):
        return False
    if m_info["type"] == TYPE_0_PASS:
        return True  # 跟牌阶段允许不出

    if r_info["type"] == TYPE_5_KING_BOMB:
        return False
    if m_info["type"] == TYPE_5_KING_BOMB:
        return True
    if m_info["type"] == TYPE_4_BOMB:
        if r_info["type"] == TYPE_4_BOMB:
            return m_info["rank"] > r_info["rank"]
        return True
    if m_info["type"] == r_info["type"] and m_info["len"] == r_info["len"]:
        return m_info["rank"] > r_info["rank"]
    return False


class MovesGenerator:
    """给定手牌 (DouZero env 整数列表)，枚举全部合法出牌组合。"""

    def __init__(self, hand_env: Sequence[int]):
        self.cards = sorted(hand_env)
        self.counts = Counter(self.cards)
        self.singles = sorted(self.counts.keys())
        self.pairs = sorted(r for r, c in self.counts.items() if c >= 2)
        self.triples = sorted(r for r, c in self.counts.items() if c >= 3)
        self.quads = sorted(r for r, c in self.counts.items() if c >= 4)

    def gen_singles(self) -> List[List[int]]:
        return [[r] for r in self.singles]

    def gen_pairs(self) -> List[List[int]]:
        return [[r, r] for r in self.pairs]

    def gen_triples(self) -> List[List[int]]:
        return [[r, r, r] for r in self.triples]

    def gen_bombs(self) -> List[List[int]]:
        return [[r, r, r, r] for r in self.quads]

    def gen_king_bomb(self) -> List[List[int]]:
        if 20 in self.counts and 30 in self.counts:
            return [[20, 30]]
        return []

    def gen_3_1(self) -> List[List[int]]:
        moves: List[List[int]] = []
        for t in self.triples:
            for s in self.singles:
                if s != t:
                    moves.append(sorted([t, t, t, s]))
        return moves

    def gen_3_2(self) -> List[List[int]]:
        moves: List[List[int]] = []
        for t in self.triples:
            for p in self.pairs:
                if p != t:
                    moves.append(sorted([t, t, t, p, p]))
        return moves

    def _gen_serial(self, ranks: List[int], repeat: int, min_len: int) -> List[List[int]]:
        valid = [r for r in ranks if r < 17]
        moves: List[List[int]] = []
        n = len(valid)
        for i in range(n):
            for j in range(i + min_len, n + 1):
                seq = valid[i:j]
                if _is_continuous(seq):
                    move: List[int] = []
                    for r in seq:
                        move.extend([r] * repeat)
                    moves.append(move)
                else:
                    break
        return moves

    def gen_serial_singles(self, exact_len: Optional[int] = None) -> List[List[int]]:
        all_s = self._gen_serial(self.singles, 1, MIN_SINGLE_CARDS)
        if exact_len is not None:
            return [m for m in all_s if len(m) == exact_len]
        return all_s

    def gen_serial_pairs(self, exact_pairs: Optional[int] = None) -> List[List[int]]:
        all_p = self._gen_serial(self.pairs, 2, MIN_PAIRS)
        if exact_pairs is not None:
            return [m for m in all_p if len(m) == exact_pairs * 2]
        return all_p

    def gen_serial_triples(self, exact_triples: Optional[int] = None) -> List[List[int]]:
        all_t = self._gen_serial(self.triples, 3, MIN_TRIPLES)
        if exact_triples is not None:
            return [m for m in all_t if len(m) == exact_triples * 3]
        return all_t

    def gen_serial_3_1(self, exact_triples: Optional[int] = None) -> List[List[int]]:
        moves: List[List[int]] = []
        seen = set()
        for base in self.gen_serial_triples(exact_triples):
            k = len(base) // 3
            plane_ranks = set(base)
            rem = self.counts.copy()
            for r in base:
                rem[r] -= 1
            # Wings are k single cards drawn from outside the body ranks;
            # two wings may share a rank (333444+55 is legal).
            wing_pool = []
            for r, c in sorted(rem.items()):
                if r not in plane_ranks:
                    wing_pool.extend([r] * c)
            if len(wing_pool) < k:
                continue
            for wings in set(combinations(wing_pool, k)):
                full = tuple(sorted(base + list(wings)))
                if full not in seen:
                    seen.add(full)
                    moves.append(list(full))
        return moves

    def gen_serial_3_2(self, exact_triples: Optional[int] = None) -> List[List[int]]:
        moves: List[List[int]] = []
        seen = set()
        for base in self.gen_serial_triples(exact_triples):
            k = len(base) // 3
            rem = self.counts.copy()
            for r in base:
                rem[r] -= 1
            # M2: 每点最多一个对子, 炸弹不得拆成两个同点对子当翼
            pair_pool: List[int] = []
            for r, c in sorted(rem.items()):
                if c >= 2:
                    pair_pool.append(r)
            if len(pair_pool) < k:
                continue
            for pair_ranks in set(combinations(pair_pool, k)):
                wings: List[int] = []
                for pr in pair_ranks:
                    wings.extend([pr, pr])
                full = tuple(sorted(base + wings))
                if full not in seen:
                    seen.add(full)
                    moves.append(list(full))
        return moves

    def gen_4_2(self) -> List[List[int]]:
        moves: List[List[int]] = []
        seen = set()
        for q in self.quads:
            rem = self.counts.copy()
            rem[q] -= 4
            pool: List[int] = []
            for r, c in sorted(rem.items()):
                pool.extend([r] * c)
            for wings in set(combinations(pool, 2)):
                full = tuple(sorted([q, q, q, q, wings[0], wings[1]]))
                if full not in seen:
                    seen.add(full)
                    moves.append(list(full))
        return moves

    def gen_4_22(self) -> List[List[int]]:
        moves: List[List[int]] = []
        seen = set()
        for q in self.quads:
            rem = self.counts.copy()
            rem[q] -= 4
            # M2: 每点最多一个对子, 炸弹不得拆成两个同点对子当翼
            pair_pool: List[int] = []
            for r, c in sorted(rem.items()):
                if c >= 2:
                    pair_pool.append(r)
            for pr in set(combinations(pair_pool, 2)):
                full = tuple(sorted([q, q, q, q, pr[0], pr[0], pr[1], pr[1]]))
                if full not in seen:
                    seen.add(full)
                    moves.append(list(full))
        return moves

    def gen_all_free_moves(self) -> List[List[int]]:
        moves: List[List[int]] = []
        moves.extend(self.gen_singles())
        moves.extend(self.gen_pairs())
        moves.extend(self.gen_triples())
        moves.extend(self.gen_3_1())
        moves.extend(self.gen_3_2())
        moves.extend(self.gen_serial_singles())
        moves.extend(self.gen_serial_pairs())
        moves.extend(self.gen_serial_triples())
        moves.extend(self.gen_serial_3_1())
        moves.extend(self.gen_serial_3_2())
        moves.extend(self.gen_4_2())
        moves.extend(self.gen_4_22())
        moves.extend(self.gen_bombs())
        moves.extend(self.gen_king_bomb())
        # 去重保持确定顺序
        dedup: List[List[int]] = []
        seen = set()
        for m in moves:
            key = tuple(m)
            if key not in seen:
                seen.add(key)
                dedup.append(m)
        return dedup


class CardRules:
    """供状态层、策略路由与残局算杀统一调用的合法出牌约束器。"""

    @staticmethod
    def generate_legal_moves(hand_env: Sequence[int], rival_move_env: Sequence[int]) -> List[List[int]]:
        gen = MovesGenerator(hand_env)
        if not rival_move_env:
            return gen.gen_all_free_moves()

        r_info = get_move_type(rival_move_env)
        r_type = r_info["type"]
        r_rank = r_info["rank"]
        r_len = r_info["len"]

        # M28: 对手牌型非法 (TYPE_15_WRONG) 或为空 (TYPE_0_PASS) 时无可压制动作, 只能不出
        if r_type in (TYPE_15_WRONG, TYPE_0_PASS):
            return [[]]

        if r_type == TYPE_5_KING_BOMB:
            return [[]]  # 只能不出

        candidates: List[List[int]] = [[]]  # 跟牌永远可以不出

        if r_type == TYPE_1_SINGLE:
            candidates.extend(m for m in gen.gen_singles() if m[0] > r_rank)
        elif r_type == TYPE_2_PAIR:
            candidates.extend(m for m in gen.gen_pairs() if m[0] > r_rank)
        elif r_type == TYPE_3_TRIPLE:
            candidates.extend(m for m in gen.gen_triples() if m[0] > r_rank)
        elif r_type == TYPE_6_3_1:
            candidates.extend(m for m in gen.gen_3_1() if get_move_type(m)["rank"] > r_rank)
        elif r_type == TYPE_7_3_2:
            candidates.extend(m for m in gen.gen_3_2() if get_move_type(m)["rank"] > r_rank)
        elif r_type == TYPE_8_SERIAL_SINGLE:
            candidates.extend(m for m in gen.gen_serial_singles(r_len) if m[0] > r_rank)
        elif r_type == TYPE_9_SERIAL_PAIR:
            candidates.extend(m for m in gen.gen_serial_pairs(r_len) if m[0] > r_rank)
        elif r_type == TYPE_10_SERIAL_TRIPLE:
            candidates.extend(m for m in gen.gen_serial_triples(r_len) if m[0] > r_rank)
        elif r_type == TYPE_11_SERIAL_3_1:
            candidates.extend(m for m in gen.gen_serial_3_1(r_len) if get_move_type(m)["rank"] > r_rank)
        elif r_type == TYPE_12_SERIAL_3_2:
            candidates.extend(m for m in gen.gen_serial_3_2(r_len) if get_move_type(m)["rank"] > r_rank)
        elif r_type == TYPE_13_4_2:
            candidates.extend(m for m in gen.gen_4_2() if get_move_type(m)["rank"] > r_rank)
        elif r_type == TYPE_14_4_22:
            candidates.extend(m for m in gen.gen_4_22() if get_move_type(m)["rank"] > r_rank)
        elif r_type == TYPE_4_BOMB:
            candidates.extend(m for m in gen.gen_bombs() if m[0] > r_rank)
            candidates.extend(gen.gen_king_bomb())
            return candidates

        # 普通牌型可用炸弹和王炸压制
        candidates.extend(gen.gen_bombs())
        candidates.extend(gen.gen_king_bomb())
        return candidates

    @staticmethod
    def is_legal_move(move_env: Sequence[int], legal_moves: Sequence[Sequence[int]]) -> bool:
        target = tuple(sorted(move_env))
        return any(tuple(sorted(lm)) == target for lm in legal_moves)

    @staticmethod
    def subtract_cards(hand_env: Sequence[int], played_env: Sequence[int]) -> List[int]:
        rem = Counter(hand_env)
        for c in played_env:
            if rem[c] <= 0:
                raise ValueError(f"手牌中不存在待扣除的牌: {c}")
            rem[c] -= 1
        out: List[int] = []
        for c in sorted(rem.keys()):
            out.extend([c] * rem[c])
        return out
