"""第 3 层: 游戏状态层 (GameState) — 54 张牌守恒、记牌器帧间差分双锚点与降级开关。

核心设计 (方案第 12、17、25 页):
1. 角色映射以地主帽子图标为主，底牌归属与 20/17 张数仅作交叉校验。
2. 底牌展开后在首手未出前一次性读取并锁存 (bottom_cards_locked)，防止后续置灰误读。
3. 记牌器帧间差分 + 54 张守恒双锚点: 对手出牌以记牌器帧间差分为准、牌面识别为辅;
   动画遮挡漏看一手时，先按张数差 + 记牌器差分 + 剩余牌库反推，反推不出立即置
   state_synced=False，本局剩余回合禁调深度模型、降级纯规则，严禁硬凑历史。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from game.card_rules import (
    ALL_RANKS,
    FULL_DECK_COUNTS,
    TYPE_4_BOMB,
    TYPE_5_KING_BOMB,
    env_to_ranks,
    get_move_type,
    is_valid_card_multiset,
    normalize_rank,
    ranks_to_env,
)
from vision.types import DetectionResult


SEAT_ORDER = ("me", "right", "left")  # 欢乐斗地主逆时针出牌: 我 -> 右家(下家) -> 左家(上家) -> 我


@dataclass
class PlayEvent:
    seat: str                # me | left | right
    role: str                # landlord | landlord_up | landlord_down
    cards_env: List[int]     # 空列表表示不出 (pass)
    source: str = "visual"   # visual | tracker_diff | reconstructed


class GameState:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.my_hand_env: List[int] = []
        self.bottom_cards_env: List[int] = []
        self.bottom_cards_locked: bool = False

        # 座位 -> 角色映射 ("me" / "left" / "right" -> "landlord" / "landlord_up" / "landlord_down")
        self.landlord_seat: str = "unknown"
        self.seat_to_role: Dict[str, str] = {}
        self.role_to_seat: Dict[str, str] = {}

        # 各家剩余张数
        self.num_cards_left: Dict[str, int] = {"me": 17, "left": 17, "right": 17}

        # 出牌历史 (严格按轮次记录，供 DouZero / 算杀编码)
        self.play_history: List[PlayEvent] = []
        self.played_by_seat: Dict[str, List[int]] = {"me": [], "left": [], "right": []}
        self.last_move_by_seat: Dict[str, List[int]] = {"me": [], "left": [], "right": []}

        # 明牌信息 (如左家明牌)
        self.mingpai_by_seat: Dict[str, List[int]] = {"left": [], "right": []}

        # 炸弹计数 (用于倍数/DouZero 特征编码)
        self.bomb_num: int = 0

        # 记牌器上一帧权威计数 (15 列: 点数 -> 两家对手合计剩余张数)
        self.last_tracker_counts: Optional[Dict[str, int]] = None

        # 状态同步守恒开关: False 时策略路由第 0 级直接禁调深度模型与算杀
        self.state_synced: bool = False
        self.desync_reason: str = ""
        self.repaired_count: int = 0

    @property
    def my_role(self) -> str:
        return self.seat_to_role.get("me", "unknown")

    def initialize_round(
        self,
        my_hand_ranks: Sequence[str],
        landlord_seat: str,
        bottom_cards_ranks: Optional[Sequence[str]] = None,
        tracker_counts: Optional[Dict[str, int]] = None,
    ) -> bool:
        """在 DOUBLING -> 首手前初始化本局账本并锁存底牌。"""
        self.reset()
        if landlord_seat not in ("me", "left", "right"):
            self.mark_desync(f"未知地主座位: {landlord_seat}")
            return False

        self.landlord_seat = landlord_seat
        self._build_role_mapping(landlord_seat)

        if not is_valid_card_multiset(my_hand_ranks):
            self.mark_desync("初始化手牌非法")
            return False

        self.my_hand_env = ranks_to_env(my_hand_ranks)
        expected_my = 20 if landlord_seat == "me" else 17
        self.num_cards_left = {
            "me": len(self.my_hand_env),
            "left": 20 if landlord_seat == "left" else 17,
            "right": 20 if landlord_seat == "right" else 17,
        }

        if bottom_cards_ranks and len(bottom_cards_ranks) == 3 and is_valid_card_multiset(bottom_cards_ranks):
            self.bottom_cards_env = ranks_to_env(bottom_cards_ranks)
            self.bottom_cards_locked = True

        if tracker_counts is not None:
            self.last_tracker_counts = {normalize_rank(k): int(v) for k, v in tracker_counts.items()}

        if len(self.my_hand_env) != expected_my:
            self.mark_desync(f"初始化手牌张数不符: 期望 {expected_my}, 实测 {len(self.my_hand_env)}")
            return False

        if not self.verify_conservation():
            return False

        self.state_synced = True
        self.desync_reason = ""
        return True

    def _build_role_mapping(self, landlord_seat: str) -> None:
        """欢乐斗地主逆时针: 我 -> 右(下家) -> 左(上家) -> 我。

        DouZero 角色定义:
        - landlord: 地主
        - landlord_down: 地主下家 (地主之后出牌)
        - landlord_up: 地主上家 (地主之前出牌)
        """
        if landlord_seat == "me":
            mapping = {"me": "landlord", "right": "landlord_down", "left": "landlord_up"}
        elif landlord_seat == "right":
            mapping = {"right": "landlord", "left": "landlord_down", "me": "landlord_up"}
        else:  # left is landlord
            mapping = {"left": "landlord", "me": "landlord_down", "right": "landlord_up"}
        self.seat_to_role = mapping
        self.role_to_seat = {role: seat for seat, role in mapping.items()}

    def lock_bottom_cards_if_needed(self, bottom_ranks: Sequence[str]) -> bool:
        """首手出牌前一次性锁存底牌，锁存后不再重读 (避免置灰误判)。"""
        if self.bottom_cards_locked:
            return True
        if len(bottom_ranks) == 3 and is_valid_card_multiset(bottom_ranks):
            self.bottom_cards_env = ranks_to_env(bottom_ranks)
            self.bottom_cards_locked = True
            return True
        return False

    def mark_desync(self, reason: str) -> None:
        self.state_synced = False
        self.desync_reason = reason

    def compute_tracker_diff(self, new_tracker: Optional[Dict[str, int]]) -> Optional[List[int]]:
        """记牌器帧间差分: 返回两帧之间对手新打出的牌 (env 整数列表)。"""
        if new_tracker is None or self.last_tracker_counts is None:
            return None
        diff_ranks: List[str] = []
        norm_new = {normalize_rank(k): int(v) for k, v in new_tracker.items()}
        for r in ALL_RANKS:
            prev = self.last_tracker_counts.get(r, 0)
            curr = norm_new.get(r, 0)
            if curr > prev:
                # 记牌器剩余张数不应增加，说明读数异常
                return None
            if prev > curr:
                diff_ranks.extend([r] * (prev - curr))
        return ranks_to_env(diff_ranks)

    def record_play(
        self,
        seat: str,
        played_ranks: Sequence[str],
        observed_remaining: Optional[int] = None,
        new_tracker_counts: Optional[Dict[str, int]] = None,
        source: str = "visual",
    ) -> bool:
        """写入一手出牌并进行记牌器差分仲裁 + 54 张守恒校验。"""
        if seat not in ("me", "left", "right"):
            self.mark_desync(f"非法出牌座位: {seat}")
            return False

        visual_env = ranks_to_env(played_ranks) if played_ranks else []
        chosen_env = visual_env
        chosen_source = source

        # 对手出牌时，启用记牌器帧间差分双锚点 (方案第 17 页)
        if seat != "me" and new_tracker_counts is not None:
            diff_env = self.compute_tracker_diff(new_tracker_counts)
            if diff_env is not None:
                if diff_env != visual_env:
                    # 差分优先，用张数变化交叉验证
                    expected_drop = (
                        self.num_cards_left[seat] - observed_remaining
                        if observed_remaining is not None
                        else len(diff_env)
                    )
                    if len(diff_env) == expected_drop:
                        chosen_env = diff_env
                        chosen_source = "tracker_diff"
                    elif len(visual_env) == expected_drop:
                        chosen_env = visual_env
                    else:
                        self.mark_desync(
                            f"对手({seat})牌面识别({visual_env})与记牌器差分({diff_env})及剩余张数({observed_remaining})冲突"
                        )
                        return False
                self.last_tracker_counts = {normalize_rank(k): int(v) for k, v in new_tracker_counts.items()}

        # 校验张数扣减合法性
        if seat == "me":
            rem = Counter(self.my_hand_env)
            for c in chosen_env:
                if rem[c] <= 0:
                    self.mark_desync(f"我方出牌 {chosen_env} 不在当前手牌账本中")
                    return False
                rem[c] -= 1
            new_hand: List[int] = []
            for c in sorted(rem.keys()):
                new_hand.extend([c] * rem[c])
            self.my_hand_env = new_hand
            self.num_cards_left["me"] = len(self.my_hand_env)
        else:
            if len(chosen_env) > self.num_cards_left[seat]:
                self.mark_desync(f"对手({seat})出牌张数超过其剩余张数")
                return False
            self.num_cards_left[seat] -= len(chosen_env)
            if observed_remaining is not None and observed_remaining != self.num_cards_left[seat]:
                # 发现漏看或多看 -> 尝试反推修复
                if not self._try_repair_missed_play(seat, observed_remaining, new_tracker_counts):
                    return False

        # 更新炸弹计数与历史
        m_type = get_move_type(chosen_env)["type"]
        if m_type in (TYPE_4_BOMB, TYPE_5_KING_BOMB):
            self.bomb_num += 1

        role = self.seat_to_role.get(seat, "unknown")
        self.play_history.append(PlayEvent(seat=seat, role=role, cards_env=chosen_env, source=chosen_source))
        self.played_by_seat[seat].extend(chosen_env)
        self.last_move_by_seat[seat] = list(chosen_env)

        # 同步扣除明牌已知集合
        if seat in self.mingpai_by_seat and self.mingpai_by_seat[seat]:
            m_rem = Counter(self.mingpai_by_seat[seat])
            for c in chosen_env:
                if m_rem[c] > 0:
                    m_rem[c] -= 1
            self.mingpai_by_seat[seat] = sorted(c for c, cnt in m_rem.items() for _ in range(cnt))

        return self.verify_conservation()

    def _try_repair_missed_play(
        self,
        seat: str,
        observed_remaining: int,
        new_tracker_counts: Optional[Dict[str, int]],
    ) -> bool:
        """漏看一手时的唯一反推修复 (方案第 25 页): 反推不出立刻降级，绝不硬凑历史。"""
        delta = self.num_cards_left[seat] - observed_remaining
        if delta <= 0:
            self.mark_desync(f"对手({seat})张数异常: 账本 {self.num_cards_left[seat]}, 观测 {observed_remaining}")
            return False

        # 情况 1: 剩余未知牌库总数恰好等于漏看张数，唯一确定
        unknown_pool = self.get_unknown_cards_env()
        if len(unknown_pool) == delta:
            self.num_cards_left[seat] = observed_remaining
            self.played_by_seat[seat].extend(unknown_pool)
            self.play_history.append(
                PlayEvent(seat=seat, role=self.seat_to_role.get(seat, "unknown"), cards_env=unknown_pool, source="reconstructed")
            )
            self.repaired_count += 1
            return self.verify_conservation()

        # 情况 2: 无法唯一反推 -> 严禁猜测，直接降级纯规则
        self.mark_desync(f"漏看对手({seat}) {delta} 张牌且无法唯一反推，本局降级纯规则")
        return False

    def resync_from_frame(self, det: DetectionResult) -> bool:
        """托管解除或异常恢复后的状态重同步: 先对齐当前帧手牌与张数，对不齐则明确降级。"""
        new_hand = ranks_to_env([c.rank for c in det.my_hand]) if det.my_hand else []
        if not new_hand:
            self.mark_desync("重同步时未识别到我方手牌")
            return False

        # 更新最新手牌，供纯规则策略立即安全使用
        self.my_hand_env = new_hand
        self.num_cards_left["me"] = len(new_hand)
        if det.left_count is not None:
            self.num_cards_left["left"] = det.left_count
        if det.right_count is not None:
            self.num_cards_left["right"] = det.right_count
        if det.left_mingpai:
            self.mingpai_by_seat["left"] = ranks_to_env([c.rank for c in det.left_mingpai])

        # 托管期间系统替我出牌会导致历史缺失 -> 按方案第 25 页，除非守恒且账本可对齐，否则置 state_synced=False 走纯规则打完本局
        if not self.verify_conservation():
            return False
        self.mark_desync("托管/异常后历史存在断层，本局降级纯规则直至下局重新初始化")
        return False

    def verify_conservation(self) -> bool:
        """54 张守恒核心校验 (方案第 17 页)。"""
        # 1. 每类点数未超限 (我方手牌 + 三家已出牌 <= 满副牌)
        known_counts = Counter(self.my_hand_env)
        for s in ("me", "left", "right"):
            known_counts.update(self.played_by_seat[s])

        for r, max_cnt in FULL_DECK_COUNTS.items():
            env_val = ranks_to_env([r])[0]
            if known_counts[env_val] > max_cnt:
                self.mark_desync(f"守恒失败: 点数 {r} 已知总数 {known_counts[env_val]} > {max_cnt}")
                return False

        # 2. 总数守恒: 我方手牌 + 已出总数 + 对手剩余张数 == 54
        played_total = sum(len(v) for v in self.played_by_seat.values())
        opp_left_total = self.num_cards_left["left"] + self.num_cards_left["right"]
        total = len(self.my_hand_env) + played_total + opp_left_total
        if total != 54:
            self.mark_desync(
                f"54 张守恒失败: 我手牌({len(self.my_hand_env)}) + 已出({played_total}) + 对手余牌({opp_left_total}) = {total}"
            )
            return False

        # 3. 若记牌器可读，校验记牌器总数 == 两家对手剩余总数
        if self.last_tracker_counts is not None:
            tracker_sum = sum(self.last_tracker_counts.values())
            if tracker_sum != opp_left_total:
                self.mark_desync(f"记牌器合计({tracker_sum})与对手剩余张数合计({opp_left_total})不一致")
                return False

        return True

    def get_unknown_cards_env(self) -> List[int]:
        """返回对手两家合计持有的未知牌列表 (54 - 我手牌 - 三家已出)。"""
        rem = Counter()
        for r, cnt in FULL_DECK_COUNTS.items():
            rem[ranks_to_env([r])[0]] = cnt
        for c in self.my_hand_env:
            rem[c] -= 1
        for s in ("me", "left", "right"):
            for c in self.played_by_seat[s]:
                rem[c] -= 1
        out: List[int] = []
        for c in sorted(rem.keys()):
            if rem[c] > 0:
                out.extend([c] * rem[c])
        return out

    def get_rival_move_env(self) -> List[int]:
        """获取当前需要我方压制的最近一手有效出牌；若两家都 pass 或首攻，返回空列表。"""
        if not self.play_history:
            return []
        # 往前找最近两手，若连续两手非空为空则返回空 (获得自由出牌权)
        recent = self.play_history[-2:]
        for ev in reversed(recent):
            if ev.seat == "me":
                return []
            if ev.cards_env:
                return list(ev.cards_env)
        return []

    def get_last_non_pass_seat(self) -> Optional[str]:
        for ev in reversed(self.play_history):
            if ev.cards_env:
                return ev.seat
        return None

    def is_teammate_leading(self) -> bool:
        """我方为农民且当前牌权在另一位农民队友手中。"""
        if self.my_role == "landlord" or self.my_role == "unknown":
            return False
        leader = self.get_last_non_pass_seat()
        if leader is None or leader == "me":
            return False
        return leader != self.landlord_seat

    def total_cards_left(self) -> int:
        return sum(self.num_cards_left.values())

    def to_douzero_infoset(self) -> Dict[str, object]:
        """构造与 kwai/DouZero InfoSet 对齐的标准字典，供统一 engine_adapter 编码。"""
        return {
            "player_position": self.my_role,
            "player_hand_cards": list(self.my_hand_env),
            "num_cards_left_dict": {
                self.seat_to_role.get(s, s): cnt for s, cnt in self.num_cards_left.items()
            },
            "three_landlord_cards": list(self.bottom_cards_env),
            "card_play_action_seq": [list(ev.cards_env) for ev in self.play_history],
            "other_hand_cards": self.get_unknown_cards_env(),
            "last_move": self.get_rival_move_env(),
            "last_two_moves": [list(ev.cards_env) for ev in self.play_history[-2:]],
            "last_move_dict": {
                self.seat_to_role.get(s, s): list(m) for s, m in self.last_move_by_seat.items()
            },
            "played_cards": {
                self.seat_to_role.get(s, s): list(m) for s, m in self.played_by_seat.items()
            },
            "all_handcards": {
                self.seat_to_role.get("left", "left"): list(self.mingpai_by_seat.get("left", [])),
                self.seat_to_role.get("right", "right"): list(self.mingpai_by_seat.get("right", [])),
            },
            "bomb_num": self.bomb_num,
            "state_synced": self.state_synced,
        }
