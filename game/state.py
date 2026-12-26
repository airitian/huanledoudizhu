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
    TYPE_15_WRONG,
    can_beat,
    env_to_ranks,
    get_move_type,
    is_valid_card_multiset,
    normalize_rank,
    ranks_to_env,
)
from utils.logging_setup import get_logger, log_warning
from vision.types import DetectionResult

logger = get_logger("game.state")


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
        # Last non-pass move per seat, for router rules. DouZero's
        # last_move_dict has different semantics (pass overwrites with []);
        # to_douzero_infoset derives that from play_history.
        self.last_move_by_seat: Dict[str, List[int]] = {"me": [], "left": [], "right": []}
        # Offline ablation only: reproduce the pre-2026-12-24 infoset where
        # a pass did not overwrite last_move_dict. Never enable in play.
        self.legacy_last_move_dict: bool = False

        # 明牌信息 (如左家明牌)
        self.mingpai_by_seat: Dict[str, List[int]] = {"left": [], "right": []}

        # 炸弹计数 (用于倍数/DouZero 特征编码)
        self.bomb_num: int = 0

        # 记牌器上一帧权威计数 (15 列: 点数 -> 两家对手合计剩余张数)
        self.last_tracker_counts: Optional[Dict[str, int]] = None
        # Current decision only. Big and small joker counts outside my hand.
        self.joker_counts: Optional[Tuple[int, int]] = None

        # 状态同步守恒开关: False 时策略路由第 0 级直接禁调深度模型与算杀
        self.state_synced: bool = False
        self.desync_reason: str = ""
        self.repaired_count: int = 0

        # M5: 牌面/记牌器冲突待定 (无张数锚点时等下一帧确认): {seat, visual, diff}
        self._pending_tracker_conflict: Optional[Dict[str, object]] = None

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

        # M4: 点数解析异常 -> 置 desync, 不抛 ValueError
        try:
            self.my_hand_env = ranks_to_env(my_hand_ranks)
        except ValueError as e:
            self.mark_desync(f"初始化手牌点数非法: {e}")
            return False
        expected_my = 20 if landlord_seat == "me" else 17
        self.num_cards_left = {
            "me": len(self.my_hand_env),
            "left": 20 if landlord_seat == "left" else 17,
            "right": 20 if landlord_seat == "right" else 17,
        }

        if bottom_cards_ranks and len(bottom_cards_ranks) == 3 and is_valid_card_multiset(bottom_cards_ranks):
            try:
                self.bottom_cards_env = ranks_to_env(bottom_cards_ranks)
            except ValueError as e:
                self.mark_desync(f"底牌点数非法: {e}")
                return False
            self.bottom_cards_locked = True

        if tracker_counts is not None:
            try:
                self.last_tracker_counts = {normalize_rank(k): int(v) for k, v in tracker_counts.items()}
            except (ValueError, TypeError) as e:
                self.mark_desync(f"记牌器初始读数非法: {e}")
                return False

        if len(self.my_hand_env) != expected_my:
            self.mark_desync(f"初始化手牌张数不符: 期望 {expected_my}, 实测 {len(self.my_hand_env)}")
            return False

        # M29: 初始化跨表校验 (手牌 + 底牌 / 记牌器每点总数 <= 满副牌)
        if not self._check_init_deck_consistency():
            return False

        if not self.verify_conservation():
            return False

        self.state_synced = True
        self.desync_reason = ""
        logger.info("牌局初始化: role=%s 手牌=%d张 底牌已锁=%s", self.my_role, len(self.my_hand_env), self.bottom_cards_locked)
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

    def _check_init_deck_consistency(self) -> bool:
        """M29: 初始化跨表校验 — 手牌 + 底牌 (+ 记牌器) 每点总数不得超过满副牌。

        - 我方为地主时底牌已包含在 20 张手牌中, 须为手牌子集;
        - 我方为农民时手牌 + 地主底牌同点总数不得超限
          (如手牌 4 张 A + 底牌 [A, A, 8] 共 6 张 A, 必须失败);
        - 记牌器为两家对手剩余牌 (含地主底牌), 手牌 + 记牌器同点总数不得超限。
        """
        hand_counts = Counter(self.my_hand_env)
        if self.bottom_cards_env:
            bc = Counter(self.bottom_cards_env)
            if self.landlord_seat == "me":
                for c, n in bc.items():
                    if hand_counts[c] < n:
                        self.mark_desync(f"初始化越限: 底牌 {env_to_ranks([c])} 不在我方手牌中")
                        return False
            else:
                for c, n in bc.items():
                    rank = env_to_ranks([c])[0]
                    if hand_counts[c] + n > FULL_DECK_COUNTS[rank]:
                        self.mark_desync(
                            f"初始化越限: 手牌 + 底牌中 {rank} 共 {hand_counts[c] + n} 张 > {FULL_DECK_COUNTS[rank]}"
                        )
                        return False
        if self.last_tracker_counts is not None:
            try:
                tracker_env: Counter = Counter()
                for k, v in self.last_tracker_counts.items():
                    tracker_env[ranks_to_env([k])[0]] += int(v)
            except (ValueError, TypeError) as e:
                self.mark_desync(f"记牌器初始读数非法: {e}")
                return False
            for c, n in tracker_env.items():
                rank = env_to_ranks([c])[0]
                if hand_counts[c] + n > FULL_DECK_COUNTS[rank]:
                    self.mark_desync(
                        f"初始化越限: 手牌 + 记牌器中 {rank} 共 {hand_counts[c] + n} 张 > {FULL_DECK_COUNTS[rank]}"
                    )
                    return False
        return True

    def lock_bottom_cards_if_needed(self, bottom_ranks: Sequence[str]) -> bool:
        """首手出牌前一次性锁存底牌，锁存后不再重读 (避免置灰误判)。"""
        if self.bottom_cards_locked:
            return True
        if self.play_history:
            return False
        if len(bottom_ranks) == 3 and is_valid_card_multiset(bottom_ranks):
            bottom = ranks_to_env(bottom_ranks)
            pool = self.my_hand_env if self.landlord_seat == "me" else self.get_unknown_cards_env()
            if Counter(bottom) - Counter(pool):
                return False
            self.bottom_cards_env = bottom
            self.bottom_cards_locked = True
            return True
        return False

    def mark_desync(self, reason: str) -> None:
        if self.state_synced or self.desync_reason != reason:
            log_warning(logger, "E_STATE_DESYNC", "状态不同步, 本局降级纯规则: %s", reason)
        self.state_synced = False
        self.desync_reason = reason

    def compute_tracker_diff(self, new_tracker: Optional[Dict[str, int]]) -> Optional[List[int]]:
        """记牌器帧间差分: 返回两帧之间对手新打出的牌 (env 整数列表)。"""
        if new_tracker is None or self.last_tracker_counts is None:
            return None
        # M4: 点数解析异常 -> 返回 None, 不抛 ValueError
        try:
            norm_new = {normalize_rank(k): int(v) for k, v in new_tracker.items()}
        except (ValueError, TypeError):
            return None
        # M4: 缺任一期望点数键即不可信 (缺键 != 0)
        if any(r not in norm_new for r in ALL_RANKS):
            return None
        diff_ranks: List[str] = []
        for r in ALL_RANKS:
            prev = self.last_tracker_counts.get(r, 0)
            curr = norm_new.get(r, 0)
            if curr > prev:
                # 记牌器剩余张数不应增加，说明读数异常
                return None
            if prev > curr:
                diff_ranks.extend([r] * (prev - curr))
        try:
            return ranks_to_env(diff_ranks)
        except ValueError:
            return None

    def expected_next_seat(self) -> Optional[str]:
        """Seat that must act next: landlord leads, then me -> right -> left."""
        if self.landlord_seat not in SEAT_ORDER:
            return None
        if not self.play_history:
            return self.landlord_seat
        last = self.play_history[-1].seat
        if last not in SEAT_ORDER:
            return None
        return SEAT_ORDER[(SEAT_ORDER.index(last) + 1) % len(SEAT_ORDER)]

    def trick_to_beat(self) -> Tuple[Optional[str], List[int]]:
        """(leader seat, cards) of the current trick, or (None, []) on a free lead.

        Two passes after a play return the lead to that player, so the trick
        is closed; a single pass leaves the earlier play to beat. This is
        seat-agnostic, unlike get_rival_move_env which is for my decision.
        """
        passes = 0
        for ev in reversed(self.play_history):
            if ev.cards_env:
                if passes >= 2:
                    return None, []
                return ev.seat, list(ev.cards_env)
            passes += 1
        return None, []

    def record_play(
        self,
        seat: str,
        played_ranks: Sequence[str],
        observed_remaining: Optional[int] = None,
        new_tracker_counts: Optional[Dict[str, int]] = None,
        source: str = "visual",
    ) -> bool:
        """写入一手出牌并进行记牌器差分仲裁 + 54 张守恒校验。

        Turn order and beating relation are validated before any ledger
        mutation: an out-of-turn seat, a pass on a free lead, or a play
        that does not beat the current trick is rejected and marks desync
        instead of polluting history (audit 2026-12-26 item 4).
        """
        self.joker_counts = None
        if seat not in ("me", "left", "right"):
            self.mark_desync(f"非法出牌座位: {seat}")
            return False
        expected = self.expected_next_seat()
        if expected is None:
            self.mark_desync("地主座位未知, 无法校验出牌轮次")
            return False
        if seat != expected:
            self.mark_desync(f"出牌轮次错误: 应由 {expected} 出牌, 收到 {seat}")
            return False
        if self.play_history and any(n == 0 for n in self.num_cards_left.values()):
            self.mark_desync("牌局已结束 (有玩家出完), 拒绝继续记牌")
            return False
        if self.num_cards_left[seat] <= 0:
            self.mark_desync(f"{seat} 已无剩余牌, 拒绝记牌")
            return False

        # M4: 点数解析异常 -> 置 desync, 不抛 ValueError
        try:
            visual_env = ranks_to_env(played_ranks) if played_ranks else []
        except ValueError as e:
            self.mark_desync(f"出牌点数非法: {e}")
            return False
        chosen_env = visual_env
        chosen_source = source
        recon_env: List[int] = []

        # 对手出牌时，启用记牌器帧间差分双锚点 (方案第 17 页)
        if seat != "me":
            # B9: 本帧无记牌器读数时旧记牌器已过期, 置空以跳过守恒步骤 3,
            # 否则陈旧记牌器合计必与新剩余张数冲突而误判 desync
            if new_tracker_counts is None:
                self.last_tracker_counts = None
            else:
                try:
                    norm_tracker = {normalize_rank(k): int(v) for k, v in new_tracker_counts.items()}
                except (ValueError, TypeError) as e:
                    self.mark_desync(f"记牌器读数非法: {e}")
                    return False
                if self.last_tracker_counts is None:
                    # 无基线 (首帧或 B9 置空后): 以本帧为基线, 不做差分仲裁
                    self.last_tracker_counts = norm_tracker
                else:
                    diff_env = self.compute_tracker_diff(new_tracker_counts)
                    if diff_env is not None:
                        arb = self._arbitrate_opponent_play(
                            seat, visual_env, diff_env, observed_remaining, source
                        )
                        if arb is None:
                            return False
                        chosen_env, chosen_source = arb
                    # 差分不可信 (缺键/读数异常) 时不更新基线, 沿用旧基线等下一帧
                    if diff_env is not None:
                        self.last_tracker_counts = norm_tracker

        # M28: 非法牌型 (TYPE_15_WRONG) 拒绝入账, 不写历史;
        # 但若张数显示有漏看且将走修复路径, 先不判 — 待修复合并后再复核
        # (动画遮挡下只看到顺子局部 [3,4] 本身不成牌型, 修复补齐后才合法)
        repair_pending = (
            seat != "me"
            and observed_remaining is not None
            and observed_remaining != self.num_cards_left[seat] - len(chosen_env)
        )
        if not repair_pending and chosen_env and get_move_type(chosen_env)["type"] == TYPE_15_WRONG:
            self.mark_desync(f"拒绝非法牌型入账: seat={seat} cards={chosen_env}")
            return False

        # Resolve a missed-play repair before mutating the ledger, so a
        # rejected move (illegal type / does not beat the trick / cards not
        # in the pool) leaves hand, counts and history untouched.
        if seat != "me":
            if len(chosen_env) > self.num_cards_left[seat]:
                self.mark_desync(f"对手({seat})出牌张数超过其剩余张数")
                return False
            if observed_remaining is not None and observed_remaining != self.num_cards_left[seat] - len(chosen_env):
                # 发现漏看或多看 -> 尝试反推修复, 修复结果并入当手事件
                recon = self._try_repair_missed_play(seat, observed_remaining, chosen_env)
                if recon is None:
                    return False
                recon_env = recon
                chosen_env = sorted(list(chosen_env) + list(recon_env))
                # M28: 合并后复核牌型合法性
                if get_move_type(chosen_env)["type"] == TYPE_15_WRONG:
                    self.mark_desync(f"漏看修复合并后牌型非法: seat={seat} cards={chosen_env}")
                    return False

        # Beating relation against the current trick (item 4): a pass is
        # legal only facing a rival play; a free lead must play a card;
        # any non-pass must beat the trick leader's cards.
        leader, trick_env = self.trick_to_beat()
        if not can_beat(chosen_env, trick_env):
            if not chosen_env:
                self.mark_desync(f"自由领出不能过牌: seat={seat}")
            elif not trick_env:
                self.mark_desync(f"拒绝非法牌型入账: seat={seat} cards={chosen_env}")
            else:
                self.mark_desync(
                    f"出牌未压过当前牌权: seat={seat} cards={chosen_env} "
                    f"trick_leader={leader} trick={trick_env}")
            return False

        # Cards must come from the seat's own pool (my hand / unknown pool).
        pool = Counter(self.my_hand_env) if seat == "me" else Counter(self.get_unknown_cards_env())
        if Counter(chosen_env) - pool:
            self.mark_desync(f"出牌 {chosen_env} 不在 {seat} 的可用牌池中")
            return False

        # 校验通过, 才扣减张数
        if seat == "me":
            rem = Counter(self.my_hand_env)
            for c in chosen_env:
                rem[c] -= 1
            self.my_hand_env = [c for c in sorted(rem) for _ in range(rem[c]) if rem[c] > 0]
            self.num_cards_left["me"] = len(self.my_hand_env)
        else:
            self.num_cards_left[seat] -= len(chosen_env)
            if observed_remaining is not None:
                self.num_cards_left[seat] = observed_remaining

        # 更新炸弹计数与历史
        m_type = get_move_type(chosen_env)["type"]
        if m_type in (TYPE_4_BOMB, TYPE_5_KING_BOMB):
            self.bomb_num += 1
        elif recon_env and get_move_type(recon_env)["type"] in (TYPE_4_BOMB, TYPE_5_KING_BOMB):
            # M3: 修复补回的部分本身就是炸弹 (合并后未必仍是炸弹牌型)
            self.bomb_num += 1

        role = self.seat_to_role.get(seat, "unknown")
        self.play_history.append(PlayEvent(seat=seat, role=role, cards_env=chosen_env, source=chosen_source))
        self.played_by_seat[seat].extend(chosen_env)
        # 不出 (pass) 不覆盖该座上一手真实出牌, 供 last_move_dict / 牌权判断使用
        if chosen_env:
            self.last_move_by_seat[seat] = list(chosen_env)

        # 同步扣除明牌已知集合
        if seat in self.mingpai_by_seat and self.mingpai_by_seat[seat]:
            m_rem = Counter(self.mingpai_by_seat[seat])
            for c in chosen_env:
                if m_rem[c] > 0:
                    m_rem[c] -= 1
            self.mingpai_by_seat[seat] = sorted(c for c, cnt in m_rem.items() for _ in range(cnt))

        return self.verify_conservation()

    def _arbitrate_opponent_play(
        self,
        seat: str,
        visual_env: List[int],
        diff_env: List[int],
        observed_remaining: Optional[int],
        source: str,
    ) -> Optional[Tuple[List[int], str]]:
        """对手出牌双锚点仲裁, 返回 (chosen_env, chosen_source), 无法裁决时返回 None。

        - 两锚点一致 -> 采信并清除待定冲突;
        - 有张数锚点时按张数差裁决, 两锚点皆不符 -> desync;
        - M5: 无张数锚点时不擅自采信任一锚点, 首帧挂起待定冲突等下一帧确认,
          次帧任一锚点与待定记录一致即采信, 两锚点皆不一致 -> desync。
        """
        if diff_env == visual_env:
            self._clear_pending_conflict(seat)
            return visual_env, source
        if observed_remaining is not None:
            expected_drop = self.num_cards_left[seat] - observed_remaining
            if len(diff_env) == expected_drop:
                self._clear_pending_conflict(seat)
                return diff_env, "tracker_diff"
            if len(visual_env) == expected_drop:
                self._clear_pending_conflict(seat)
                return visual_env, source
            self.mark_desync(
                f"对手({seat})牌面识别({visual_env})与记牌器差分({diff_env})及剩余张数({observed_remaining})冲突"
            )
            return None
        pending = self._pending_tracker_conflict
        if pending is not None and pending.get("seat") == seat:
            if pending.get("diff") == diff_env:
                self._pending_tracker_conflict = None
                return diff_env, "tracker_diff"
            if pending.get("visual") == visual_env:
                self._pending_tracker_conflict = None
                return visual_env, source
            self._pending_tracker_conflict = None
            self.mark_desync(f"对手({seat})连续两帧牌面/记牌器冲突且互不一致, 降级纯规则")
            return None
        self._pending_tracker_conflict = {"seat": seat, "visual": list(visual_env), "diff": list(diff_env)}
        logger.warning(
            "对手(%s)牌面识别与记牌器差分冲突且无张数锚点, 等待下一帧确认: visual=%s diff=%s",
            seat, visual_env, diff_env,
        )
        return None

    def _clear_pending_conflict(self, seat: str) -> None:
        if self._pending_tracker_conflict is not None and self._pending_tracker_conflict.get("seat") == seat:
            self._pending_tracker_conflict = None

    def _try_repair_missed_play(
        self,
        seat: str,
        observed_remaining: int,
        played_env: Sequence[int],
    ) -> Optional[List[int]]:
        """漏看一手时的唯一反推修复 (方案第 25 页): 反推不出立刻降级, 绝不硬凑历史。

        M3: 只与本座可归属的未知牌比较 — 仅当另一家对手已空牌 (剩余未知牌
        可唯一归属本座) 时才反推, 否则直接 desync; 返回补回的牌 (由调用方
        并入当手唯一 PlayEvent), 本函数不写历史、只返回修复牌。
        """
        # Ledger counts are not yet decremented for this play (validation
        # happens before mutation), so the missed count excludes the
        # already-seen cards of this move.
        delta = self.num_cards_left[seat] - len(played_env) - observed_remaining
        if delta <= 0:
            self.mark_desync(f"对手({seat})张数异常: 账本 {self.num_cards_left[seat]}, 观测 {observed_remaining}")
            return None

        other = "left" if seat == "right" else "right"
        if self.num_cards_left[other] != 0:
            self.mark_desync(
                f"漏看对手({seat}) {delta} 张牌, 另一家({other})仍剩 {self.num_cards_left[other]} 张, "
                "未知牌无法唯一归属本座, 本局降级纯规则"
            )
            return None

        # 另一家已空牌: 全部未知牌皆属本座; 扣除本手已见牌后剩余者即漏看部分
        pool = Counter(self.get_unknown_cards_env())
        for c in played_env:
            if pool[c] <= 0:
                self.mark_desync(f"漏看修复异常: 本手已见牌 {c} 不在未知牌库中")
                return None
            pool[c] -= 1
        attributable = sorted(c for c, cnt in pool.items() for _ in range(cnt))
        if len(attributable) != delta:
            self.mark_desync(
                f"漏看对手({seat}) {delta} 张牌, 可归属未知牌 {len(attributable)} 张, 无法唯一反推, 本局降级纯规则"
            )
            return None

        self.repaired_count += 1
        logger.info("漏看一手已唯一反推修复: seat=%s 补 %s", seat, attributable)
        return attributable

    def resync_from_frame(self, det: DetectionResult) -> bool:
        """托管解除或异常恢复后的状态重同步 (M29 真实重同步):
        用当前帧对齐我方手牌/各家张数/明牌/记牌器, 再跑 54 张守恒; 通过则
        恢复 state_synced 并清除旧 desync 标记与待定冲突, 不通过则保持
        desync 走纯规则。守恒本身可兜底历史缺口: 托管代打会使总数 != 54。
        """
        try:
            new_hand = ranks_to_env([c.rank for c in det.my_hand]) if det.my_hand else []
        except ValueError as e:
            self.mark_desync(f"重同步时手牌点数非法: {e}")
            return False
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
            try:
                self.mingpai_by_seat["left"] = ranks_to_env([c.rank for c in det.left_mingpai])
            except ValueError as e:
                self.mark_desync(f"重同步时明牌点数非法: {e}")
                return False

        # 从当前帧重建记牌器基线 (无读数时置空, 跳过守恒步骤 3)
        if det.tracker_counts is not None:
            try:
                self.last_tracker_counts = {normalize_rank(k): int(v) for k, v in det.tracker_counts.items()}
            except (ValueError, TypeError) as e:
                self.mark_desync(f"重同步时记牌器读数非法: {e}")
                return False
        else:
            self.last_tracker_counts = None
        self._pending_tracker_conflict = None

        if not self.verify_conservation():
            return False
        self.state_synced = True
        self.desync_reason = ""
        logger.info("重同步成功: 已恢复同步, 手牌 %d 张", len(new_hand))
        return True

    def verify_conservation(self) -> bool:
        """54 张守恒核心校验 (方案第 17 页)。"""
        # 1. 每类点数未超限 (我方手牌 + 三家已出牌 [+ 已锁底牌] <= 满副牌)
        known_counts = Counter(self.my_hand_env)
        for s in ("me", "left", "right"):
            known_counts.update(self.played_by_seat[s])
        # M29: 地主为对手且地主尚未出过牌时, 已锁底牌计入已知牌
        # (底牌在地主手中未出; 地主一旦出过牌, 底牌是否已出不可分辨, 不再计入防重复)
        if (
            self.bottom_cards_locked
            and self.landlord_seat in ("left", "right")
            and not self.played_by_seat[self.landlord_seat]
        ):
            known_counts.update(self.bottom_cards_env)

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
        leader, trick_env = self.trick_to_beat()
        if leader is None or leader == "me":
            return []
        return trick_env

    def get_last_non_pass_seat(self) -> Optional[str]:
        for ev in reversed(self.play_history):
            if ev.cards_env:
                return ev.seat
        return None

    def is_teammate_leading(self) -> bool:
        """我方为农民且当前牌权在另一位农民队友手中 (两家 pass 后牌权已关闭不算)。"""
        if self.my_role == "landlord" or self.my_role == "unknown":
            return False
        leader, _ = self.trick_to_beat()
        if leader is None or leader == "me":
            return False
        return leader != self.landlord_seat

    def total_cards_left(self) -> int:
        return sum(self.num_cards_left.values())

    def to_douzero_infoset(self) -> Dict[str, object]:
        """构造与 kwai/DouZero InfoSet 对齐的标准字典，供统一 engine_adapter 编码。"""
        # kwai/DouZero GameEnv.step writes last_move_dict[acting] = action
        # for every action, including pass ([]). Farmer features therefore
        # see [] after that player passed, not their earlier non-pass move.
        last_move_dict = {role: [] for role in ("landlord", "landlord_down", "landlord_up")}
        if self.legacy_last_move_dict:
            last_move_dict.update(
                {self.seat_to_role.get(s, s): list(m) for s, m in self.last_move_by_seat.items()})
        else:
            for ev in self.play_history:
                last_move_dict[ev.role] = list(ev.cards_env)
        return {
            "player_position": self.my_role,
            "player_hand_cards": list(self.my_hand_env),
            "num_cards_left_dict": {
                self.seat_to_role.get(s, s): cnt for s, cnt in self.num_cards_left.items()
            },
            # Upstream semantics: bottom cards not yet played by landlord.
            "three_landlord_cards": list(
                (Counter(self.bottom_cards_env)
                 - Counter(self.played_by_seat.get(self.landlord_seat, []))).elements()),
            "card_play_action_seq": [list(ev.cards_env) for ev in self.play_history],
            "other_hand_cards": self.get_unknown_cards_env(),
            "last_move": self.get_rival_move_env(),
            "last_two_moves": [list(ev.cards_env) for ev in self.play_history[-2:]],
            "last_move_dict": last_move_dict,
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
