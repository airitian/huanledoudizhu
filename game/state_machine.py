"""10 态状态机 + 动画防抖 + 托管一等状态 + 15 秒看门狗 (方案第 25-26 页)。"""
from __future__ import annotations

import time
from enum import Enum
from typing import List, Optional, Tuple

from utils.logging_setup import get_logger, log_warning
from vision.types import DetectionResult

logger = get_logger("game.state_machine")


class GamePhase(str, Enum):
    HALL = "HALL"
    MATCHING = "MATCHING"
    DEALING = "DEALING"
    BIDDING = "BIDDING"
    DOUBLING = "DOUBLING"
    PLAYING = "PLAYING"
    WAITING = "WAITING"
    HOSTED = "HOSTED"
    SETTLEMENT = "SETTLEMENT"
    EXCEPTION = "EXCEPTION"


class StateMachine:
    def __init__(
        self,
        opponent_confirm_frames: int = 2,
        watchdog_stuck_s: float = 15.0,
        low_confidence_limit: float = 12.0,
    ) -> None:
        self.phase: GamePhase = GamePhase.HALL
        self.previous_active_phase: GamePhase = GamePhase.HALL
        self.phase_entered_at: float = time.time()
        self.last_meaningful_change_at: float = time.time()

        self.opponent_confirm_frames = max(1, opponent_confirm_frames)
        self.watchdog_stuck_s = watchdog_stuck_s
        # M17: 低置信度判定按持续时长 (秒) 计, 不再按帧数计
        self.low_confidence_limit = low_confidence_limit

        # M17: 低置信度连续段起始时间 (秒, None 表示当前不在低置信段内)
        self._low_conf_since: Optional[float] = None
        self._last_frame_signature: Optional[Tuple] = None

        # 进入 HOSTED 时的快照, 用于恢复时判断是否仍是同一局/同一回合
        self._hosted_since: Optional[float] = None
        self._hosted_hand_sig: Optional[Tuple[str, ...]] = None

        # 对手出牌双帧确认缓冲: seat -> (ranks_tuple, streak_count)
        self._opp_buffer: dict[str, Tuple[Tuple[str, ...], int]] = {}

    def reset_round(self) -> None:
        """新一局/回大厅/结算: 清空对手出牌确认缓冲与低置信度计时,
        避免旧局残留污染新局。"""
        self._opp_buffer.clear()
        self._low_conf_since = None

    def transition(self, new_phase: GamePhase, now: Optional[float] = None) -> GamePhase:
        ts = now if now is not None else time.time()
        if new_phase != self.phase:
            if self.phase == GamePhase.EXCEPTION and new_phase in (
                GamePhase.PLAYING, GamePhase.WAITING, GamePhase.BIDDING, GamePhase.DOUBLING,
            ):
                # 离开 EXCEPTION 时刷新记忆为当前活跃阶段,
                # 避免 HOSTED 恢复用上异常前的过期阶段
                self.previous_active_phase = new_phase
            elif self.phase not in (GamePhase.HOSTED, GamePhase.EXCEPTION):
                self.previous_active_phase = self.phase
            logger.info("状态机切换: %s -> %s", self.phase.value, new_phase.value)
            self.phase = new_phase
            self.phase_entered_at = ts
            self.last_meaningful_change_at = ts
            # M27: 进入大厅/匹配/结算即新一局边界, 清空对手出牌确认缓冲
            if new_phase in (GamePhase.HALL, GamePhase.MATCHING, GamePhase.SETTLEMENT):
                self.reset_round()
        return self.phase

    def infer_phase(self, det: DetectionResult, now: Optional[float] = None) -> GamePhase:
        """根据当前帧识别结果推进 10 态状态机。托管检测在每帧最高优先级执行。"""
        ts = now if now is not None else time.time()

        # 每帧先更新画面签名: 任何内容变化都算一次有意义变化,
        # 否则早返回的分支 (如发牌中) 会让看门狗永远看不到基线签名
        sig = self._frame_signature(det)
        if sig != self._last_frame_signature:
            self._last_frame_signature = sig
            self.last_meaningful_change_at = ts

        # 1. 最高优先级: 托管每帧检测 (方案第 18、25 页)
        if det.trustee or "unhost" in det.buttons:
            if self.phase != GamePhase.HOSTED:
                # 记录进入托管时的手牌快照, 用于恢复时判断是否仍是同一局/同一回合
                self._hosted_since = ts
                self._hosted_hand_sig = tuple(c.rank for c in det.my_hand)
            return self.transition(GamePhase.HOSTED, ts)

        # 2. 从 HOSTED 恢复
        if self.phase == GamePhase.HOSTED and not det.trustee and "unhost" not in det.buttons:
            if self._has_play_buttons(det):
                return self.transition(GamePhase.PLAYING, ts)
            # 仅当托管时间短且手牌未变 (同一局同一回合仍可信) 时才恢复旧阶段,
            # 否则回合已过, 回到 WAITING 等待重新识别
            hand_sig = tuple(c.rank for c in det.my_hand)
            hosted_for = ts - (self._hosted_since if self._hosted_since is not None else ts)
            if (
                self.previous_active_phase in (GamePhase.PLAYING, GamePhase.WAITING)
                and hosted_for <= 180.0
                and (self._hosted_hand_sig is None or hand_sig == self._hosted_hand_sig)
            ):
                return self.transition(self.previous_active_phase, ts)
            return self.transition(GamePhase.WAITING, ts)

        # 3. 通用弹窗/关闭叉号出现; 对局中弹窗不直接判异常, 交给看门狗检查决定
        popup_mid_play = ("close_x" in det.buttons or "popup_close" in det.buttons) and self.phase in (
            GamePhase.PLAYING, GamePhase.WAITING, GamePhase.BIDDING, GamePhase.DOUBLING,
        )
        if "close_x" in det.buttons or "popup_close" in det.buttons:
            if not popup_mid_play:
                return self.transition(GamePhase.EXCEPTION, ts)
            return self._watchdog_check(det, ts)

        # 4. 结算页
        if "continue" in det.buttons or "play_again" in det.buttons:
            return self.transition(GamePhase.SETTLEMENT, ts)

        # 5. 大厅开始按钮 / 场次选择页快速开始 / 主菜单"斗地主合集"入口
        if "start" in det.buttons or "quick_start" in det.buttons or "ddz_entry" in det.buttons:
            return self.transition(GamePhase.HALL, ts)

        # 6. 叫/抢地主阶段
        if any(b in det.buttons for b in ("call", "no_call", "rob", "no_rob")):
            return self.transition(GamePhase.BIDDING, ts)

        # 7. 加倍阶段
        if any(b in det.buttons for b in ("double", "super_double", "no_double")):
            return self.transition(GamePhase.DOUBLING, ts)

        # 8. 我方出牌回合
        if self._has_play_buttons(det):
            return self.transition(GamePhase.PLAYING, ts)

        # 9. 发牌中 vs 对手回合
        if det.my_hand:
            if det.landlord_seat == "unknown" and len(det.my_hand) < 17:
                if self.phase == GamePhase.DEALING:
                    # 已在发牌且手牌无增长: 发牌停滞也受 15 秒看门狗约束,
                    # 否则残缺手牌帧会每帧命中本分支、看门狗永无机会触发
                    return self._watchdog_check(det, ts)
                return self.transition(GamePhase.DEALING, ts)
            if det.landlord_seat == "unknown" and len(det.my_hand) >= 17:
                # 手牌已发满但地主未定: 不停在 DEALING, 回到叫地主待定阶段等下一帧重识别
                return self.transition(GamePhase.BIDDING, ts)
            if det.landlord_seat != "unknown":
                return self.transition(GamePhase.WAITING, ts)

        # 10. 匹配中
        if "cancel_match" in det.buttons:
            return self.transition(GamePhase.MATCHING, ts)

        # 11. 画面停滞/低置信度看门狗检查
        return self._watchdog_check(det, ts)

    def _watchdog_check(self, det: DetectionResult, ts: float) -> GamePhase:
        """画面停滞 / 低置信度看门狗 (15 秒)。

        M17: HALL / MATCHING / SETTLEMENT / HOSTED 免于 15 秒停滞检查
        (大厅等待、匹配排队、结算停留、托管中均为合法久留);
        低置信度按连续持续时长 (秒) 判定, 不按帧数计。
        画面签名已在 infer_phase 入口统一更新, 本函数只做判定。
        """
        if det.confidence < 0.25 and not det.my_hand and not det.buttons:
            if self._low_conf_since is None:
                self._low_conf_since = ts
            elif ts - self._low_conf_since >= self.low_confidence_limit:
                self._low_conf_since = None
                log_warning(logger, "E_VISION_LOW_CONF", "连续 %.1f 秒低置信度且无手牌/按钮, 转 EXCEPTION 查弹窗或识别",
                            self.low_confidence_limit)
                return self.transition(GamePhase.EXCEPTION, ts)
        else:
            self._low_conf_since = None

        is_active_table = self.phase in (GamePhase.PLAYING, GamePhase.WAITING, GamePhase.BIDDING, GamePhase.DOUBLING)
        watchdog_exempt = self.phase in (GamePhase.HALL, GamePhase.MATCHING, GamePhase.SETTLEMENT, GamePhase.HOSTED)
        if not is_active_table and not watchdog_exempt and (ts - self.last_meaningful_change_at) >= self.watchdog_stuck_s:
            return self.transition(GamePhase.EXCEPTION, ts)

        return self.phase

    def confirm_opponent_play(self, seat: str, ranks: List[str]) -> Optional[List[str]]:
        """对手出牌连续两帧一致确认 (方案第 17、19 页)，防炸弹/顺子动画中间帧污染账本。"""
        key = tuple(sorted(ranks))
        prev_key, streak = self._opp_buffer.get(seat, (None, 0))
        if key == prev_key:
            streak += 1
        else:
            streak = 1
        self._opp_buffer[seat] = (key, streak)
        if streak == self.opponent_confirm_frames:
            # M27: 确认成功后 streak 清零, 同一手牌须重新攒满帧数才再次确认
            self._opp_buffer[seat] = (key, 0)
            return list(ranks)
        return None

    def clear_opponent_buffer(self, seat: Optional[str] = None) -> None:
        if seat is None:
            self._opp_buffer.clear()
        else:
            self._opp_buffer.pop(seat, None)

    @staticmethod
    def _has_play_buttons(det: DetectionResult) -> bool:
        return any(b in det.buttons for b in ("play", "pass", "no_afford", "hint"))

    @staticmethod
    def _frame_signature(det: DetectionResult) -> Tuple:
        return (
            tuple(c.rank for c in det.my_hand),
            tuple(c.rank for c in det.left_played),
            tuple(c.rank for c in det.right_played),
            det.left_count,
            det.right_count,
            tuple(sorted(det.buttons.keys())),
            det.countdown_s,
            det.trustee,
        )
