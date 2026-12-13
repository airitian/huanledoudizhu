"""10 态状态机 + 动画防抖 + 托管一等状态 + 15 秒看门狗 (方案第 25-26 页)。"""
from __future__ import annotations

import time
from enum import Enum
from typing import List, Optional, Tuple

from vision.types import DetectionResult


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
        low_confidence_limit: int = 12,
    ) -> None:
        self.phase: GamePhase = GamePhase.HALL
        self.previous_active_phase: GamePhase = GamePhase.HALL
        self.phase_entered_at: float = time.time()
        self.last_meaningful_change_at: float = time.time()

        self.opponent_confirm_frames = max(1, opponent_confirm_frames)
        self.watchdog_stuck_s = watchdog_stuck_s
        self.low_confidence_limit = low_confidence_limit

        self._low_conf_streak = 0
        self._last_frame_signature: Optional[Tuple] = None

        # 对手出牌双帧确认缓冲: seat -> (ranks_tuple, streak_count)
        self._opp_buffer: dict[str, Tuple[Tuple[str, ...], int]] = {}

    def transition(self, new_phase: GamePhase, now: Optional[float] = None) -> GamePhase:
        ts = now if now is not None else time.time()
        if new_phase != self.phase:
            if self.phase not in (GamePhase.HOSTED, GamePhase.EXCEPTION):
                self.previous_active_phase = self.phase
            self.phase = new_phase
            self.phase_entered_at = ts
            self.last_meaningful_change_at = ts
        return self.phase

    def infer_phase(self, det: DetectionResult, now: Optional[float] = None) -> GamePhase:
        """根据当前帧识别结果推进 10 态状态机。托管检测在每帧最高优先级执行。"""
        ts = now if now is not None else time.time()

        # 1. 最高优先级: 托管每帧检测 (方案第 18、25 页)
        if det.trustee or "unhost" in det.buttons:
            return self.transition(GamePhase.HOSTED, ts)

        # 2. 从 HOSTED 恢复
        if self.phase == GamePhase.HOSTED and not det.trustee and "unhost" not in det.buttons:
            target = (
                GamePhase.PLAYING
                if self._has_play_buttons(det)
                else (
                    self.previous_active_phase
                    if self.previous_active_phase in (GamePhase.PLAYING, GamePhase.WAITING)
                    else GamePhase.WAITING
                )
            )
            return self.transition(target, ts)

        # 3. 通用弹窗/关闭叉号出现
        if "close_x" in det.buttons or "popup_close" in det.buttons:
            return self.transition(GamePhase.EXCEPTION, ts)

        # 4. 结算页
        if "continue" in det.buttons or "play_again" in det.buttons:
            return self.transition(GamePhase.SETTLEMENT, ts)

        # 5. 大厅开始按钮
        if "start" in det.buttons or "quick_start" in det.buttons:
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
                return self.transition(GamePhase.DEALING, ts)
            if det.landlord_seat != "unknown":
                return self.transition(GamePhase.WAITING, ts)
            if self.phase in (GamePhase.HALL, GamePhase.MATCHING):
                return self.transition(GamePhase.DEALING, ts)

        # 10. 匹配中
        if "cancel_match" in det.buttons:
            return self.transition(GamePhase.MATCHING, ts)

        # 11. 连续低置信度或画面停滞看门狗检查 (15 秒)
        sig = self._frame_signature(det)
        if sig != self._last_frame_signature:
            self._last_frame_signature = sig
            self.last_meaningful_change_at = ts

        if det.confidence < 0.25 and not det.my_hand and not det.buttons:
            self._low_conf_streak += 1
        else:
            self._low_conf_streak = 0

        is_active_table = self.phase in (GamePhase.PLAYING, GamePhase.WAITING, GamePhase.BIDDING, GamePhase.DOUBLING)
        if not is_active_table and (ts - self.last_meaningful_change_at) >= self.watchdog_stuck_s:
            return self.transition(GamePhase.EXCEPTION, ts)

        if self._low_conf_streak >= self.low_confidence_limit:
            self._low_conf_streak = 0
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
