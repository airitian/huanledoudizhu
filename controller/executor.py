"""第 5 层: 执行层 (ActionExecutor) — 从右往左整组点选 + 智能选牌复核 (最多纠正 2 次)。

纪律 (方案第 18、26 页):
1. 禁止按固定间距推算牌坐标，每手仅使用当前帧实测中心点牌。
2. 禁止裸点击，所有点击统一走 client.jitter_click / jitter_click_norm。
3. 长牌型从右往左连续点完，中途不截屏; 整组点完后仅复核一次，纠正最多 2 次，仍不匹配则取消并触发重同步。
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from device.adb_client import AdbDeviceClient
from utils.config_loader import RegionConfig
from vision.types import CardInstance, DetectionResult


@dataclass
class ExecutionOutcome:
    success: bool
    action_type: str        # play | pass | button | aborted
    corrections_used: int = 0
    note: str = ""


class ActionExecutor:
    def __init__(
        self,
        client: AdbDeviceClient,
        regions: RegionConfig,
        max_corrections: int = 2,
    ) -> None:
        self.client = client
        self.regions = regions
        self.max_corrections = max_corrections

    def click_button(self, det: DetectionResult, button_name: str, fallback_region: Optional[str] = None) -> bool:
        """优先点击当前帧模板匹配到的按钮中心；未匹配到时仅在明确存在标定区域时回退。"""
        if button_name in det.buttons:
            btn = det.buttons[button_name]
            self.client.jitter_click(btn.cx, btn.cy, frame_size=det.frame_size, canvas_bounds=btn.bbox)
            return True
        if fallback_region:
            box = self.regions.get_optional(fallback_region)
            if box is not None and len(box) == 4:
                nx = (box[0] + box[2]) / 2.0
                ny = (box[1] + box[3]) / 2.0
                self.client.jitter_click_norm(nx, ny, box_norm=tuple(box))
                return True
        return False

    @staticmethod
    def match_target_instances(
        hand_instances: Sequence[CardInstance],
        target_ranks: Sequence[str],
    ) -> Optional[List[CardInstance]]:
        """将策略给出的点数序列映射到本帧实测手牌实例，并按从右往左 (cx 降序) 排序。"""
        needed = Counter(target_ranks)
        # 同点数优先挑右侧实例，减少点击时左侧上浮遮挡
        sorted_hand = sorted(hand_instances, key=lambda c: c.cx, reverse=True)
        picked: List[CardInstance] = []
        for card in sorted_hand:
            if needed[card.rank] > 0:
                picked.append(card)
                needed[card.rank] -= 1
        if any(v > 0 for v in needed.values()):
            return None
        return picked

    @staticmethod
    def detect_selected_cards(
        hand_instances: Sequence[CardInstance],
        frame_height: int,
        selected_offset_norm: float,
    ) -> List[CardInstance]:
        """根据手牌纵向中心相对基线 y 的上浮量识别当前实际已选中的牌集合。"""
        if not hand_instances:
            return []
        # 基线 y 取多数未选中牌的中位/下分位 y (越靠下 y 值越大)
        ys = sorted(c.cy for c in hand_instances)
        baseline_y = ys[int(len(ys) * 0.75)]
        threshold_px = max(6.0, selected_offset_norm * frame_height * 0.55)
        return [c for c in hand_instances if (baseline_y - c.cy) >= threshold_px]

    def execute_play(
        self,
        det: DetectionResult,
        target_ranks: Sequence[str],
        grab_and_detect: Callable[[], Optional[DetectionResult]],
        allow_skip_verify: bool = False,
    ) -> ExecutionOutcome:
        """执行出牌或不出动作。"""
        # 1. 不出 / 要不起
        if not target_ranks:
            for bname in ("pass", "no_afford"):
                if self.click_button(det, bname):
                    return ExecutionOutcome(True, "pass", 0, f"点击 {bname}")
            return ExecutionOutcome(False, "aborted", 0, "未找到不出/要不起按钮")

        # 2. 从右往左整组点选目标牌
        picked = self.match_target_instances(det.my_hand, target_ranks)
        if picked is None:
            return ExecutionOutcome(False, "aborted", 0, f"当前帧手牌中缺少目标牌: {list(target_ranks)}")

        for card in picked:
            self.client.jitter_click(card.cx, card.cy, frame_size=det.frame_size, canvas_bounds=card.bbox)

        # 3. 整组选牌复核与纠正 (最多 max_corrections 次，应对智能选牌多带/少带)
        offset_y = self.regions.get_optional("card_selected_offset_y")
        corrections = 0
        latest_det = det

        if not allow_skip_verify and offset_y is not None:
            target_counter = Counter(target_ranks)
            for attempt in range(self.max_corrections + 1):
                time.sleep(0.12)
                verify_det = grab_and_detect()
                if verify_det is None or not verify_det.my_hand:
                    break
                latest_det = verify_det
                selected = self.detect_selected_cards(
                    verify_det.my_hand, verify_det.frame_size[1], float(offset_y)
                )
                sel_counter = Counter(c.rank for c in selected)
                if sel_counter == target_counter:
                    break

                if attempt >= self.max_corrections:
                    # 纠正次数耗尽: 取消所有已选牌并放弃本手，交给状态机重同步
                    for c in sorted(selected, key=lambda x: x.cx, reverse=True):
                        self.client.jitter_click(c.cx, c.cy, frame_size=verify_det.frame_size, canvas_bounds=c.bbox)
                    return ExecutionOutcome(
                        False,
                        "aborted",
                        corrections,
                        f"选牌复核纠正 {self.max_corrections} 次仍不一致: 选中={dict(sel_counter)}, 目标={dict(target_counter)}",
                    )

                corrections += 1
                # 多带了牌 -> 从右往左点回取消
                extra = sel_counter - target_counter
                for c in sorted(selected, key=lambda x: x.cx, reverse=True):
                    if extra[c.rank] > 0:
                        self.client.jitter_click(c.cx, c.cy, frame_size=verify_det.frame_size, canvas_bounds=c.bbox)
                        extra[c.rank] -= 1
                # 少带了牌 -> 从未选中牌里补点
                missing = target_counter - sel_counter
                selected_ids = {id(c) for c in selected}
                unselected = [c for c in verify_det.my_hand if id(c) not in selected_ids]
                for c in sorted(unselected, key=lambda x: x.cx, reverse=True):
                    if missing[c.rank] > 0:
                        self.client.jitter_click(c.cx, c.cy, frame_size=verify_det.frame_size, canvas_bounds=c.bbox)
                        missing[c.rank] -= 1

        # 4. 点击「出牌」按钮
        if self.click_button(latest_det, "play") or self.click_button(det, "play"):
            return ExecutionOutcome(True, "play", corrections, f"出牌 {list(target_ranks)}")
        return ExecutionOutcome(False, "aborted", corrections, "选牌完成但未找到「出牌」按钮")
