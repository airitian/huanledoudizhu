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
from utils.logging_setup import get_logger, log_warning
from vision.types import CardInstance, DetectionResult

logger = get_logger("controller.executor")

# 选牌上浮阈值缩放因子默认值 1.0: 阈值 = offset_y * frame_height * factor,
# 直接用标定的 card_selected_offset_y, 不再乘任何未文档化的经验系数
# (旧代码的 *0.55 已删除; 如需缩放, 在 strategy.yaml execution 节显式配置
#  selected_offset_factor 并写明标定依据)。
DEFAULT_SELECTED_OFFSET_FACTOR = 1.0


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
        selected_offset_factor: float = DEFAULT_SELECTED_OFFSET_FACTOR,
    ) -> None:
        self.client = client
        self.regions = regions
        self.max_corrections = max_corrections
        self.selected_offset_factor = float(selected_offset_factor)
        # B5: card_selected_offset_y 为 null 时, 选牌复核无法做, 出牌只能走
        # fast-mode 跳过复核或直接放弃; 构造时就大声告警, 不要等到第一手才发现。
        self.card_selected_offset_y = self.regions.get_optional("card_selected_offset_y")
        if self.card_selected_offset_y is None:
            log_warning(
                logger, "E_EXEC_CORRECTION_FAIL",
                "card_selected_offset_y 未标定 (regions.yaml 为 null): 选牌复核无法执行, "
                "非 fast-mode 出牌将被放弃 (aborted), 请运行 python -m vision.calibrate "
                "--measure-offset-y 补采后再无人值守运行。",
            )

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
        selected_offset_factor: float = DEFAULT_SELECTED_OFFSET_FACTOR,
    ) -> List[CardInstance]:
        """根据手牌纵向中心相对基线 y 的上浮量识别当前实际已选中的牌集合。

        基线取手牌 y 的最大值 (最靠下的一张牌): 未选中牌沉底, 选中牌上浮,
        因此最靠下的牌几乎一定是未选中牌, 比旧的 75 分位更贴合"沉底基线"
        的语义。注意: 若整手牌全部被选中 (无沉底牌), 基线会取到一张已选
        牌, 阈值判断会漏判 —— 此时调用方应把"全选"视为复核不一致处理,
        不要把空选中集当成通过。
        阈值 = offset_y * frame_height * selected_offset_factor, factor
        默认 1.0 (直接用标定值); 旧代码未文档化的 *0.55 已删除。
        """
        if not hand_instances:
            return []
        ys = sorted(c.cy for c in hand_instances)
        baseline_y = ys[-1]  # max y: 最靠下 (沉底) 的牌
        threshold_px = max(6.0, selected_offset_norm * frame_height * selected_offset_factor)
        return [c for c in hand_instances if (baseline_y - c.cy) >= threshold_px]

    def execute_play(
        self,
        det: DetectionResult,
        target_ranks: Sequence[str],
        grab_and_detect: Callable[[], Optional[DetectionResult]],
        allow_skip_verify: bool = False,
        allow_skip_verify_reason: str = "",
        deadline: Optional[float] = None,
    ) -> ExecutionOutcome:
        """执行出牌或不出动作。

        复核纪律 (B5):
        - 只有"复核通过"或"调用方显式 allow_skip_verify=True (须给出
          fast-mode 等文档化理由)" 两种情况才允许点击「出牌」。
        - card_selected_offset_y 未标定时复核无法做: 每次复核尝试都记一条
          E_EXEC_CORRECTION_FAIL 大声告警, 且非 fast-mode 时直接放弃本手。
        - 复核取帧返回 None/空手牌时立即返回 aborted("复核取帧失败，放弃本手"),
          绝不 fall through 到点击「出牌」。
        - deadline (monotonic 秒) 若传入且已过, 在点「出牌」前放弃本手。
        """
        # 1. 不出 / 要不起
        if not target_ranks:
            for bname in ("pass", "no_afford"):
                if self.click_button(det, bname):
                    return ExecutionOutcome(True, "pass", 0, f"点击 {bname}")
            return ExecutionOutcome(False, "aborted", 0, "未找到不出/要不起按钮")

        # 2. 从右往左整组点选目标牌
        picked = self.match_target_instances(det.my_hand, target_ranks)
        if picked is None:
            log_warning(logger, "E_EXEC_CORRECTION_FAIL", "当前帧手牌中缺少目标牌, 放弃本手: 目标=%s 手牌=%s",
                        list(target_ranks), [c.rank for c in det.my_hand])
            return ExecutionOutcome(False, "aborted", 0, f"当前帧手牌中缺少目标牌: {list(target_ranks)}")

        for card in picked:
            self.client.jitter_click(card.cx, card.cy, frame_size=det.frame_size, canvas_bounds=card.bbox)

        # 3. 整组选牌复核与纠正 (最多 max_corrections 次，应对智能选牌多带/少带)
        offset_y = self.card_selected_offset_y
        corrections = 0
        latest_det = det
        verification_passed = False

        if allow_skip_verify:
            # 显式跳过复核只允许用于文档化的 fast-mode 理由 (如倒计时 <= 5s),
            # 每次跳过都要留日志, 不能静默。
            log_warning(logger, "E_EXEC_CORRECTION_FAIL",
                        "跳过选牌复核出牌 (fast-mode, 理由: %s), 目标=%s",
                        allow_skip_verify_reason or "未注明 (调用方未传理由)",
                        list(target_ranks))
        elif offset_y is None:
            # B5: 无标定偏移量 = 复核做不了, 且调用方没有显式 fast-mode 跳过:
            # 每次复核尝试都告警, 然后放弃本手, 绝不盲点「出牌」。
            log_warning(logger, "E_EXEC_CORRECTION_FAIL",
                        "card_selected_offset_y 未标定, 本手复核尝试 1/1 无法执行, 放弃本手: 目标=%s",
                        list(target_ranks))
            return ExecutionOutcome(False, "aborted", corrections, "card_selected_offset_y 未标定，无法复核，放弃本手")
        else:
            target_counter = Counter(target_ranks)
            for attempt in range(self.max_corrections + 1):
                time.sleep(0.12)
                verify_det = grab_and_detect()
                if verify_det is None or not verify_det.my_hand:
                    # B5: 复核取帧失败 -> 立即放弃本手, 不 fall through 到点「出牌」。
                    log_warning(logger, "E_EXEC_CORRECTION_FAIL",
                                "选牌复核第 %d 次取帧失败 (None/空手牌), 放弃本手: 目标=%s",
                                attempt + 1, list(target_ranks))
                    return ExecutionOutcome(False, "aborted", corrections, "复核取帧失败，放弃本手")
                latest_det = verify_det
                selected = self.detect_selected_cards(
                    verify_det.my_hand, verify_det.frame_size[1], float(offset_y),
                    self.selected_offset_factor,
                )
                sel_counter = Counter(c.rank for c in selected)
                if sel_counter == target_counter:
                    verification_passed = True
                    break

                if attempt >= self.max_corrections:
                    log_warning(logger, "E_EXEC_CORRECTION_FAIL", "选牌复核纠正 %d 次仍不一致: 选中=%s 目标=%s, 取消已选并放弃本手",
                                self.max_corrections, dict(sel_counter), dict(target_counter))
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

        # 3.5 防御: 非跳过模式下复核未通过绝不点「出牌」 (正常流程上一步
        # 已在失败分支 return, 这里是最后一道门)。
        if not allow_skip_verify and not verification_passed:
            log_warning(logger, "E_EXEC_CORRECTION_FAIL", "选牌复核未通过且未显式跳过, 放弃本手: 目标=%s",
                        list(target_ranks))
            return ExecutionOutcome(False, "aborted", corrections, "选牌复核未通过，放弃本手")

        # 4. 点击「出牌」按钮 (仅复核通过或显式 fast-mode 跳过时到达这里)
        if deadline is not None and time.monotonic() > deadline:
            log_warning(logger, "E_EXEC_CORRECTION_FAIL", "已过出牌 deadline, 放弃本手: 目标=%s",
                        list(target_ranks))
            return ExecutionOutcome(False, "aborted", corrections, "已过出牌 deadline，放弃本手")
        if self.click_button(latest_det, "play") or self.click_button(det, "play"):
            logger.info("执行出牌: %s (纠正 %d 次, 复核通过=%s, 跳过复核=%s)",
                        list(target_ranks), corrections, verification_passed, allow_skip_verify)
            return ExecutionOutcome(True, "play", corrections, f"出牌 {list(target_ranks)}")
        log_warning(logger, "E_EXEC_CORRECTION_FAIL", "选牌完成但未找到「出牌」按钮, 目标=%s", list(target_ranks))
        return ExecutionOutcome(False, "aborted", corrections, "选牌完成但未找到「出牌」按钮")
