"""第 5 层: 托管自动解除 (<3s) + 三层弹窗清理 + 15 秒看门狗恢复 (方案第 25-26 页)。"""
from __future__ import annotations

import time
from typing import Callable, Optional

from controller.executor import ActionExecutor
from device.adb_client import AdbDeviceClient
from utils.config_loader import RegionConfig
from utils.ledger import GameLedger
from vision.types import DetectionResult


class RecoveryManager:
    def __init__(
        self,
        client: AdbDeviceClient,
        executor: ActionExecutor,
        regions: RegionConfig,
        ledger: GameLedger,
        unhost_target_s: float = 3.0,
    ) -> None:
        self.client = client
        self.executor = executor
        self.regions = regions
        self.ledger = ledger
        self.unhost_target_s = unhost_target_s
        self._stuck_recovery_stage = 0

    def handle_hosted(
        self,
        det: DetectionResult,
        frame: object,
        grab_and_detect: Callable[[], Optional[DetectionResult]],
    ) -> bool:
        """进入 HOSTED 态后第一时间解除托管，目标 3 秒内完成。"""
        t0 = time.monotonic()
        snap = self.ledger.save_exception_snapshot("hosted_detected", frame, det.to_compact_dict())
        if self.ledger.current_game is not None:
            self.ledger.current_game.hosted_triggered = True

        for _ in range(3):
            clicked = self.executor.click_button(det, "unhost", fallback_region="btn_unhost")
            if not clicked:
                # 兜底点击右上角托管入口切换开关
                self.executor.click_button(det, "trustee_btn", fallback_region="trustee_btn")
            time.sleep(0.45)
            new_det = grab_and_detect()
            if new_det is not None and not new_det.trustee and "unhost" not in new_det.buttons:
                self.ledger.record_popup("unhost", f"解除托管耗时 {(time.monotonic()-t0):.2f}s", snap)
                return True
            if time.monotonic() - t0 >= self.unhost_target_s:
                break
        return False

    def handle_exception(self, det: DetectionResult, frame: object, stuck_seconds: float) -> str:
        """三层弹窗处理 + 看门狗兜底 (方案第 26 页)。"""
        snap = self.ledger.save_exception_snapshot(
            f"exception_stuck_{int(stuck_seconds)}s", frame, det.to_compact_dict()
        )

        # 第 1 层: 通用关闭叉号 (×) 与「关闭/以后再说/取消」类文字按钮
        for generic_btn in ("close_x", "popup_close", "cancel", "later"):
            if generic_btn in det.buttons:
                self.executor.click_button(det, generic_btn)
                self.ledger.record_popup("layer1_generic", f"click {generic_btn}", snap)
                self._stuck_recovery_stage = 0
                time.sleep(0.5)
                return f"layer1:{generic_btn}"

        # 第 2 层: 已知高频弹窗模板库 (领奖/破产补助/礼包)
        for known_btn in ("popup_claim", "popup_subsidy", "popup_gift_close", "popup_invite_decline"):
            if known_btn in det.buttons:
                self.executor.click_button(det, known_btn)
                self.ledger.record_popup("layer2_known", f"click {known_btn}", snap)
                self._stuck_recovery_stage = 0
                time.sleep(0.5)
                return f"layer2:{known_btn}"

        # 第 3 层: 15 秒看门狗兜底 (先尝试右上叉号观察，仍无变化则告警并重启客户端回 HALL)
        if not self.client.is_game_foreground():
            self.client.bring_game_to_front()
            self.ledger.record_popup("layer3_watchdog", "bring_game_to_front", snap)
            time.sleep(1.5)
            return "layer3:bring_front"

        if self._stuck_recovery_stage == 0:
            self._stuck_recovery_stage = 1
            # 轻触空白安全区 / 尝试返回键脱困一次，留观察间隔禁止连续盲点
            if not self.client.dry_run:
                self.client.driver.press("back")
            self.ledger.record_popup("layer3_watchdog", "press_back_probe", snap)
            time.sleep(1.2)
            return "layer3:back_probe"

        # 仍无变化 -> 重启游戏客户端回到 HALL
        self._stuck_recovery_stage = 0
        self.client.restart_game()
        self.ledger.record_popup("layer3_watchdog", "restart_game", snap)
        time.sleep(4.0)
        return "layer3:restart_game"
