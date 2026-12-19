"""第 5 层: 托管自动解除 (<3s) + 三层弹窗清理 + 15 秒看门狗恢复 (方案第 25-26 页)。

M13 时序纪律 (handle_exception):
- 看门狗 15s 未触发前不做 back-probe/重启 (stuck_seconds < watchdog 时只等)。
- back-probe 只在看门狗触发后做, 重启只在再过 restart_after_s (默认 10s,
  strategy.yaml recovery.restart_after_s 可配) 或 back-probe 失败满
  max_back_probes (默认 2) 次后做。
- 重启后校验 is_game_foreground(), 对被放弃的对局调用
  ledger.finish_game() 落账, 并通过 reset_round_callback 回调让 main.py
  复位 _round_initialized (本模块不直接碰 bot 内部状态)。

M14 弹窗第 1 层:
- 先走模板按钮 (close_x / popup_close / cancel / later)。
- 模板未命中时, 再对 popup_close_area 做一次模板无关的通用 × 扫描
  (OpenCV 轮廓/纹理 best-effort, 见 _scan_close_glyph): 只找"小方形、
  高对比、边缘呈 × 形" 的候选区; 找不到就记日志并返回, 绝不假装找到了。
  若本环境无 cv2, 该扫描不可用, 同样只记日志。

B7 托管纪律 (handle_hosted):
- trustee_btn 盲点只在托管被*实测确认*时才打 (det.trustee 为 True),
  绝不作为"unhost 点击失败"的兜底。
- 每个托管 episode 最多 1 次 toggle, 每次 toggle 前必须重新取帧确认
  仍在托管; toggle 后仍托管则升级, 不重复点。
- btn_unhost 未标定且当前帧也没有 unhost 模板按钮时直接返回 False
  (main.py 启动时已把 btn_unhost 缺失列为无人值守启动拦截项)。
- handle_hosted 每次调用只做*一次* unhost 尝试 + 一次复核, 重试预算
  与退避由 main.py 的 HOSTED 分支驱动 (M15: 总共 3 次, 退避 1/2/4s)。
- 快照节流: 同一托管 episode 内快照最多每 hosted_snapshot_throttle_s
  (默认 30s) 保存一次, 避免每轮循环都写快照。
"""
from __future__ import annotations

import time
from typing import Callable, Optional

# 模板无关的通用 × 扫描开关 (M14 第 1 层兜底)。
# 2026-12-19 实测: 该启发式在正常对局画面上会误命中顶栏小图标, 一次运行里点开了
# "恭喜获得"奖励弹窗。补齐弹窗模板前默认关闭, 避免盲点乱开界面。
ENABLE_GENERIC_GLYPH_SCAN = False

from controller.executor import ActionExecutor
from device.adb_client import AdbDeviceClient
from utils.config_loader import RegionConfig
from utils.ledger import GameLedger
from utils.logging_setup import get_logger, log_error, log_warning
from vision.types import DetectionResult

logger = get_logger("controller.recovery")

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - 无 cv2 环境下降级为模板路径
    cv2 = None
    np = None


class RecoveryManager:
    def __init__(
        self,
        client: AdbDeviceClient,
        executor: ActionExecutor,
        regions: RegionConfig,
        ledger: GameLedger,
        unhost_target_s: float = 3.0,
        watchdog_stuck_s: float = 15.0,
        restart_after_s: float = 10.0,
        max_back_probes: int = 2,
        hosted_snapshot_throttle_s: float = 30.0,
    ) -> None:
        self.client = client
        self.executor = executor
        self.regions = regions
        self.ledger = ledger
        self.unhost_target_s = unhost_target_s
        self.watchdog_stuck_s = watchdog_stuck_s
        self.restart_after_s = restart_after_s
        self.max_back_probes = max_back_probes
        self.hosted_snapshot_throttle_s = hosted_snapshot_throttle_s
        self._stuck_recovery_stage = 0
        self._back_probe_count = 0
        # 托管 episode 状态: 本 episode 内 toggle 只允许 1 次
        self._hosted_toggle_used = False
        self._last_hosted_snapshot_at = 0.0

    # ------------------------------------------------------------------
    # 托管解除 (B7 + M15: 单次尝试, 重试预算在 main.py)
    # ------------------------------------------------------------------
    def handle_hosted(
        self,
        det: DetectionResult,
        frame: object,
        grab_and_detect: Callable[[], Optional[DetectionResult]],
    ) -> bool:
        """一次 unhost 尝试 + 一次复核。返回 True 表示已解除托管。

        调用方 (main.py) 负责 3 次总重试预算与 1/2/4s 退避; 本函数不循环。
        """
        t0 = time.monotonic()
        now = time.monotonic()
        snap: Optional[str] = None
        if now - self._last_hosted_snapshot_at >= self.hosted_snapshot_throttle_s:
            snap = self.ledger.save_exception_snapshot("hosted_detected", frame, det.to_compact_dict())
            self._last_hosted_snapshot_at = now
            log_error(logger, "E_HOSTED", "检测到托管, 开始解除 (目标 3s 内), 快照=%s", snap)
        else:
            # M15: 快照节流, 同一 episode 内不重复保存 (throttle 窗口内只记日志)
            log_error(logger, "E_HOSTED", "检测到托管, 开始解除 (目标 3s 内), 快照已节流 (%.0fs 内不重复保存)",
                      self.hosted_snapshot_throttle_s)
        if self.ledger.current_game is not None:
            self.ledger.current_game.hosted_triggered = True

        unhost_region = self.regions.get_optional("btn_unhost")
        has_unhost_btn = "unhost" in det.buttons
        if unhost_region is None and not has_unhost_btn:
            log_error(logger, "E_TBD_MISSING",
                      "btn_unhost 未标定且当前帧无 unhost 模板按钮, 无法解除托管 (HOSTED 恢复已禁用)")
            return False

        # 1) 优先点实测到的 unhost 按钮 / 已标定区域
        clicked = self.executor.click_button(det, "unhost", fallback_region="btn_unhost")
        if clicked:
            time.sleep(0.45)
            new_det = grab_and_detect()
            if new_det is not None and not new_det.trustee and "unhost" not in new_det.buttons:
                self._hosted_toggle_used = False
                logger.info("托管已解除, 耗时 %.2fs", time.monotonic() - t0)
                self.ledger.record_popup("unhost", f"解除托管耗时 {(time.monotonic()-t0):.2f}s", snap)
                return True
            # unhost 点了但复核仍托管: 进入 toggle 判断, 但 toggle 只看实测 trustee
            det = new_det if new_det is not None else det

        # 2) trustee_btn 盲点: 仅当托管被实测确认 (det.trustee True) 且本
        #    episode 还没用过 toggle 时才打; 绝不作为 unhost 失败的兜底。
        if bool(getattr(det, "trustee", False)) and not self._hosted_toggle_used:
            trustee_region = self.regions.get_optional("trustee_btn")
            if trustee_region is not None or "trustee_btn" in det.buttons:
                self._hosted_toggle_used = True
                log_warning(logger, "E_HOSTED",
                            "unhost 未生效但托管已实测确认 (trustee=True), 本 episode 第 1 次 toggle trustee_btn")
                self.executor.click_button(det, "trustee_btn", fallback_region="trustee_btn")
                time.sleep(0.45)
                new_det = grab_and_detect()
                if new_det is not None and not new_det.trustee and "unhost" not in new_det.buttons:
                    self._hosted_toggle_used = False
                    logger.info("托管已解除 (toggle 后), 耗时 %.2fs", time.monotonic() - t0)
                    self.ledger.record_popup("unhost", f"toggle 后解除托管耗时 {(time.monotonic()-t0):.2f}s", snap)
                    return True
        elif bool(getattr(det, "trustee", False)) and self._hosted_toggle_used:
            log_warning(logger, "E_HOSTED", "本托管 episode 已用过 1 次 toggle, 不再重复点, 等待上层重试预算/升级")

        if time.monotonic() - t0 >= self.unhost_target_s:
            log_warning(logger, "E_HOSTED", "本次 unhost 尝试未解除托管 (超过 %.1fs), 交由上层重试预算处理, 快照=%s",
                        self.unhost_target_s, snap)
        else:
            log_warning(logger, "E_HOSTED", "本次 unhost 尝试未解除托管, 交由上层重试预算处理, 快照=%s", snap)
        return False

    def reset_hosted_episode(self) -> None:
        """离开 HOSTED 态后由 main.py 调用, 复位本 episode 的 toggle 预算。"""
        self._hosted_toggle_used = False

    # ------------------------------------------------------------------
    # 通用 × 扫描 (M14, 模板缺失时的第 1 层兜底, best-effort)
    # ------------------------------------------------------------------
    def _scan_close_glyph(self, frame: object) -> Optional[tuple]:
        """在 popup_close_area 内做模板无关的 × 扫描, 返回归一化中心 (nx, ny)
        或 None。方法 (best-effort, 已文档化, 不保证命中):
        灰度 -> Canny 边缘 -> 找轮廓, 筛"小方形 (边长约 8~48px@2400 宽)、
        近似正方形、高边缘密度" 的候选; × 形字形在二值边缘图里表现为
        两条对角线, 其外接框接近正方形且轮廓内边缘像素占比高。
        找不到 / 无 cv2 / 无 popup_close_area 时返回 None 并由调用方记日志。
        """
        if cv2 is None or np is None:
            return None
        area = self.regions.get_optional("popup_close_area")
        if area is None or len(area) != 4:
            return None
        try:
            import numpy as _np  # 局部引用, 避免无 numpy 环境导入失败
            arr = _np.asarray(frame)
        except Exception:
            return None
        if arr.ndim != 3 or arr.size == 0:
            return None
        h, w = arr.shape[:2]
        x1, y1, x2, y2 = [int(v * s) for v, s in zip(area, (w, h, w, h))]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 20 or y2 - y1 < 20:
            return None
        roi = arr[y1:y2, x1:x2]
        try:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        except Exception:
            return None
        best = None
        best_score = 0.0
        roi_area = float((x2 - x1) * (y2 - y1))
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 8 or bh < 8 or bw > 48 or bh > 48:
                continue
            aspect = bw / max(1, bh)
            if not (0.6 <= aspect <= 1.6):
                continue
            box_area = float(bw * bh)
            if not (0.0002 <= box_area / roi_area <= 0.02):
                continue
            # 边缘密度: × 形两条对角线的边缘像素占外接框面积比例显著高于实心块
            patch = edges[by:by + bh, bx:bx + bw]
            density = float((patch > 0).mean()) if patch.size else 0.0
            if density < 0.08:
                continue
            score = density * (1.0 - abs(1.0 - aspect))
            if score > best_score:
                best_score = score
                best = (bx + bw / 2.0, by + bh / 2.0)
        if best is None:
            return None
        nx = (x1 + best[0]) / float(w)
        ny = (y1 + best[1]) / float(h)
        return (nx, ny)

    # ------------------------------------------------------------------
    # 异常恢复 (M13 时序 + M14 第 1 层兜底)
    # ------------------------------------------------------------------
    def handle_exception(
        self,
        det: DetectionResult,
        frame: object,
        stuck_seconds: float,
        reset_round_callback: Optional[Callable[[], None]] = None,
    ) -> str:
        """三层弹窗处理 + 看门狗兜底 (方案第 26 页)。

        stuck_seconds 由调用方传入 (当前时间 - 最后一次有意义状态变化)。
        时序: < watchdog (15s) 不 back-probe/不重启; >= watchdog 后先
        back-probe; 满 max_back_probes 次失败或再过 restart_after_s (10s)
        后才重启。重启后校验前台、落账被放弃的对局、回调复位回合状态。
        """
        snap = self.ledger.save_exception_snapshot(
            f"exception_stuck_{int(stuck_seconds)}s", frame, det.to_compact_dict()
        )
        log_warning(logger, "E_POPUP_STUCK", "画面停滞 %.0fs 疑似弹窗/异常, 快照=%s, 开始三层清理", stuck_seconds, snap)

        # 第 1 层: 通用关闭叉号 (×) 与「关闭/以后再说/取消」类文字按钮
        for generic_btn in ("close_x", "popup_close", "cancel", "later"):
            if generic_btn in det.buttons:
                self.executor.click_button(det, generic_btn)
                self.ledger.record_popup("layer1_generic", f"click {generic_btn}", snap)
                self._stuck_recovery_stage = 0
                self._back_probe_count = 0
                time.sleep(0.5)
                return f"layer1:{generic_btn}"

        # 第 1 层兜底 (M14): 模板未命中时做模板无关的通用 × 扫描。
        # 注意: 这是 best-effort 启发式, 找不到是正常结果, 只记日志不假装成功。
        #
        # 2026-12-19 实测后默认关闭: 该启发式在正常对局画面上会误命中顶栏小图标
        # (实测一次运行里它点开了"恭喜获得"奖励弹窗)。在补齐弹窗模板之前,
        # 宁可停在第 3 层等看门狗, 也不盲点 —— 盲点的代价是乱开界面甚至退出游戏。
        glyph = self._scan_close_glyph(frame) if ENABLE_GENERIC_GLYPH_SCAN else None
        if glyph is not None:
            nx, ny = glyph
            area = self.regions.get_optional("popup_close_area")
            self.client.jitter_click_norm(nx, ny, box_norm=tuple(area) if area else None)
            self.ledger.record_popup("layer1_generic_scan", f"click close-glyph at ({nx:.3f},{ny:.3f})", snap)
            self._stuck_recovery_stage = 0
            self._back_probe_count = 0
            time.sleep(0.5)
            return "layer1:generic_scan_close_glyph"
        log_warning(logger, "E_POPUP_STUCK",
                    "第 1 层: 模板按钮未命中, 通用 × 扫描在 popup_close_area 内未发现可信叉号 "
                    "(best-effort 启发式, 未命中不代表无弹窗; 需补弹窗模板到 vision/templates/popups/)")

        # 第 2 层: 已知高频弹窗模板库 (领奖/破产补助/礼包)
        for known_btn in ("popup_claim", "popup_subsidy", "popup_gift_close", "popup_invite_decline"):
            if known_btn in det.buttons:
                self.executor.click_button(det, known_btn)
                self.ledger.record_popup("layer2_known", f"click {known_btn}", snap)
                self._stuck_recovery_stage = 0
                self._back_probe_count = 0
                time.sleep(0.5)
                return f"layer2:{known_btn}"

        # 第 3 层: 看门狗兜底。M13: 15s 看门狗未触发前不 back-probe、不重启。
        if stuck_seconds < self.watchdog_stuck_s:
            log_warning(logger, "E_POPUP_STUCK",
                        "看门狗未触发 (停滞 %.0fs < %.0fs), 暂不 back-probe/重启, 等待下一帧",
                        stuck_seconds, self.watchdog_stuck_s)
            return f"layer3:watchdog_not_fired_{int(stuck_seconds)}s"

        if not self.client.is_game_foreground():
            self.client.bring_game_to_front()
            self.ledger.record_popup("layer3_watchdog", "bring_game_to_front", snap)
            time.sleep(1.5)
            return "layer3:bring_front"

        # 看门狗已触发、但未到重启时间且 back-probe 未满额: 先 back-probe。
        restart_due = stuck_seconds >= (self.watchdog_stuck_s + self.restart_after_s)
        if self._back_probe_count < self.max_back_probes and not restart_due:
            self._back_probe_count += 1
            # 轻触空白安全区 / 尝试返回键脱困一次，留观察间隔禁止连续盲点
            if not self.client.dry_run:
                # driver 在未连接时返回 None (不再自动重连), 必须守卫,
                # 否则这里会 AttributeError; 未连接时跳过本次 back-probe。
                driver = self.client.driver
                if driver is not None:
                    driver.press("back")
                else:
                    log_warning(logger, "E_ADB_DISCONNECT",
                                "back-probe 跳过: 设备未连接 (driver 为 None)")
            self.ledger.record_popup(
                "layer3_watchdog", f"press_back_probe {self._back_probe_count}/{self.max_back_probes}", snap)
            time.sleep(1.2)
            return f"layer3:back_probe_{self._back_probe_count}/{self.max_back_probes}"

        # 仍无变化 -> 重启游戏客户端回到 HALL (已满足: 超过 restart_after_s
        # 或 back-probe 失败满 max_back_probes 次)
        self._stuck_recovery_stage = 0
        self._back_probe_count = 0
        log_warning(logger, "E_POPUP_STUCK",
                    "弹窗清理三层均无效 (停滞 %.0fs, back-probe 已满 %d 次或已过重启阈值 %.0fs), "
                    "重启游戏客户端回大厅, 快照=%s",
                    stuck_seconds, self.max_back_probes,
                    self.watchdog_stuck_s + self.restart_after_s, snap)
        self.client.restart_game()
        self.ledger.record_popup("layer3_watchdog", "restart_game", snap)
        time.sleep(4.0)
        # 重启后校验: 游戏是否回到前台; 不是则再拉一次前台并记录。
        if not self.client.is_game_foreground():
            log_warning(logger, "E_POPUP_STUCK", "重启后游戏仍不在前台, 再次尝试 bring_game_to_front")
            self.client.bring_game_to_front()
            time.sleep(1.5)
            if not self.client.is_game_foreground():
                log_error(logger, "E_ADB_DISCONNECT", "重启并拉前台后游戏仍不在前台, 放弃本局, 等待人工介入")
        # 被放弃的对局落账 (结果未知: win/net_beans 保持 None, 见 ledger 说明)
        abandoned = self.ledger.finish_game()
        if abandoned is not None:
            logger.info("异常重启: 已放弃对局 %s 落账 (结果未知)", abandoned.game_id)
        # 回调复位回合状态 (_round_initialized 等, 由 main.py 传入)
        if reset_round_callback is not None:
            try:
                reset_round_callback()
            except Exception as exc:
                log_warning(logger, "E_STATE_DESYNC", "重启后回合状态复位回调失败: %s", exc)
        return "layer3:restart_game"
