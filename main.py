"""huanledoudizhu 主循环入口与 10 态状态机调度 (修订版 v2.2)。

用法:
  - 阶段一连通性与取帧测速验收:
      python -m scripts.verify_env
  - 模拟空跑 (无需连接真机，验证全链路装配):
      python main.py --dry-run --max-loops 5
  - 真机运行 (阶段三/四/五):
      python main.py [--allow-partial-tbd]
"""
from __future__ import annotations

import argparse
import logging
import random
import signal
import time
from dataclasses import asdict
from typing import Optional

from controller.executor import ActionExecutor
from controller.recovery import RecoveryManager
from device.adb_client import AdbDeviceClient
from device.screen_capture import ScreenCapture, compute_frame_similarity
from game.state import GameState
from game.state_machine import GamePhase, StateMachine
from review import trigger_async_review
from strategy.bid_double import BidDoubleEvaluator
from strategy.router import StrategyRouter
from utils.config_loader import AppConfig, MissingCalibrationError, load_config
from utils.ledger import GameLedger, TurnRecord
from vision.detector_opencv import OpenCVDetector
from vision.types import DetectionResult


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("huanledoudizhu")


class DouZeroMobileBot:
    def __init__(
        self,
        cfg: AppConfig,
        dry_run: bool = False,
        allow_partial_tbd: bool = False,
    ) -> None:
        self.cfg = cfg
        self.dry_run = dry_run
        self._stop_requested = False

        # 启动前检查阶段一 TBD 清单 (方案第 12 & 28 页)
        strict_tbd = bool(cfg.strategy.get("execution", {}).get("strict_tbd_check", True))
        tbd_items = cfg.regions.list_tbd()
        if strict_tbd and tbd_items and not allow_partial_tbd and not dry_run:
            raise MissingCalibrationError(
                f"regions.yaml 中仍有未标定的 TBD 项: {tbd_items}。"
                "请先完成阶段一标定 (python -m vision.calibrate --tbd <name>)，"
                "或仅在人工进房调试时传入 --allow-partial-tbd。"
            )

        # 第 1 层: 设备与采集层
        self.client = AdbDeviceClient(cfg.device, dry_run=dry_run)
        self.capture = ScreenCapture(self.client, cfg.device.get("capture", {}))

        # 第 2 层: 视觉识别层 (OpenCV 默认，二期可切 YOLO)
        vis_cfg = cfg.strategy.get("vision", {})
        if str(vis_cfg.get("detector", "opencv")).lower() == "yolo":
            from vision.detector_yolo import YOLODetector
            self.detector = YOLODetector(cfg.regions, vis_cfg)
        else:
            self.detector = OpenCVDetector(cfg.regions, vis_cfg)

        # 第 3 层: 状态层与 10 态状态机
        timing = cfg.strategy.get("timing", {})
        self.state = GameState()
        self.sm = StateMachine(
            opponent_confirm_frames=int(vis_cfg.get("opponent_confirm_frames", 2)),
            watchdog_stuck_s=float(timing.get("watchdog_stuck_s", 15.0)),
        )

        # 第 4 层: 策略层 (EV 叫牌/加倍 + 强基座 + 残局算杀 + 规则兜底)
        self.bid_eval = BidDoubleEvaluator(cfg.strategy.get("bid_double", {}))
        self.router = StrategyRouter(cfg.strategy)

        # 第 5 层 & 独立日志评估层
        log_cfg = cfg.strategy.get("logging", {})
        self.ledger = GameLedger(
            ledger_path=log_cfg.get("ledger_path", "logs/games.jsonl"),
            snapshots_dir=log_cfg.get("snapshots_dir", "logs/snapshots"),
        )
        self.executor = ActionExecutor(
            self.client,
            cfg.regions,
            max_corrections=int(cfg.strategy.get("execution", {}).get("max_select_corrections", 2)),
        )
        self.recovery = RecoveryManager(
            self.client,
            self.executor,
            cfg.regions,
            self.ledger,
            unhost_target_s=float(timing.get("unhost_target_s", 3.0)),
        )

        self.anim_stable_th = float(vis_cfg.get("animation_stable_threshold", 0.96))
        self.loop_sleep_s = float(timing.get("loop_sleep_s", 0.03))
        self.farmer_double_wait_s = float(timing.get("farmer_double_wait_s", 1.5))
        self.think_delay_ms = cfg.device.get("click", {}).get("think_delay_ms", [180, 420])
        self.low_countdown_fast_s = int(timing.get("low_countdown_fast_s", 5))

        self._prev_frame = None
        self._round_initialized = False
        self._bid_called_by_me = False
        self._turn_index = 0
        self._games_in_burst = 0

    def request_stop(self) -> None:
        logger.info("收到停止信号，将在当前动作间隙安全退出...")
        self._stop_requested = True

    def _grab_and_detect(self) -> Optional[DetectionResult]:
        frame, _ = self.capture.latest()
        if frame is None:
            return None
        return self.detector.detect(frame)

    def run(self, max_loops: Optional[int] = None) -> None:
        info = self.client.connect()
        backend = self.capture.start()
        logger.info(
            "启动成功 | mode=classic | backend=%s | resolution=%sx%s | engine=%s",
            backend,
            info.get("displayWidth"),
            info.get("displayHeight"),
            self.router.engine.name,
        )

        loops = 0
        try:
            while not self._stop_requested:
                if max_loops is not None and loops >= max_loops:
                    break
                loops += 1

                frame, frame_ms = self.capture.latest()
                if frame is None:
                    time.sleep(self.loop_sleep_s)
                    continue

                # 动画防抖: 帧间剧烈变化时不识别、不点击
                sim = compute_frame_similarity(self._prev_frame, frame)
                self._prev_frame = frame
                if loops > 1 and sim < self.anim_stable_th and self.sm.phase in (GamePhase.PLAYING, GamePhase.WAITING):
                    time.sleep(self.loop_sleep_s)
                    continue

                det = self.detector.detect(frame)

                # 场次防误入校验 (方案第 21 页)
                if det.mode_is_classic is False:
                    logger.error("检测到当前场次非经典洗牌模式，按方案红线立即停机！")
                    self.ledger.save_exception_snapshot("non_classic_mode_abort", frame, det.to_compact_dict())
                    break

                prev_phase = self.sm.phase
                phase = self.sm.infer_phase(det)
                if phase != prev_phase:
                    logger.info("状态切换: %s -> %s (conf=%.2f, frame=%.1fms)", prev_phase.value, phase.value, det.confidence, frame_ms)

                # 分状态调度
                if phase == GamePhase.HOSTED:
                    recovered = self.recovery.handle_hosted(det, frame, self._grab_and_detect)
                    if recovered:
                        post_det = self._grab_and_detect()
                        if post_det is not None:
                            self.state.resync_from_frame(post_det)
                    continue

                if phase == GamePhase.EXCEPTION:
                    stuck_s = time.time() - self.sm.last_meaningful_change_at
                    action = self.recovery.handle_exception(det, frame, stuck_s)
                    logger.warning("异常恢复执行: %s", action)
                    continue

                if phase == GamePhase.HALL:
                    self._round_initialized = False
                    self._bid_called_by_me = False
                    self._turn_index = 0
                    self.executor.click_button(det, "start") or self.executor.click_button(det, "quick_start")
                    time.sleep(0.6)
                    continue

                if phase == GamePhase.BIDDING:
                    if self.ledger.current_game is None:
                        self.ledger.start_game()
                    if det.my_hand:
                        someone_called = ("rob" in det.buttons or "no_rob" in det.buttons)
                        bid = self.bid_eval.decide_bid(
                            [c.rank for c in det.my_hand],
                            someone_called=someone_called,
                            i_already_called=self._bid_called_by_me,
                        )
                        logger.info("EV叫牌决策: %s (%s)", bid.action, bid.reason)
                        if bid.action in ("call", "rob"):
                            self._bid_called_by_me = True
                        if self.ledger.current_game:
                            self.ledger.current_game.bid_action = bid.action
                        self.executor.click_button(det, bid.action)
                        time.sleep(0.5)
                    continue

                if phase == GamePhase.DOUBLING:
                    self._ensure_round_initialized(det)
                    if self.state.my_role in ("landlord_up", "landlord_down"):
                        time.sleep(self.farmer_double_wait_s)
                    dbl = self.bid_eval.decide_double(
                        my_role=self.state.my_role,
                        hand_ranks=[c.rank for c in det.my_hand],
                        bottom_ranks=[c.rank for c in det.landlord_cards],
                    )
                    logger.info("EV加倍决策: %s (mingpai=%s, %s)", dbl.action, dbl.mingpai, dbl.reason)
                    if self.ledger.current_game:
                        self.ledger.current_game.double_action = dbl.action
                    self.executor.click_button(det, dbl.action)
                    time.sleep(0.5)
                    continue

                if phase == GamePhase.WAITING:
                    self._ensure_round_initialized(det)
                    self._update_opponent_plays(det)
                    time.sleep(self.loop_sleep_s)
                    continue

                if phase == GamePhase.PLAYING:
                    self._ensure_round_initialized(det)
                    self._update_opponent_plays(det)
                    self._handle_my_turn(det, frame)
                    continue

                if phase == GamePhase.SETTLEMENT:
                    rec = self.ledger.finish_game()
                    if rec is not None:
                        logger.info("对局结算落账: %s (turns=%d, degraded=%s)", rec.game_id, len(rec.turns), rec.degraded)
                        trigger_async_review(asdict(rec), self.cfg.strategy.get("review", {}))
                    self._round_initialized = False
                    self.executor.click_button(det, "continue", fallback_region="btn_continue") or self.executor.click_button(det, "play_again")
                    self._maybe_rest_between_bursts()
                    time.sleep(1.0)
                    continue

                time.sleep(self.loop_sleep_s)
        finally:
            self.capture.stop()
            logger.info("已安全停止采集并退出。")

    def _ensure_round_initialized(self, det: DetectionResult) -> None:
        if self._round_initialized:
            if det.landlord_cards and not self.state.bottom_cards_locked:
                self.state.lock_bottom_cards_if_needed([c.rank for c in det.landlord_cards])
            return
        if not det.my_hand or det.landlord_seat == "unknown":
            return
        ok = self.state.initialize_round(
            my_hand_ranks=[c.rank for c in det.my_hand],
            landlord_seat=det.landlord_seat,
            bottom_cards_ranks=[c.rank for c in det.landlord_cards] if det.landlord_cards else None,
            tracker_counts=det.tracker_counts,
        )
        self._round_initialized = True
        if self.ledger.current_game is None:
            self.ledger.start_game()
        if self.ledger.current_game:
            self.ledger.current_game.my_role = self.state.my_role
        logger.info("牌局账本初始化: role=%s, state_synced=%s, bottom_locked=%s", self.state.my_role, ok, self.state.bottom_cards_locked)

    def _update_opponent_plays(self, det: DetectionResult) -> None:
        for seat, played_objs, rem_cnt in (
            ("left", det.left_played, det.left_count),
            ("right", det.right_played, det.right_count),
        ):
            ranks = [c.rank for c in played_objs]
            if not ranks:
                continue
            confirmed = self.sm.confirm_opponent_play(seat, ranks)
            if confirmed is not None:
                ok = self.state.record_play(
                    seat=seat,
                    played_ranks=confirmed,
                    observed_remaining=rem_cnt,
                    new_tracker_counts=det.tracker_counts,
                )
                if not ok:
                    logger.warning("对手出牌守恒校验异常，已切换降级纯规则: %s", self.state.desync_reason)

    def _handle_my_turn(self, det: DetectionResult, frame: object) -> None:
        if not det.my_hand:
            return
        # 思考随机停顿 (倒计时不足时跳过)
        fast_mode = det.countdown_s is not None and det.countdown_s <= self.low_countdown_fast_s
        if not fast_mode and not self.dry_run:
            time.sleep(random.uniform(self.think_delay_ms[0], self.think_delay_ms[1]) / 1000.0)

        decision = self.router.decide_play(self.state, countdown_s=det.countdown_s)
        logger.info(
            "出牌决策 [%s | synced=%s | %.1fms]: %s (%s)",
            decision.source,
            decision.state_synced,
            decision.latency_ms,
            decision.cards_ranks if decision.cards_ranks else "PASS",
            decision.note,
        )

        outcome = self.executor.execute_play(
            det=det,
            target_ranks=decision.cards_ranks,
            grab_and_detect=self._grab_and_detect,
            allow_skip_verify=fast_mode,
        )

        self._turn_index += 1
        self.ledger.record_turn(
            TurnRecord(
                turn_index=self._turn_index,
                seat="me",
                action_cards=decision.cards_ranks,
                source=decision.source,
                state_synced=decision.state_synced,
                latency_ms=decision.latency_ms,
                countdown_s=det.countdown_s,
                note=f"{decision.note} | exec={outcome.note}",
            )
        )

        if outcome.success:
            self.state.record_play("me", decision.cards_ranks, source="self_exec")
        else:
            logger.warning("执行层异常: %s，保存快照并触发重同步", outcome.note)
            self.ledger.save_exception_snapshot("exec_play_failed", frame, {"decision": decision.cards_ranks, "exec": outcome.note})
            post_det = self._grab_and_detect()
            if post_det is not None:
                self.state.resync_from_frame(post_det)

        time.sleep(0.45)

    def _maybe_rest_between_bursts(self) -> None:
        self._games_in_burst += 1
        sess = self.cfg.device.get("click", {}).get("session", {})
        burst_range = sess.get("max_games_per_burst", [8, 15])
        rest_range = sess.get("rest_seconds_between_bursts", [120, 300])
        if self._games_in_burst >= random.randint(int(burst_range[0]), int(burst_range[1])):
            rest_s = random.uniform(float(rest_range[0]), float(rest_range[1]))
            logger.info("已连打 %d 局，随机防风控/降温休息 %.0f 秒...", self._games_in_burst, rest_s)
            self._games_in_burst = 0
            if not self.dry_run:
                time.sleep(rest_s)


def main() -> None:
    parser = argparse.ArgumentParser(description="欢乐斗地主手机安卓版 AI 自动打牌系统 (huanledoudizhu)")
    parser.add_argument("--config-dir", default="config", help="配置文件目录")
    parser.add_argument("--dry-run", action="store_true", help="离线空跑，不连接真实手机")
    parser.add_argument("--allow-partial-tbd", action="store_true", help="允许部分 TBD ROI 为空 (仅用于阶段三人工进房调试)")
    parser.add_argument("--max-loops", type=int, default=None, help="最大主循环步数 (调试用)")
    args = parser.parse_args()

    cfg = load_config(args.config_dir)
    bot = DouZeroMobileBot(cfg, dry_run=args.dry_run, allow_partial_tbd=args.allow_partial_tbd)

    def _sig_handler(_signum, _frame):
        bot.request_stop()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)
    bot.run(max_loops=args.max_loops)


if __name__ == "__main__":
    main()
