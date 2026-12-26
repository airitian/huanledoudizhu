"""huanledoudizhu 主循环入口与 10 态状态机调度 (修订版 v2.2)。

用法:
  - 阶段一连通性与取帧测速验收:
      python -m scripts.verify_env
  - 模拟空跑 (无需连接真机，验证全链路装配):
      python main.py --dry-run --max-loops 5
  - 脚本帧干跑 (用真实截图目录演练 detect->decide->execute, 点击被 stub):
      python main.py --dry-run --dry-run-frames fixtures/frames --max-loops 5
  - 真机运行 (阶段三/四/五):
      python main.py [--allow-partial-tbd]

干跑说明 (诚实口径):
- 不带 --dry-run-frames 的 --dry-run 只验证装配与启动, BIDDING /
  DOUBLING / PLAYING / SETTLEMENT 等阶段均未演练, 不得当作全链路通过。
- 带 --dry-run-frames 时逐帧跑 detect->decide->execute (点击 stub),
  结束时打印实际演练到的阶段清单与未演练阶段。

分工说明 (M14):
- game/state_machine.py 的 15s 看门狗只覆盖非活跃阶段 (PLAYING /
  WAITING / BIDDING / DOUBLING 时不触发 EXCEPTION, 该文件属另一 worker)。
- 活跃阶段看门狗由本文件实现: _run_iteration() 每帧算帧签名, 活跃阶段
  15s 无有意义变化即强制转 EXCEPTION 并走 recovery.handle_exception。
"""
from __future__ import annotations

import argparse
import inspect
import logging
import random
import signal
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from controller.executor import ActionExecutor
from controller.recovery import RecoveryManager
from device.adb_client import AdbDeviceClient
from device.screen_capture import ScreenCapture, compute_frame_similarity
from game.state import GameState
from game.turn_tracker import record_opponent_turns
from game.state_machine import GamePhase, StateMachine
from review import trigger_async_review
from strategy.bid_double import BidDoubleEvaluator, BidRound
from strategy.router import StrategyRouter
from utils.config_loader import AppConfig, ConfigError, MissingCalibrationError, load_config
from utils.ledger import GameLedger, TurnRecord
from utils.logging_setup import get_logger, log_error, log_warning, set_log_context, setup_logging
from vision.detector_opencv import OpenCVDetector
from vision.types import DetectionResult


# 运行时日志由 utils/logging_setup.setup_logging() 在 main() 里配置
# (控制台 INFO + logs/app.log + logs/app.jsonl, 5 MB x 5 轮转, 带错误码).
# 这里只取 logger, 不再用 logging.basicConfig (旧写法只有控制台、无文件、无轮转).
logger = logging.getLogger("huanledoudizhu")

# 主循环单步连续异常上限 (B6): 达到即停机, 不无限重试
MAX_CONSECUTIVE_LOOP_ERRORS = 5
# 连续取帧失败上限: 达到即尝试重启采集后端, 重启失败则停机
MAX_CONSECUTIVE_CAPTURE_NONE = 5
# 牌局初始化重试上限 (M21): 达到即放弃本局
MAX_ROUND_INIT_ATTEMPTS = 5
# 活跃阶段无变化即判停滞的秒数 (M14, 与 state_machine watchdog_stuck_s 对齐)
ACTIVE_WATCHDOG_S = 15.0


class _AbortLoop(Exception):
    """主循环内需要干净停机的信号 (非经典场次拦截、HOSTED 恢复禁用等),
    由 run() 捕获后走 finally 停采集退出, 不经过异常计数。"""


class DouZeroMobileBot:
    def __init__(
        self,
        cfg: AppConfig,
        dry_run: bool = False,
        allow_partial_tbd: bool = False,
        dry_run_frames_dir: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.dry_run = dry_run
        self.dry_run_frames_dir = dry_run_frames_dir
        self._stop_requested = False

        # 启动前检查阶段一 TBD 清单 (方案第 12 & 28 页)
        strict_tbd = bool(cfg.strategy.get("execution", {}).get("strict_tbd_check", True))
        tbd_items = cfg.regions.list_tbd()
        bypass_reason: Optional[str] = None
        if allow_partial_tbd:
            bypass_reason = "--allow-partial-tbd"
        elif dry_run:
            bypass_reason = "--dry-run"
        elif not strict_tbd:
            bypass_reason = "config execution.strict_tbd_check=false"
        if strict_tbd and tbd_items and not allow_partial_tbd and not dry_run:
            log_error(logger, "E_TBD_MISSING", "启动拦截: regions.yaml 仍有未标定的 TBD 项: %s", tbd_items)
            raise MissingCalibrationError(
                f"regions.yaml 中仍有未标定的 TBD 项: {tbd_items}。"
                "请先完成阶段一标定 (python -m vision.calibrate --tbd <name>)，"
                "或仅在人工进房调试时传入 --allow-partial-tbd。"
            )
        # TBD 门禁被绕过时必须留一条告警 (无论绕过原因是什么)。
        if tbd_items and bypass_reason is not None:
            log_warning(logger, "E_TBD_MISSING",
                        "TBD 门禁被绕过 (原因: %s), 未标定项仍为 null: %s, 相关功能可能被禁用或降级",
                        bypass_reason, tbd_items)

        # B7: btn_unhost 是 HOSTED 恢复的启动拦截项。未标定时无人值守启动
        # 必须拒绝, 只允许显式 --allow-partial-tbd (此时 HOSTED 恢复禁用,
        # 一旦进入托管即停机); --dry-run 不连真机, 仅告警不拦截。
        self.hosted_recovery_disabled = cfg.regions.get_optional("btn_unhost") is None
        if self.hosted_recovery_disabled:
            if dry_run:
                log_warning(logger, "E_TBD_MISSING",
                            "btn_unhost 未标定, 但本次为 --dry-run (不连真机), 仅告警不拦截")
            elif allow_partial_tbd:
                log_warning(logger, "E_TBD_MISSING",
                            "btn_unhost 未标定 (--allow-partial-tbd 已显式传入): HOSTED 恢复已禁用, "
                            "一旦进入托管将直接停机等待人工, 不做盲点解除")
            else:
                log_error(logger, "E_TBD_MISSING",
                          "启动拦截: btn_unhost 未标定, 无人值守下无法解除托管。"
                          "请先标定 btn_unhost, 或仅在人工调试时传入 --allow-partial-tbd")
                raise MissingCalibrationError(
                    "regions.yaml 中 btn_unhost 为 null, HOSTED 恢复不可用, 拒绝无人值守启动。"
                    "请运行 python -m vision.calibrate --tbd btn_unhost, "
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
            watchdog_stuck_s=float(timing.get("watchdog_stuck_s", ACTIVE_WATCHDOG_S)),
        )

        # 第 4 层: 策略层 (EV 叫牌/加倍 + 强基座 + 残局算杀 + 规则兜底)
        # bid_timeout_s 正常在 timing 节, 这里合并进 bid_double cfg 再构造
        # (strategy/bid_double.py M6: 默认 0.2s, 与 timing 同值)。
        bid_cfg = dict(cfg.strategy.get("bid_double", {}))
        bid_cfg.setdefault(
            "bid_timeout_s", float(timing.get("bid_timeout_s", 0.2))
        )
        self.bid_eval = BidDoubleEvaluator(bid_cfg)
        self.router = StrategyRouter(cfg.strategy)
        # 路由器是否接受 deadline 参数由另一 worker 的签名决定: 防御式探测,
        # 接受就传, 不接受就按旧签名调用, 绝不因此崩溃。
        try:
            self._router_accepts_deadline = (
                "deadline" in inspect.signature(self.router.decide_play).parameters
            )
        except (TypeError, ValueError):
            self._router_accepts_deadline = False
        self.turn_hard_limit_s = float(timing.get("turn_hard_limit_s", 4.0))

        # 第 5 层 & 独立日志评估层
        log_cfg = cfg.strategy.get("logging", {})
        self.ledger = GameLedger(
            ledger_path=log_cfg.get("ledger_path", "logs/games.jsonl"),
            snapshots_dir=log_cfg.get("snapshots_dir", "logs/snapshots"),
            max_bytes=int(log_cfg.get("ledger_max_bytes", 50 * 1024 * 1024)),
            max_games=int(log_cfg.get("ledger_max_games", 1000)),
        )
        exec_cfg = cfg.strategy.get("execution", {})
        self.executor = ActionExecutor(
            self.client,
            cfg.regions,
            max_corrections=int(exec_cfg.get("max_select_corrections", 2)),
            selected_offset_factor=float(exec_cfg.get("selected_offset_factor", 1.0)),
        )
        rec_cfg = cfg.strategy.get("recovery", {})
        self.recovery = RecoveryManager(
            self.client,
            self.executor,
            cfg.regions,
            self.ledger,
            unhost_target_s=float(timing.get("unhost_target_s", 3.0)),
            watchdog_stuck_s=float(timing.get("watchdog_stuck_s", ACTIVE_WATCHDOG_S)),
            restart_after_s=float(rec_cfg.get("restart_after_s", 10.0)),
            max_back_probes=int(rec_cfg.get("max_back_probes", 2)),
            hosted_snapshot_throttle_s=float(rec_cfg.get("hosted_snapshot_throttle_s", 30.0)),
        )
        self.hosted_max_attempts = int(rec_cfg.get("hosted_max_attempts", 3))
        backoff = rec_cfg.get("hosted_backoff_s", [1.0, 2.0, 4.0])
        self.hosted_backoff_s = [float(v) for v in backoff]

        self.anim_stable_th = float(vis_cfg.get("animation_stable_threshold", 0.96))
        self.loop_sleep_s = float(timing.get("loop_sleep_s", 0.03))
        self.farmer_double_wait_s = float(timing.get("farmer_double_wait_s", 1.5))
        self.think_delay_ms = cfg.device.get("click", {}).get("think_delay_ms", [180, 420])
        self.low_countdown_fast_s = int(timing.get("low_countdown_fast_s", 5))

        self._prev_frame = None
        self._last_frame = None
        self._round_initialized = False
        self._round_init_attempts = 0
        self._round_init_failed = False
        self.bid_round = BidRound()
        self._opp_last_seen = {}
        self._turn_index = 0
        self._games_in_burst = 0
        self._consecutive_errors = 0
        self._capture_none_streak = 0
        self._hosted_attempts = 0
        # M14 活跃阶段看门狗: main.py 侧的帧签名与最后变化时间
        self._last_active_signature = None
        self._last_active_change_at = time.monotonic()

    def request_stop(self) -> None:
        logger.info("收到停止信号，将在当前动作间隙安全退出...")
        self._stop_requested = True

    def reset_round_state(self) -> None:
        """公开复位方法: 回合级状态清零 (供 recovery 重启后回调与 HALL/结算复用)。"""
        self._round_initialized = False
        self._round_init_attempts = 0
        self._round_init_failed = False
        self.bid_round = BidRound()
        self._opp_last_seen = {}
        self.sm.reset_round()
        self._turn_index = 0

    def _sleep_interruptible(self, seconds: float) -> None:
        """按小片 sleep 并检查停止标志, 不用一次长 sleep 拖住停机信号。"""
        deadline = time.monotonic() + max(0.0, float(seconds))
        while not self._stop_requested and time.monotonic() < deadline:
            time.sleep(min(0.25, deadline - time.monotonic()))

    def _grab_and_detect(self) -> Optional[DetectionResult]:
        frame, _ = self.capture.latest()
        if frame is None:
            return None
        return self.detector.detect(frame)

    @staticmethod
    def _frame_signature(det: DetectionResult) -> tuple:
        """与 state_machine._frame_signature 同口径的有意义变化签名。"""
        return (
            tuple(c.rank for c in det.my_hand),
            tuple(c.rank for c in det.left_played),
            tuple(c.rank for c in det.right_played),
            det.left_count,
            det.right_count,
            tuple(sorted(det.buttons.keys())),
            getattr(det, "countdown_s", None),
            getattr(det, "trustee", False),
        )

    def _decide_play(self, countdown_s: Optional[int]):
        """防御式传 deadline: 路由器接受就传, 不接受就按旧签名调用。"""
        limit = self.turn_hard_limit_s
        if countdown_s is not None:
            limit = min(limit, float(countdown_s))
        deadline = time.monotonic() + max(0.5, limit)
        if self._router_accepts_deadline:
            try:
                return self.router.decide_play(self.state, countdown_s=countdown_s, deadline=deadline), deadline
            except TypeError:
                # 签名探测与实际调用不一致时回退到无 deadline 调用
                self._router_accepts_deadline = False
        return self.router.decide_play(self.state, countdown_s=countdown_s), deadline

    # ------------------------------------------------------------------
    # 干跑: 脚本帧模式
    # ------------------------------------------------------------------
    def _run_dry_run_frames(self, frames_dir: str) -> None:
        """--dry-run-frames <dir>: 用目录里的真实 PNG 逐帧跑
        detect -> decide -> execute (点击已被 dry_run stub, 不碰真机),
        结束打印实际演练到的阶段与未演练阶段。合成黑帧不算"全链路"。"""
        d = Path(frames_dir)
        pngs = sorted(d.glob("*.png")) if d.is_dir() else []
        if not pngs:
            logger.warning("干跑帧目录 %s 不存在或无 PNG, 未演练任何阶段 (只验证了装配/启动)", frames_dir)
            print(f"[dry-run-frames] 目录 {frames_dir} 无可用 PNG 帧, 未演练任何阶段。")
            return
        try:
            import cv2  # type: ignore
        except ImportError:
            cv2 = None  # type: ignore
        exercised: set = set()
        decisions = 0
        outcomes: dict = {}
        for png in pngs:
            frame = None
            if cv2 is not None:
                frame = cv2.imread(str(png))
            if frame is None:
                try:
                    from PIL import Image  # type: ignore
                    import numpy as np  # type: ignore
                    frame = np.asarray(Image.open(png).convert("RGB"))[:, :, ::-1]
                except Exception as exc:
                    logger.warning("干跑帧 %s 读取失败, 跳过: %s", png.name, exc)
                    continue
            det = self.detector.detect(frame)
            phase = self.sm.infer_phase(det)
            exercised.add(phase.value)
            if phase == GamePhase.PLAYING and det.my_hand:
                self._ensure_round_initialized(det)
                if self._round_initialized:
                    countdown = getattr(det, "countdown_s", None)
                    decision, _dl = self._decide_play(countdown)
                    decisions += 1
                    outcome = self.executor.execute_play(
                        det=det,
                        target_ranks=decision.cards_ranks,
                        grab_and_detect=lambda: det,
                        allow_skip_verify=False,
                    )
                    outcomes[outcome.action_type] = outcomes.get(outcome.action_type, 0) + 1
            elif phase == GamePhase.BIDDING and det.my_hand:
                self.bid_eval.decide_bid([c.rank for c in det.my_hand])
                decisions += 1
        all_phases = {p.value for p in GamePhase}
        print(f"[dry-run-frames] 处理 {len(pngs)} 帧, 演练到阶段: {sorted(exercised)}, "
              f"未演练阶段: {sorted(all_phases - exercised)}, 决策 {decisions} 次, 执行结果: {outcomes}")
        logger.info("脚本帧干跑完成: %d 帧, 演练阶段=%s, 未演练=%s, 决策=%d, 执行=%s",
                    len(pngs), sorted(exercised), sorted(all_phases - exercised), decisions, outcomes)

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    def run(self, max_loops: Optional[int] = None) -> None:
        if self.dry_run_frames_dir:
            self._run_dry_run_frames(self.dry_run_frames_dir)
            return
        if self.dry_run:
            log_warning(logger, "E_TBD_MISSING",
                        "--dry-run 未提供 --dry-run-frames: 本次只验证装配与启动, "
                        "BIDDING / DOUBLING / PLAYING / WAITING / SETTLEMENT / HOSTED / "
                        "EXCEPTION 等阶段均未演练, 不得当作全链路通过")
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
                try:
                    self._run_iteration()
                    self._consecutive_errors = 0
                except _AbortLoop as exc:
                    log_error(logger, "E_STATE_DESYNC", "主循环干净停机: %s", exc)
                    break
                except Exception as exc:
                    # B6: 单步异常不炸整局: 记码、快照、重同步、继续; 连续 5 次才停机
                    self._consecutive_errors += 1
                    log_error(logger, "E_STATE_DESYNC",
                              "主循环单步异常 (连续 %d/%d): %s",
                              self._consecutive_errors, MAX_CONSECUTIVE_LOOP_ERRORS, exc)
                    try:
                        snap = self.ledger.save_exception_snapshot(
                            "loop_exception", self._last_frame,
                            {"consecutive_errors": self._consecutive_errors, "error": str(exc)})
                        logger.info("单步异常快照: %s", snap)
                    except Exception:
                        pass
                    try:
                        post_det = self._grab_and_detect()
                        if post_det is not None:
                            self.state.resync_from_frame(post_det)
                    except Exception:
                        pass
                    if self._consecutive_errors >= MAX_CONSECUTIVE_LOOP_ERRORS:
                        log_error(logger, "E_STATE_DESYNC",
                                  "连续 %d 次单步异常, 放弃继续运行, 干净停机",
                                  MAX_CONSECUTIVE_LOOP_ERRORS)
                        break
                    continue
        finally:
            self.capture.stop()
            logger.info("已安全停止采集并退出。")

    def _run_iteration(self) -> None:
        """一次主循环单步 (由 run() 包 try/except, 见 B6)。"""
        frame, frame_ms = self.capture.latest()
        self._last_frame = frame
        if frame is None:
            #  stale capture 当取帧失败处理: 连续失败即重启后端, 重启失败停机
            self._capture_none_streak += 1
            if self._capture_none_streak == 1:
                log_warning(logger, "E_CAPTURE_TIMEOUT", "取帧返回 None (第 1 次), 等待下一帧")
            if self._capture_none_streak >= MAX_CONSECUTIVE_CAPTURE_NONE:
                log_error(logger, "E_CAPTURE_TIMEOUT",
                          "连续 %d 次取帧失败, 尝试重启采集后端", self._capture_none_streak)
                self._capture_none_streak = 0
                try:
                    self.capture.stop()
                    backend = self.capture.start()
                    logger.info("采集后端重启成功: %s", backend)
                except Exception as exc:
                    raise _AbortLoop(f"取帧失败且采集后端重启失败: {exc}")
            self._sleep_interruptible(self.loop_sleep_s)
            return
        self._capture_none_streak = 0

        # 动画防抖: 帧间剧烈变化时不识别、不点击
        sim = compute_frame_similarity(self._prev_frame, frame)
        self._prev_frame = frame
        if sim < self.anim_stable_th and self.sm.phase in (GamePhase.PLAYING, GamePhase.WAITING):
            self._sleep_interruptible(self.loop_sleep_s)
            return

        det = self.detector.detect(frame)

        # 场次防误入校验 (方案第 21 页): detector 字段防御式读取。
        # mode_is_classic=False 且 mode_checked 未明确为 False (即校验已完成)
        # 时才拦截; mode_checked=False 表示本帧校验尚未完成, 不拦截只告警。
        mode_is_classic = getattr(det, "mode_is_classic", None)
        mode_checked = getattr(det, "mode_checked", None)
        if mode_is_classic is False and mode_checked is not False:
            snap = self.ledger.save_exception_snapshot("non_classic_mode_abort", frame, det.to_compact_dict())
            log_error(logger, "E_CONFIG_INVALID", "检测到当前场次非经典洗牌模式，按方案红线立即停机！快照=%s", snap)
            raise _AbortLoop("非经典洗牌模式")
        if mode_is_classic is False and mode_checked is False:
            log_warning(logger, "E_CONFIG_INVALID", "场次校验尚未完成 (mode_checked=False), 暂不拦截, 等待下一帧确认")

        prev_phase = self.sm.phase
        phase = self.sm.infer_phase(det)
        if phase != prev_phase:
            set_log_context(phase=phase.value)
            logger.info("状态切换: %s -> %s (conf=%.2f, frame=%.1fms)", prev_phase.value, phase.value, det.confidence, frame_ms)

        # M14 活跃阶段看门狗 (main.py 侧; state_machine 的看门狗不覆盖活跃阶段):
        # 帧签名 15s 无有意义变化且处于 PLAYING/WAITING/BIDDING/DOUBLING 时强制 EXCEPTION。
        now_mono = time.monotonic()
        sig = self._frame_signature(det)
        if sig != self._last_active_signature:
            self._last_active_signature = sig
            self._last_active_change_at = now_mono
        active_stuck_s = now_mono - self._last_active_change_at
        if phase in (GamePhase.PLAYING, GamePhase.WAITING, GamePhase.BIDDING, GamePhase.DOUBLING) \
                and active_stuck_s >= ACTIVE_WATCHDOG_S:
            log_warning(logger, "E_POPUP_STUCK",
                        "活跃阶段 %.0fs 无有意义状态变化 (main.py 活跃看门狗), 强制转 EXCEPTION",
                        active_stuck_s)
            phase = self.sm.transition(GamePhase.EXCEPTION)
            set_log_context(phase=phase.value)

        # 分状态调度
        if phase == GamePhase.HOSTED:
            self._handle_hosted_phase(det, frame)
            return

        if phase == GamePhase.EXCEPTION:
            stuck_s = time.monotonic() - self._last_active_change_at
            action = self.recovery.handle_exception(
                det, frame, stuck_s, reset_round_callback=self.reset_round_state)
            logger.warning("异常恢复执行: %s", action)
            return

        if phase == GamePhase.HALL:
            self.reset_round_state()
            self._hosted_attempts = 0
            self.recovery.reset_hosted_episode()
            (self.executor.click_button(det, "start")
             or self.executor.click_button(det, "quick_start")
             or self.executor.click_button(det, "ddz_entry"))
            self._sleep_interruptible(0.6)
            return

        if phase == GamePhase.BIDDING:
            if self.ledger.current_game is None:
                rec0 = self.ledger.start_game()
                set_log_context(game_id=rec0.game_id)
            if det.my_hand:
                hand = [c.rank for c in det.my_hand]
                bid = self.bid_round.propose(self.bid_eval, hand, det.buttons)
                if bid is None or not self.executor.click_button(det, bid.action):
                    return
                logger.info("EV叫牌决策: %s (%s)", bid.action, bid.reason)
                self.bid_round.commit(hand, bid.action)
                if self.ledger.current_game:
                    self.ledger.current_game.bid_action = bid.action
                self._sleep_interruptible(0.5)
            return

        if phase == GamePhase.DOUBLING:
            self._ensure_round_initialized(det)
            if self.state.my_role in ("landlord_up", "landlord_down"):
                self._sleep_interruptible(self.farmer_double_wait_s)
            dbl = self.bid_eval.decide_double(
                my_role=self.state.my_role,
                hand_ranks=[c.rank for c in det.my_hand],
                bottom_ranks=[c.rank for c in det.landlord_cards],
            )
            dbl_action = getattr(dbl, "action", "no_double")
            dbl_mingpai = bool(getattr(dbl, "mingpai", False))
            logger.info("EV加倍决策: %s (mingpai=%s, %s)", dbl_action, dbl_mingpai, getattr(dbl, "reason", ""))
            if self.ledger.current_game:
                self.ledger.current_game.double_action = dbl_action
            # M12: dbl.mingpai 为真时先点明牌再点加倍 (UI 顺序假设: 明牌与加倍
            # 同条出现, 先亮明再加倍; 若实测顺序相反, 调整此处两行顺序)。
            # dbl 对象属另一 worker, mingpai/action 均用 getattr 防御式读取。
            if dbl_mingpai:
                if self.executor.click_button(det, "mingpai"):
                    logger.info("已点击明牌 (dbl.mingpai=true)")
                else:
                    log_warning(logger, "E_EXEC_CORRECTION_FAIL", "dbl.mingpai=true 但未找到 mingpai 按钮, 继续加倍")
            self.executor.click_button(det, dbl_action)
            self._sleep_interruptible(0.5)
            return

        if phase == GamePhase.WAITING:
            self._ensure_round_initialized(det)
            self._update_opponent_plays(det, my_turn=False)
            self._sleep_interruptible(self.loop_sleep_s)
            return

        if phase == GamePhase.PLAYING:
            self._ensure_round_initialized(det)
            # My buttons are up: both opponents before me have acted, so
            # passes can be inferred and recorded before deciding.
            self._update_opponent_plays(det, my_turn=True)
            self._handle_my_turn(det, frame)
            return

        if phase == GamePhase.SETTLEMENT:
            # M22: 结算结果防御式读取 detector 字段 (当前 detector 不提供,
            # 均为 None -> finish_game 保持 win/net_beans null = 结果未知)。
            win = getattr(det, "settlement_win", None)
            if win is None:
                win = getattr(det, "win", None)
            net_beans = getattr(det, "settlement_net_beans", None)
            if net_beans is None:
                net_beans = getattr(det, "net_beans", None)
            final_multiplier = getattr(det, "settlement_final_multiplier", None)
            if final_multiplier is None:
                final_multiplier = getattr(det, "final_multiplier", None)
            if win is None and net_beans is None and final_multiplier is None:
                logger.info("结算结果未知: detector 未提供 settlement_win/net_beans/final_multiplier "
                            "字段, 账本 win/net_beans 保持 null (不做胜负分析)")
            rec = self.ledger.finish_game(win=win, net_beans=net_beans, final_multiplier=final_multiplier)
            set_log_context(game_id="-")
            if rec is not None:
                logger.info("对局结算落账: %s (turns=%d, degraded=%s, win=%s, net_beans=%s, multiplier=%s)",
                            rec.game_id, len(rec.turns), rec.degraded, rec.win, rec.net_beans, rec.final_multiplier)
                trigger_async_review(asdict(rec), self.cfg.strategy.get("review", {}))
            self.reset_round_state()
            self.executor.click_button(det, "continue", fallback_region="btn_continue") or self.executor.click_button(det, "play_again")
            self._maybe_rest_between_bursts()
            self._sleep_interruptible(1.0)
            return

        self._sleep_interruptible(self.loop_sleep_s)

    def _handle_hosted_phase(self, det: DetectionResult, frame: object) -> None:
        """HOSTED 分支 (M15): recovery 单次尝试 + main.py 侧 3 次总预算与
        1/2/4s 退避; 预算耗尽则重启应用, 仍失败则放弃本局并继续循环。"""
        if self.hosted_recovery_disabled:
            log_error(logger, "E_HOSTED", "已进入 HOSTED 但 btn_unhost 未标定 (HOSTED 恢复已禁用), 停机等待人工")
            raise _AbortLoop("btn_unhost 未标定, HOSTED 无法解除")
        recovered = self.recovery.handle_hosted(det, frame, self._grab_and_detect)
        if recovered:
            self._hosted_attempts = 0
            self.recovery.reset_hosted_episode()
            post_det = self._grab_and_detect()
            if post_det is not None:
                self.state.resync_from_frame(post_det)
            return
        self._hosted_attempts += 1
        if self._hosted_attempts >= self.hosted_max_attempts:
            log_error(logger, "E_HOSTED", "托管解除重试预算耗尽 (%d 次), 重启应用并放弃本局",
                      self.hosted_max_attempts)
            self._hosted_attempts = 0
            self.recovery.reset_hosted_episode()
            try:
                self.client.restart_game()
                self._sleep_interruptible(2.0)
                if not self.client.is_game_foreground():
                    self.client.bring_game_to_front()
            except Exception as exc:
                log_error(logger, "E_ADB_DISCONNECT", "托管预算耗尽后重启应用失败: %s", exc)
                raise _AbortLoop(f"托管解除失败且重启应用失败: {exc}")
            abandoned = self.ledger.finish_game()
            if abandoned is not None:
                logger.info("托管失败放弃对局 %s 落账 (结果未知)", abandoned.game_id)
            self.reset_round_state()
            return
        backoff = self.hosted_backoff_s[min(self._hosted_attempts - 1, len(self.hosted_backoff_s) - 1)]
        logger.info("托管解除第 %d/%d 次失败, %.0fs 后重试", self._hosted_attempts, self.hosted_max_attempts, backoff)
        self._sleep_interruptible(backoff)

    def _ensure_round_initialized(self, det: DetectionResult) -> bool:
        """M21: _round_initialized 只有 initialize_round 返回 ok 时才置 True。
        失败则记码 + 快照, 下一帧重试, 满 5 次放弃本局 (之后 _handle_my_turn
        会直接跳过出牌, 直到 HALL/结算复位)。"""
        if self._round_initialized:
            if det.landlord_cards and not self.state.bottom_cards_locked:
                self.state.lock_bottom_cards_if_needed([c.rank for c in det.landlord_cards])
            return True
        if self._round_init_failed:
            return False
        if not det.my_hand or det.landlord_seat == "unknown":
            return False
        # 底牌只在我方为地主时传入: 对手当地主时, 底牌只从 bottom_cards_opened
        # ROI 在首手前锁存, 不由本处随手传入 (见 run_offline_eval 同口径)。
        bottom = ([c.rank for c in det.landlord_cards]
                  if det.landlord_cards and det.landlord_seat == "me" else None)
        ok = self.state.initialize_round(
            my_hand_ranks=[c.rank for c in det.my_hand],
            landlord_seat=det.landlord_seat,
            bottom_cards_ranks=bottom,
            tracker_counts=det.tracker_counts,
        )
        if ok:
            self._round_initialized = True
            self._round_init_attempts = 0
            if self.ledger.current_game is None:
                rec0 = self.ledger.start_game()
                set_log_context(game_id=rec0.game_id)
            if self.ledger.current_game:
                self.ledger.current_game.my_role = self.state.my_role
            logger.info("牌局账本初始化: role=%s, state_synced=%s, bottom_locked=%s", self.state.my_role, ok, self.state.bottom_cards_locked)
            return True
        self._round_init_attempts += 1
        log_warning(logger, "E_STATE_DESYNC", "牌局初始化失败 (第 %d/%d 次), 下一帧重试: %s",
                    self._round_init_attempts, MAX_ROUND_INIT_ATTEMPTS, self.state.desync_reason)
        try:
            snap = self.ledger.save_exception_snapshot(
                f"round_init_failed_{self._round_init_attempts}", self._last_frame, det.to_compact_dict())
            logger.info("初始化失败快照: %s", snap)
        except Exception:
            pass
        if self._round_init_attempts >= MAX_ROUND_INIT_ATTEMPTS:
            self._round_init_failed = True
            log_error(logger, "E_STATE_DESYNC", "牌局初始化连续 %d 次失败, 放弃本局 (desync/abort round)",
                      MAX_ROUND_INIT_ATTEMPTS)
        return False

    def _update_opponent_plays(self, det: DetectionResult, my_turn: bool = False) -> None:
        """Record opponent plays AND passes in turn order (right, then left).

        Waiting frames only commit plays proven by a remaining-count drop
        or two-frame confirmation (an empty area alone is not a pass).
        At my turn every opponent before me has acted, so passes are
        inferred from unchanged counts / stale areas and recorded before
        deciding -- last_move_dict then holds [] for a passer and
        partner_last_card can trigger.
        """
        if not self._round_initialized:
            return
        confirmed = set()
        for seat, played_objs in (("left", det.left_played), ("right", det.right_played)):
            ranks = [c.rank for c in played_objs]
            if ranks and self.sm.confirm_opponent_play(seat, ranks) is not None:
                confirmed.add(seat)
        recorded = record_opponent_turns(
            self.state,
            [c.rank for c in det.left_played],
            [c.rank for c in det.right_played],
            counts=(det.left_count, det.right_count),
            last_seen=self._opp_last_seen,
            my_turn=my_turn,
            tracker_counts=det.tracker_counts,
            confirmed=confirmed,
        )
        if recorded:
            logger.info("对手动作入账 (轮次序): %s", recorded)
        if not self.state.state_synced:
            log_warning(logger, "E_STATE_DESYNC", "对手动作校验异常，已切换降级纯规则: %s",
                        self.state.desync_reason)

    def _handle_my_turn(self, det: DetectionResult, frame: object) -> None:
        if not det.my_hand:
            return
        if not self._round_initialized:
            # M21: 初始化未成功时不出牌, 等下一帧重试初始化 (满 5 次后本局已放弃)
            log_warning(logger, "E_STATE_DESYNC", "牌局未初始化完成, 本手跳过出牌等待初始化")
            return
        # fast_mode 取自 detector 实测 countdown_s (防御式读取, 无值时不 fast)。
        countdown_s = getattr(det, "countdown_s", None)
        fast_mode = countdown_s is not None and countdown_s <= self.low_countdown_fast_s
        # 思考随机停顿 (倒计时不足时跳过); 用可中断 sleep, 停机信号不被长睡拖住
        if not fast_mode and not self.dry_run:
            self._sleep_interruptible(random.uniform(self.think_delay_ms[0], self.think_delay_ms[1]) / 1000.0)

        self.state.joker_counts = det.joker_counts
        decision, deadline = self._decide_play(countdown_s)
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
            allow_skip_verify_reason=(
                f"倒计时 {countdown_s}s <= fast 阈值 {self.low_countdown_fast_s}s" if fast_mode else ""),
            deadline=deadline,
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
                countdown_s=countdown_s,
                note=f"{decision.note} | exec={outcome.note}",
            )
        )

        if outcome.success:
            self.state.record_play("me", decision.cards_ranks, source="self_exec")
        else:
            snap = self.ledger.save_exception_snapshot("exec_play_failed", frame, {"decision": decision.cards_ranks, "exec": outcome.note})
            log_warning(logger, "E_EXEC_CORRECTION_FAIL", "执行层异常: %s，保存快照 %s 并触发重同步", outcome.note, snap)
            post_det = self._grab_and_detect()
            if post_det is not None:
                self.state.resync_from_frame(post_det)

        self._sleep_interruptible(0.45)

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
                # 长休息按小片 sleep, 收到停止信号可提前退出
                self._sleep_interruptible(rest_s)


def main() -> int:
    parser = argparse.ArgumentParser(description="欢乐斗地主手机安卓版 AI 自动打牌系统 (huanledoudizhu)")
    parser.add_argument("--config-dir", default="config", help="配置文件目录")
    parser.add_argument("--dry-run", action="store_true", help="离线空跑，不连接真实手机")
    parser.add_argument("--dry-run-frames", default=None, help="脚本帧干跑: 真实 PNG 截图目录 (须配合 --dry-run, 未提供时干跑只验证装配/启动)")
    parser.add_argument("--allow-partial-tbd", action="store_true", help="允许部分 TBD ROI 为空 (仅用于阶段三人工进房调试)")
    parser.add_argument("--max-loops", type=int, default=None, help="最大主循环步数 (调试用)")
    args = parser.parse_args()

    if args.dry_run_frames:
        args.dry_run = True

    # B6: 启动阶段 load_config / bot 构造失败要记 E_CONFIG_INVALID 后干净退出,
    # 不要把裸 traceback 甩给用户。注意: load_config 失败时还没有日志配置,
    # 先用默认配置起日志再记码。
    try:
        cfg = load_config(args.config_dir)
    except ConfigError as exc:
        setup_logging({})
        log_error(get_logger("main"), "E_CONFIG_INVALID", "配置加载失败, 干净退出: %s", exc)
        print(f"配置错误 (E_CONFIG_INVALID): {exc}", file=sys.stderr)
        return 2
    setup_logging(cfg.strategy.get("logging", {}))
    get_logger("main").info("日志已就绪: 控制台 + logs/app.log + logs/app.jsonl (查问题: python -m utils.logging_setup --tail 50)")
    try:
        bot = DouZeroMobileBot(cfg, dry_run=args.dry_run, allow_partial_tbd=args.allow_partial_tbd,
                               dry_run_frames_dir=args.dry_run_frames)
    except (ConfigError, MissingCalibrationError) as exc:
        log_error(get_logger("main"), "E_CONFIG_INVALID", "启动校验失败, 干净退出: %s", exc)
        print(f"启动校验失败 (E_CONFIG_INVALID): {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        log_error(get_logger("main"), "E_CONFIG_INVALID", "Bot 构造失败, 干净退出: %s", exc)
        print(f"Bot 构造失败: {exc}", file=sys.stderr)
        return 2

    def _sig_handler(_signum, _frame):
        bot.request_stop()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)
    try:
        bot.run(max_loops=args.max_loops)
    except Exception as exc:
        log_error(get_logger("main"), "E_STATE_DESYNC", "主循环顶层异常, 干净退出: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
