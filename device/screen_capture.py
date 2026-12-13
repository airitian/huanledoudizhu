"""第 1 层: 高速画面采集 (scrcpy / minicap 流式取帧为主，u2 截屏为降级)。

硬红线 (方案第 18-19 页):
1. 启动时实测 uiautomator2 截屏耗时; 单帧平均 > 300ms 必须强制切流式取帧 (目标 < 50ms)。
   该红线对显式 backend="u2_screenshot" 同样强制 (B4): 超线时先试 scrcpy/minicap,
   都不可用则报错, 不静默接受超线后端。
2. 流式取帧永远只取最新帧 (latest())，识别慢于帧率时直接丢弃积压旧帧。
3. 帧龄 > 1000ms 即 stale: latest() 返回 (None, age_ms), 不把旧帧当新帧喂给识别。
4. 看门狗: 流式后端超过 watchdog_s (默认 3s) 无新帧, 重启后端一次; 再无帧则
   上报失败 (latest() 持续返回 None + E_CAPTURE_TIMEOUT), 由主循环决定停机。
5. 提供帧间相似度计算，用于判断出牌/炸弹动画是否已结束。
"""
from __future__ import annotations

import socket
import struct
import threading
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from device.adb_client import AdbDeviceClient
from utils.logging_setup import get_logger, log_error, log_warning

logger = get_logger("device.screen_capture")

# 帧龄超过该值即 stale, latest() 返回 (None, age) 而不是旧帧。
STALE_FRAME_MAX_MS = 1000.0


def compute_frame_similarity(frame_a: Optional[np.ndarray], frame_b: Optional[np.ndarray]) -> float:
    """轻量级归一化帧间相似度 [0, 1]，用于动画静止判定 (< 2ms)。"""
    if frame_a is None or frame_b is None or frame_a.shape != frame_b.shape:
        return 0.0
    small_a = cv2.resize(frame_a, (160, 72), interpolation=cv2.INTER_AREA)
    small_b = cv2.resize(frame_b, (160, 72), interpolation=cv2.INTER_AREA)
    diff = np.abs(small_a.astype(np.float32) - small_b.astype(np.float32)).mean() / 255.0
    return float(max(0.0, 1.0 - diff * 3.0))


class ScreenCapture:
    def __init__(self, client: AdbDeviceClient, capture_cfg: Dict[str, Any]) -> None:
        self.client = client
        self.cfg = capture_cfg
        self.requested_backend: str = str(capture_cfg.get("backend", "auto")).lower()
        self.max_frame_ms: float = float(capture_cfg.get("max_frame_ms", 300.0))
        self.target_frame_ms: float = float(capture_cfg.get("target_frame_ms", 50.0))
        self.benchmark_samples: int = int(capture_cfg.get("benchmark_samples", 10))
        # 帧龄 stale 阈值 (ms) 与流式看门狗超时 (s), 均可在 capture 配置中覆盖。
        self.stale_frame_max_ms: float = float(capture_cfg.get("stale_frame_max_ms", STALE_FRAME_MAX_MS))
        self.watchdog_s: float = float(capture_cfg.get("watchdog_s", 3.0))

        self.active_backend: str = "u2_screenshot"
        self.measured_u2_ms: Optional[float] = None
        # minicap/scrcpy 循环异常退出 (如 socket EOF) 后置 True, latest() 不再
        # 把它当成"只是暂时没帧", 而是触发看门狗重启/上报。
        self.backend_dead: bool = False

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._stream_started_ts: float = 0.0  # 流式后端启动时刻 (用于"从未收到帧"的计时)
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._scrcpy_client: Any = None
        self._watchdog_restarted: bool = False  # 看门狗本轮是否已重启过一次
        self._last_stale_log_ts: float = 0.0  # stale/看门狗告警节流 (5 秒一次)

    def start(self) -> str:
        """初始化采集通道；auto 模式下自动测速并在超 300ms 红线时切流式。"""
        if self.client.dry_run:
            self.active_backend = "dry_run"
            return self.active_backend

        if self.requested_backend == "scrcpy":
            if self._start_scrcpy_stream():
                logger.info("采集后端=scrcpy 流式取帧 (目标 <50ms)")
                return self.active_backend
            log_error(logger, "E_CAPTURE_TIMEOUT", "配置指定 scrcpy 但启动失败, 检查是否已安装 scrcpy-client/adbutils")
            raise RuntimeError("配置指定 scrcpy 流式取帧，但未能启动 scrcpy-client。请安装: pip install scrcpy-client adbutils")

        if self.requested_backend == "minicap":
            if self._start_minicap_stream():
                logger.info("采集后端=minicap 流式取帧")
                return self.active_backend
            log_error(logger, "E_CAPTURE_TIMEOUT", "配置指定 minicap 但无法连接 TCP 端口, 检查 minicap 服务是否启动")
            raise RuntimeError("配置指定 minicap 流式取帧，但无法连接到 minicap TCP 端口。")

        if self.requested_backend == "u2_screenshot":
            self.measured_u2_ms = self.benchmark_u2_screenshot(self.benchmark_samples)
            logger.info("采集后端=u2_screenshot, 单帧平均 %.1fms (红线 %.0fms)", self.measured_u2_ms, self.max_frame_ms)
            if self.measured_u2_ms > self.max_frame_ms:
                # B4: 显式 u2_screenshot 也强制执行 300ms 红线, 不是只告警了事。
                log_warning(logger, "E_CAPTURE_TIMEOUT", "u2 单帧 %.1fms 超过 %.0fms 红线, 尝试切 scrcpy/minicap 流式取帧",
                            self.measured_u2_ms, self.max_frame_ms)
                if self._start_scrcpy_stream():
                    logger.info("采集后端=scrcpy 流式取帧 (显式 u2 超时后切换)")
                    return self.active_backend
                if self._start_minicap_stream():
                    logger.info("采集后端=minicap 流式取帧 (显式 u2 超时后切换)")
                    return self.active_backend
                log_error(logger, "E_CAPTURE_TIMEOUT",
                          "显式 u2_screenshot 单帧 %.1fms 超红线且 scrcpy/minicap 均不可用, 拒绝以超线后端启动",
                          self.measured_u2_ms)
                raise RuntimeError(
                    f"uiautomator2 单帧截屏平均耗时 {self.measured_u2_ms:.1f}ms，超过方案红线 {self.max_frame_ms:.0f}ms，"
                    "且 scrcpy/minicap 流式取帧均不可用。请安装 scrcpy-client (pip install scrcpy-client adbutils) "
                    "或启动 minicap 流式服务后再运行。"
                )
            self.active_backend = "u2_screenshot"
            return self.active_backend

        # auto 模式: 优先尝试 scrcpy 流式；若不可用则测速 u2，超 300ms 红线尝试 minicap 并告警
        if self._start_scrcpy_stream():
            return self.active_backend

        self.measured_u2_ms = self.benchmark_u2_screenshot(self.benchmark_samples)
        logger.info("auto 模式 u2 测速: 单帧平均 %.1fms (红线 %.0fms)", self.measured_u2_ms, self.max_frame_ms)
        if self.measured_u2_ms > self.max_frame_ms:
            log_warning(logger, "E_CAPTURE_TIMEOUT", "u2 单帧 %.1fms 超红线, 尝试切 minicap 流式取帧", self.measured_u2_ms, self.max_frame_ms)
            if self._start_minicap_stream():
                logger.info("采集后端=minicap 流式取帧 (u2 超时后切换)")
                return self.active_backend
            raise RuntimeError(
                f"uiautomator2 单帧截屏平均耗时 {self.measured_u2_ms:.1f}ms，超过方案红线 {self.max_frame_ms:.0f}ms！"
                "请安装 scrcpy-client (pip install scrcpy-client adbutils) 或启动 minicap 流式服务后再运行。"
            )

        self.active_backend = "u2_screenshot"
        return self.active_backend

    def benchmark_u2_screenshot(self, samples: int = 10) -> float:
        """测 u2 截屏单帧平均耗时 (ms)。

        零帧成功时返回 inf (不是 0.0): 0.0 会被误读为"极快", 而 inf 能正确
        触发调用方的 >300ms 红线分支。
        """
        times_ms = []
        for _ in range(max(1, samples)):
            t0 = time.monotonic()
            frame = self.client.raw_screenshot()
            dt = (time.monotonic() - t0) * 1000.0
            if frame is not None:
                times_ms.append(dt)
        if not times_ms:
            return float("inf")
        return float(sum(times_ms) / len(times_ms))

    def _reset_stream_state(self) -> None:
        self.backend_dead = False
        self._watchdog_restarted = False
        self._stream_started_ts = time.monotonic()
        with self._lock:
            self._latest_frame = None
            self._latest_ts = 0.0

    def _start_scrcpy_stream(self) -> bool:
        try:
            import adbutils  # type: ignore
            import scrcpy    # type: ignore
        except ImportError:
            return False

        try:
            sc_cfg = self.cfg.get("scrcpy", {})
            adb = adbutils.AdbClient(host="127.0.0.1", port=5037)
            dev = adb.device(serial=self.client.serial) if self.client.serial else adb.device()
            sc = scrcpy.Client(
                device=dev,
                max_width=int(sc_cfg.get("max_width", 1200)),
                bitrate=int(sc_cfg.get("bitrate", 4000000)),
                max_fps=int(sc_cfg.get("max_fps", 20)),
            )

            def _on_frame(frame: Optional[np.ndarray]) -> None:
                if frame is None:
                    return
                cropped = self.client.crop_to_canvas(frame)
                with self._lock:
                    # 永远覆盖为最新帧，不排队积压
                    self._latest_frame = cropped
                    self._latest_ts = time.monotonic()

            sc.add_listener(scrcpy.EVENT_FRAME, _on_frame)
            sc.start(threaded=True)
            self._scrcpy_client = sc
            self.active_backend = "scrcpy"
            self._reset_stream_state()
            # 等待首帧到达 (最多 3 秒)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                with self._lock:
                    if self._latest_frame is not None:
                        return True
                time.sleep(0.03)
            self.stop()
            return False
        except Exception as exc:
            log_warning(logger, "E_CAPTURE_TIMEOUT", "scrcpy 流启动失败, 将回退测速 u2/尝试 minicap: %s", exc)
            return False

    def _start_minicap_stream(self) -> bool:
        mc_cfg = self.cfg.get("minicap", {})
        host = str(mc_cfg.get("host", "127.0.0.1"))
        port = int(mc_cfg.get("port", 1717))
        try:
            sock = socket.create_connection((host, port), timeout=1.5)
        except OSError:
            return False

        self._stop_event.clear()
        self._reset_stream_state()
        self._worker_thread = threading.Thread(
            target=self._minicap_loop, args=(sock,), daemon=True, name="minicap-stream"
        )
        self._worker_thread.start()
        self.active_backend = "minicap"

        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline:
            with self._lock:
                if self._latest_frame is not None:
                    return True
            time.sleep(0.03)
        self.stop()
        return False

    def _minicap_loop(self, sock: socket.socket) -> None:
        try:
            # 读取 24 字节 minicap global header
            header = self._recv_exact(sock, 24)
            if not header:
                # socket EOF: 不是"暂时没帧", 是后端已死, 必须记日志并标记。
                log_error(logger, "E_CAPTURE_TIMEOUT", "minicap 流异常结束: 读 global header 时 socket EOF, 后端已死, 等待看门狗重启")
                self.backend_dead = True
                return
            while not self._stop_event.is_set():
                size_bytes = self._recv_exact(sock, 4)
                if not size_bytes:
                    log_error(logger, "E_CAPTURE_TIMEOUT", "minicap 流异常结束: 读帧长度时 socket EOF, 后端已死, 等待看门狗重启")
                    self.backend_dead = True
                    break
                frame_len = struct.unpack("<I", size_bytes)[0]
                if frame_len == 0 or frame_len > 64 * 1024 * 1024:
                    log_error(logger, "E_CAPTURE_TIMEOUT", "minicap 流异常结束: 非法帧长度 %d, 后端已死, 等待看门狗重启", frame_len)
                    self.backend_dead = True
                    break
                jpg_bytes = self._recv_exact(sock, frame_len)
                if not jpg_bytes:
                    log_error(logger, "E_CAPTURE_TIMEOUT", "minicap 流异常结束: 读帧体时 socket EOF, 后端已死, 等待看门狗重启")
                    self.backend_dead = True
                    break
                arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is not None:
                    cropped = self.client.crop_to_canvas(frame)
                    with self._lock:
                        self._latest_frame = cropped
                        self._latest_ts = time.monotonic()
        except OSError as exc:
            log_error(logger, "E_CAPTURE_TIMEOUT", "minicap 流 socket 异常: %s, 后端已死, 等待看门狗重启", exc)
            self.backend_dead = True
        finally:
            try:
                sock.close()
            except OSError:
                pass
            # 非主动停止却退出了循环: 后端已死 (主动 stop() 时 _stop_event 已置位, 不标记)。
            if not self._stop_event.is_set():
                self.backend_dead = True

    @staticmethod
    def _recv_exact(sock: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                return b""
            buf.extend(chunk)
        return bytes(buf)

    def _restart_streaming_backend(self) -> bool:
        """看门狗重启: 按当前流式后端类型重建一次。成功则复位看门狗状态。"""
        backend = self.active_backend
        logger.info("看门狗重启流式后端: %s", backend)
        self.stop()
        ok = self._start_scrcpy_stream() if backend == "scrcpy" else self._start_minicap_stream()
        if ok:
            self._watchdog_restarted = True  # 本轮已用掉唯一一次重启机会
            logger.info("看门狗重启成功: 后端=%s", self.active_backend)
        else:
            self._watchdog_restarted = True
            log_error(logger, "E_CAPTURE_TIMEOUT", "看门狗重启流式后端 %s 失败, 采集已不可用", backend)
        return ok

    def _stream_age_ms(self) -> float:
        """距最新帧的年龄 (ms); 从未收到帧时按流启动时刻计时, 未启动为 inf。"""
        with self._lock:
            if self._latest_frame is not None:
                return (time.monotonic() - self._latest_ts) * 1000.0
            if self._stream_started_ts > 0:
                return (time.monotonic() - self._stream_started_ts) * 1000.0
        return float("inf")

    def _throttled_stale_log(self, msg: str, *args: Any) -> None:
        now = time.monotonic()
        if now - self._last_stale_log_ts >= 5.0:
            self._last_stale_log_ts = now
            log_warning(logger, "E_CAPTURE_TIMEOUT", msg, *args)

    def latest(self) -> Tuple[Optional[np.ndarray], float]:
        """获取最新画布帧及帧龄 (ms)。流式模式下只取最新帧并丢弃积压。

        Stale 规则: 帧龄 > stale_frame_max_ms (默认 1000ms) 时返回 (None, age),
        不把旧帧当新帧喂给识别; u2 截屏单次耗时 > 1000ms 同样返回 (None, dt)。
        看门狗: 流式后端无新帧超过 watchdog_s (默认 3s) 或后端已死时,
        在 latest() 调用中重启后端一次; 重启后仍无帧则持续返回 (None, age)
        并记 E_CAPTURE_TIMEOUT, 由主循环决定停机。看门狗依赖主循环持续
        调用 latest() 轮询, 不是独立线程。
        """
        if self.active_backend in ("scrcpy", "minicap"):
            age_ms = self._stream_age_ms()
            if self.backend_dead or age_ms > self.watchdog_s * 1000.0:
                if not self._watchdog_restarted:
                    self._throttled_stale_log(
                        "流式后端 %s 无新帧 %.0fms (看门狗阈值 %.0fs), 重启后端一次",
                        self.active_backend, age_ms, self.watchdog_s)
                    self._restart_streaming_backend()
                    return None, age_ms
                self._throttled_stale_log(
                    "流式后端 %s 看门狗已重启过一次仍无新帧 %.0fms, 采集失败",
                    self.active_backend, age_ms)
                return None, age_ms
            with self._lock:
                if self._latest_frame is None:
                    return None, age_ms
                if age_ms > self.stale_frame_max_ms:
                    self._throttled_stale_log(
                        "帧已 stale: 年龄 %.0fms > %.0fms, 返回 None", age_ms, self.stale_frame_max_ms)
                    return None, age_ms
                # 本轮 stall 已结束 (又有新帧了): 复位"已重启一次"标记, 下一次
                # 独立 stall 仍可获得一次看门狗重启机会。
                self._watchdog_restarted = False
                return self._latest_frame.copy(), age_ms

        t0 = time.monotonic()
        raw = self.client.raw_screenshot()
        dt_ms = (time.monotonic() - t0) * 1000.0
        if raw is None:
            return None, dt_ms
        if dt_ms > self.stale_frame_max_ms:
            self._throttled_stale_log("u2 截屏耗时 %.0fms > stale 阈值 %.0fms, 本帧丢弃", dt_ms, self.stale_frame_max_ms)
            return None, dt_ms
        return self.client.crop_to_canvas(raw), dt_ms

    def stop(self) -> None:
        logger.info("停止采集: 后端=%s", self.active_backend)
        self._stop_event.set()
        if self._scrcpy_client is not None:
            try:
                self._scrcpy_client.stop()
            except Exception:
                pass
            self._scrcpy_client = None
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=1.0)
            self._worker_thread = None
        self.backend_dead = False
