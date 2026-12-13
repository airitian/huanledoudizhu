"""第 1 层: 高速画面采集 (scrcpy / minicap 流式取帧为主，u2 截屏为降级)。

硬红线 (方案第 18-19 页):
1. 启动时实测 uiautomator2 截屏耗时; 单帧平均 > 300ms 必须强制切流式取帧 (目标 < 50ms)。
2. 流式取帧永远只取最新帧 (latest())，识别慢于帧率时直接丢弃积压旧帧。
3. 提供帧间相似度计算，用于判断出牌/炸弹动画是否已结束。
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

        self.active_backend: str = "u2_screenshot"
        self.measured_u2_ms: Optional[float] = None

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._scrcpy_client: Any = None

    def start(self) -> str:
        """初始化采集通道；auto 模式下自动测速并在超 300ms 红线时切流式。"""
        if self.client.dry_run:
            self.active_backend = "dry_run"
            return self.active_backend

        if self.requested_backend == "scrcpy":
            if self._start_scrcpy_stream():
                return self.active_backend
            raise RuntimeError("配置指定 scrcpy 流式取帧，但未能启动 scrcpy-client。请安装: pip install scrcpy-client adbutils")

        if self.requested_backend == "minicap":
            if self._start_minicap_stream():
                return self.active_backend
            raise RuntimeError("配置指定 minicap 流式取帧，但无法连接到 minicap TCP 端口。")

        if self.requested_backend == "u2_screenshot":
            self.measured_u2_ms = self.benchmark_u2_screenshot(self.benchmark_samples)
            self.active_backend = "u2_screenshot"
            return self.active_backend

        # auto 模式: 优先尝试 scrcpy 流式；若不可用则测速 u2，超 300ms 红线尝试 minicap 并告警
        if self._start_scrcpy_stream():
            return self.active_backend

        self.measured_u2_ms = self.benchmark_u2_screenshot(self.benchmark_samples)
        if self.measured_u2_ms > self.max_frame_ms:
            if self._start_minicap_stream():
                return self.active_backend
            raise RuntimeError(
                f"uiautomator2 单帧截屏平均耗时 {self.measured_u2_ms:.1f}ms，超过方案红线 {self.max_frame_ms:.0f}ms！"
                "请安装 scrcpy-client (pip install scrcpy-client adbutils) 或启动 minicap 流式服务后再运行。"
            )

        self.active_backend = "u2_screenshot"
        return self.active_backend

    def benchmark_u2_screenshot(self, samples: int = 10) -> float:
        times_ms = []
        for _ in range(max(1, samples)):
            t0 = time.monotonic()
            frame = self.client.raw_screenshot()
            dt = (time.monotonic() - t0) * 1000.0
            if frame is not None:
                times_ms.append(dt)
        return float(sum(times_ms) / max(1, len(times_ms)))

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
            # 等待首帧到达 (最多 3 秒)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                with self._lock:
                    if self._latest_frame is not None:
                        return True
                time.sleep(0.03)
            self.stop()
            return False
        except Exception:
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
                return
            while not self._stop_event.is_set():
                size_bytes = self._recv_exact(sock, 4)
                if not size_bytes:
                    break
                frame_len = struct.unpack("<I", size_bytes)[0]
                jpg_bytes = self._recv_exact(sock, frame_len)
                if not jpg_bytes:
                    break
                arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is not None:
                    cropped = self.client.crop_to_canvas(frame)
                    with self._lock:
                        self._latest_frame = cropped
                        self._latest_ts = time.monotonic()
        finally:
            try:
                sock.close()
            except OSError:
                pass

    @staticmethod
    def _recv_exact(sock: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                return b""
            buf.extend(chunk)
        return bytes(buf)

    def latest(self) -> Tuple[Optional[np.ndarray], float]:
        """获取最新画布帧及采集耗时/年龄信息。流式模式下只取最新帧并丢弃积压。"""
        if self.active_backend in ("scrcpy", "minicap"):
            with self._lock:
                if self._latest_frame is None:
                    return None, 0.0
                return self._latest_frame.copy(), (time.monotonic() - self._latest_ts) * 1000.0

        t0 = time.monotonic()
        raw = self.client.raw_screenshot()
        dt_ms = (time.monotonic() - t0) * 1000.0
        if raw is None:
            return None, dt_ms
        return self.client.crop_to_canvas(raw), dt_ms

    def stop(self) -> None:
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
