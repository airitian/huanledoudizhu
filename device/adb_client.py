"""第 1 层: ADB / uiautomator2 设备连接、画布去黑边归一化与统一抖动触控。

安全与风控纪律 (方案第 13、18、26 页):
1. Android 14+ (小米/OPPO/vivo 等) 需开启「USB调试(安全设置)」否则触控会被静默拦截。
2. 所有坐标按剔除刘海/挖孔黑边后的有效游戏画布归一化，不写死像素。
3. 业务代码严禁裸固定坐标点击，必须统一调用 jitter_click / jitter_click_norm。
"""
from __future__ import annotations

import random
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import uiautomator2 as u2  # type: ignore
except ImportError:
    u2 = None


@dataclass
class CanvasBounds:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(1, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(1, self.y2 - self.y1)


def detect_game_canvas(frame_bgr: np.ndarray, black_thresh: int = 12, margin_ratio_limit: float = 0.15) -> CanvasBounds:
    """自动检测并剔除刘海/挖孔/黑边，返回有效游戏画布像素边界。"""
    h, w = frame_bgr.shape[:2]
    gray = frame_bgr.mean(axis=2) if frame_bgr.ndim == 3 else frame_bgr
    col_mean = gray.mean(axis=0)
    row_mean = gray.mean(axis=1)

    max_x_crop = int(w * margin_ratio_limit)
    max_y_crop = int(h * margin_ratio_limit)

    x1 = 0
    while x1 < max_x_crop and col_mean[x1] < black_thresh:
        x1 += 1
    x2 = w
    while x2 > w - max_x_crop and col_mean[x2 - 1] < black_thresh:
        x2 -= 1

    y1 = 0
    while y1 < max_y_crop and row_mean[y1] < black_thresh:
        y1 += 1
    y2 = h
    while y2 > h - max_y_crop and row_mean[y2 - 1] < black_thresh:
        y2 -= 1

    return CanvasBounds(x1=x1, y1=y1, x2=x2, y2=y2)


class AdbDeviceClient:
    def __init__(self, device_cfg: Dict[str, Any], dry_run: bool = False) -> None:
        self.cfg = device_cfg
        dev = device_cfg.get("device", {})
        clk = device_cfg.get("click", {})

        self.serial: str = str(dev.get("serial", "") or "")
        self.app_package: str = str(dev.get("app_package", "com.qqgame.hlddz"))
        self.require_landscape: bool = bool(dev.get("require_landscape", True))

        jitter_cfg = clk.get("jitter_px", [5, 12])
        delay_cfg = clk.get("delay_ms", [80, 180])
        self.jitter_min_px = int(jitter_cfg[0])
        self.jitter_max_px = int(jitter_cfg[1])
        self.delay_min_ms = int(delay_cfg[0])
        self.delay_max_ms = int(delay_cfg[1])

        self.dry_run = dry_run
        self._driver: Any = None
        self.screen_width: int = int(dev.get("reference_resolution", [2400, 1080])[0])
        self.screen_height: int = int(dev.get("reference_resolution", [2400, 1080])[1])
        self.canvas = CanvasBounds(0, 0, self.screen_width, self.screen_height)
        self._last_click_ts: float = 0.0

    def connect(self) -> Dict[str, Any]:
        if self.dry_run:
            return {"dry_run": True, "displayWidth": self.screen_width, "displayHeight": self.screen_height}
        if u2 is None:
            raise RuntimeError("未安装 uiautomator2，请运行: pip install uiautomator2")

        self._driver = u2.connect(self.serial) if self.serial else u2.connect()
        info = self._driver.info
        self.screen_width = int(info.get("displayWidth", self.screen_width))
        self.screen_height = int(info.get("displayHeight", self.screen_height))

        # 校准有效游戏画布
        cb_cfg = self.cfg.get("device", {}).get("canvas_bounds", {})
        manual = cb_cfg.get("manual_override")
        if manual and len(manual) == 4:
            self.canvas = CanvasBounds(
                int(manual[0] * self.screen_width),
                int(manual[1] * self.screen_height),
                int(manual[2] * self.screen_width),
                int(manual[3] * self.screen_height),
            )
        elif cb_cfg.get("auto_detect", True):
            frame = self.raw_screenshot()
            if frame is not None:
                h, w = frame.shape[:2]
                self.screen_width, self.screen_height = w, h
                self.canvas = detect_game_canvas(frame)
        else:
            self.canvas = CanvasBounds(0, 0, self.screen_width, self.screen_height)
        return info

    @property
    def driver(self) -> Any:
        if self._driver is None and not self.dry_run:
            self.connect()
        return self._driver

    def raw_screenshot(self) -> Optional[np.ndarray]:
        if self.dry_run:
            return np.zeros((self.screen_height, self.screen_width, 3), dtype=np.uint8)
        img = self.driver.screenshot(format="opencv")
        return img

    def crop_to_canvas(self, raw_frame: np.ndarray) -> np.ndarray:
        """按当前有效画布裁剪图像，使下游视觉层坐标与不同设备刘海解耦。"""
        h, w = raw_frame.shape[:2]
        if w == self.screen_width and h == self.screen_height:
            c = self.canvas
            return raw_frame[c.y1 : c.y2, c.x1 : c.x2]
        # 若流式取帧做了缩放 (如 scrcpy max_width=1200)，按等比例映射画布边界
        sx = w / max(1, self.screen_width)
        sy = h / max(1, self.screen_height)
        x1 = int(round(self.canvas.x1 * sx))
        y1 = int(round(self.canvas.y1 * sy))
        x2 = int(round(self.canvas.x2 * sx))
        y2 = int(round(self.canvas.y2 * sy))
        return raw_frame[y1:y2, x1:x2]

    def canvas_px_to_screen_px(
        self,
        cx: float,
        cy: float,
        frame_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[int, int]:
        """将识别帧(可能缩放过的画布)像素坐标映射回真机物理屏幕像素坐标。"""
        fw, fh = frame_size if frame_size else (self.canvas.width, self.canvas.height)
        nx = cx / max(1, fw)
        ny = cy / max(1, fh)
        sx = int(round(self.canvas.x1 + nx * self.canvas.width))
        sy = int(round(self.canvas.y1 + ny * self.canvas.height))
        return sx, sy

    def _apply_jitter(
        self,
        sx: int,
        sy: int,
        screen_bounds: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[int, int]:
        """施加 ±[jitter_min_px, jitter_max_px] 随机抖动，且不超出目标可点范围。"""
        mag_x = random.randint(self.jitter_min_px, self.jitter_max_px)
        mag_y = random.randint(self.jitter_min_px, self.jitter_max_px)
        dx = mag_x * random.choice((-1, 1))
        dy = mag_y * random.choice((-1, 1))

        tx = sx + dx
        ty = sy + dy
        if screen_bounds is not None:
            bx1, by1, bx2, by2 = screen_bounds
            pad = 2
            tx = max(bx1 + pad, min(bx2 - pad, tx))
            ty = max(by1 + pad, min(by2 - pad, ty))
        tx = max(0, min(self.screen_width - 1, tx))
        ty = max(0, min(self.screen_height - 1, ty))
        return tx, ty

    def _enforce_click_delay(self) -> None:
        now = time.monotonic()
        min_gap = random.uniform(self.delay_min_ms, self.delay_max_ms) / 1000.0
        elapsed = now - self._last_click_ts
        if self._last_click_ts > 0 and elapsed < min_gap:
            time.sleep(min_gap - elapsed)
        self._last_click_ts = time.monotonic()

    def jitter_click(
        self,
        canvas_x: float,
        canvas_y: float,
        frame_size: Optional[Tuple[int, int]] = None,
        canvas_bounds: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[int, int]:
        """全项目唯一允许的像素点击入口: 强制抖动 + 随机间隔。"""
        sx, sy = self.canvas_px_to_screen_px(canvas_x, canvas_y, frame_size)
        s_bounds = None
        if canvas_bounds is not None:
            x1, y1 = self.canvas_px_to_screen_px(canvas_bounds[0], canvas_bounds[1], frame_size)
            x2, y2 = self.canvas_px_to_screen_px(canvas_bounds[2], canvas_bounds[3], frame_size)
            s_bounds = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

        tx, ty = self._apply_jitter(sx, sy, s_bounds)
        self._enforce_click_delay()
        if not self.dry_run:
            self.driver.click(tx, ty)
        return tx, ty

    def jitter_click_norm(
        self,
        nx: float,
        ny: float,
        box_norm: Optional[Tuple[float, float, float, float]] = None,
    ) -> Tuple[int, int]:
        """归一化画布坐标抖动点击。"""
        cx = nx * self.canvas.width
        cy = ny * self.canvas.height
        c_bounds = None
        if box_norm is not None:
            c_bounds = (
                int(box_norm[0] * self.canvas.width),
                int(box_norm[1] * self.canvas.height),
                int(box_norm[2] * self.canvas.width),
                int(box_norm[3] * self.canvas.height),
            )
        return self.jitter_click(cx, cy, frame_size=(self.canvas.width, self.canvas.height), canvas_bounds=c_bounds)

    def is_game_foreground(self) -> bool:
        if self.dry_run:
            return True
        try:
            cur = self.driver.app_current()
            return cur.get("package") == self.app_package
        except Exception:
            return False

    def bring_game_to_front(self) -> None:
        if self.dry_run:
            return
        self.driver.app_start(self.app_package, stop=False)

    def restart_game(self) -> None:
        if self.dry_run:
            return
        self.driver.app_stop(self.app_package)
        time.sleep(1.5)
        self.driver.app_start(self.app_package, stop=False)

    @staticmethod
    def list_adb_devices() -> list[str]:
        try:
            out = subprocess.check_output(["adb", "devices"], text=True, timeout=5)
        except Exception:
            return []
        devices = []
        for line in out.splitlines()[1:]:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] == "device":
                devices.append(parts[0])
        return devices
