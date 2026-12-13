"""第 1 层: ADB / uiautomator2 设备连接、画布去黑边归一化与统一抖动触控。

安全与风控纪律 (方案第 13、18、26 页):
1. Android 14+ (小米/OPPO/vivo 等) 需开启「USB调试(安全设置)」否则触控会被静默拦截。
2. 所有坐标按剔除刘海/挖孔黑边后的有效游戏画布归一化，不写死像素。
3. 业务代码严禁裸固定坐标点击，必须统一调用 jitter_click / jitter_click_norm。
"""
from __future__ import annotations

import logging
import random
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from utils.logging_setup import get_logger, log_error, log_warning

logger = get_logger("device.adb_client")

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


def _frame_is_near_black(frame_bgr: np.ndarray, black_thresh: int = 12) -> bool:
    """整帧是否近黑/近均匀 (黑屏、锁屏、未点亮): 均值低于阈值, 或亮度标准差
    极小 (无任何有效内容可供区分黑边与画面)。近黑帧上算出的画布不可信。"""
    gray = frame_bgr.mean(axis=2) if frame_bgr.ndim == 3 else frame_bgr.astype(float)
    return float(gray.mean()) < black_thresh or float(gray.std()) < 2.0


def detect_game_canvas(frame_bgr: np.ndarray, black_thresh: int = 12, margin_ratio_limit: float = 0.15) -> CanvasBounds:
    """自动检测并剔除刘海/挖孔/黑边，返回有效游戏画布像素边界。

    M25: 近黑/近均匀帧不接受任何裁剪结果, 直接返回整帧画布——黑屏上
    "左右全是黑边"会把画布裁成一条缝, 比不裁更危险。
    """
    h, w = frame_bgr.shape[:2]
    if _frame_is_near_black(frame_bgr, black_thresh):
        return CanvasBounds(0, 0, w, h)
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
        # 画布是否已由一次有效 (非近黑) 检测确定; 置位后 connect() 不再重复检测,
        # 尺寸变化/回大厅后的重检只走显式的 revalidate_canvas()。
        self._canvas_validated: bool = False
        self._last_click_ts: float = 0.0

    @staticmethod
    def _validate_manual_override(manual: Any) -> Tuple[float, float, float, float]:
        """校验 canvas_bounds.manual_override: 4 元归一化坐标, 0<=x1<x2<=1,
        0<=y1<y2<=1。非法时记 E_CONFIG_INVALID 并抛错, 不用错值裁画布。"""
        if not (isinstance(manual, (list, tuple)) and len(manual) == 4):
            log_error(logger, "E_CONFIG_INVALID", "canvas_bounds.manual_override 必须为 4 元归一化坐标, 当前为: %r", manual)
            raise ValueError(f"canvas_bounds.manual_override 必须为 4 元归一化坐标 [x1, y1, x2, y2], 当前为: {manual!r}")
        try:
            x1, y1, x2, y2 = [float(v) for v in manual]
        except (TypeError, ValueError):
            log_error(logger, "E_CONFIG_INVALID", "canvas_bounds.manual_override 含非数值: %r", manual)
            raise ValueError(f"canvas_bounds.manual_override 含非数值: {manual!r}")
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            log_error(logger, "E_CONFIG_INVALID", "canvas_bounds.manual_override 越界或倒置: %s", [x1, y1, x2, y2])
            raise ValueError(f"canvas_bounds.manual_override 越界或倒置: {[x1, y1, x2, y2]} (须满足 0<=x1<x2<=1, 0<=y1<y2<=1)")
        return (x1, y1, x2, y2)

    def _enforce_landscape(self) -> None:
        """require_landscape 强制执行: 横屏游戏拿到竖屏分辨率即报错停机,
        不静默用竖屏坐标跑下去。"""
        if self.require_landscape and self.screen_height > self.screen_width:
            log_error(logger, "E_CONFIG_INVALID",
                      "屏幕方向为竖屏 (%sx%s), 但 require_landscape=true 要求横屏; 请旋转手机/检查旋转锁定",
                      self.screen_width, self.screen_height)
            raise RuntimeError(
                f"屏幕方向为竖屏 ({self.screen_width}x{self.screen_height}), 与 require_landscape=true 冲突。"
                "请将手机转横屏后再运行。"
            )

    def revalidate_canvas(self, frame: Optional[np.ndarray] = None, force: bool = False) -> bool:
        """重检有效游戏画布 (M25)。

        调用时机: 帧尺寸变化时 (crop_to_canvas 在宽高比变化时自动调),
        或回到大厅 HALL 后由主循环显式调用 (画布可能随界面变化)。
        frame 为 None 时现截一帧; 近黑帧或截不到帧时返回 False 且保留旧画布。
        显式调用是唯一重检入口: driver 不再自动连接, connect() 也不在对局中
        重复检测, 避免对局中途画布漂移。
        """
        if frame is None:
            frame = self.raw_screenshot()
            if frame is None:
                log_warning(logger, "E_ADB_DISCONNECT", "重检画布失败: 截不到帧, 保留旧画布 %s", self.canvas)
                return False
        h, w = frame.shape[:2]
        size_changed = (w != self.screen_width or h != self.screen_height)
        if not force and not size_changed and self._canvas_validated:
            return True
        if _frame_is_near_black(frame):
            log_warning(logger, "E_ADB_DISCONNECT", "重检画布跳过: 当前帧近黑 (黑屏/锁屏?), 保留旧画布 %s", self.canvas)
            return False
        self.screen_width, self.screen_height = w, h
        self._enforce_landscape()
        self.canvas = detect_game_canvas(frame)
        self._canvas_validated = True
        logger.info("画布已重检: 分辨率=%sx%s 画布=(%s,%s)-(%s,%s)", self.screen_width, self.screen_height,
                    self.canvas.x1, self.canvas.y1, self.canvas.x2, self.canvas.y2)
        return True

    def connect(self) -> Dict[str, Any]:
        if self.dry_run:
            return {"dry_run": True, "displayWidth": self.screen_width, "displayHeight": self.screen_height}
        if u2 is None:
            log_error(logger, "E_ADB_DISCONNECT", "未安装 uiautomator2, 无法连接手机")
            raise RuntimeError("未安装 uiautomator2，请运行: pip install uiautomator2")

        try:
            self._driver = u2.connect(self.serial) if self.serial else u2.connect()
            info = self._driver.info
        except Exception as exc:
            log_error(logger, "E_ADB_DISCONNECT", "ADB 连接失败 (serial=%s): %s", self.serial or "默认设备", exc)
            raise
        self.screen_width = int(info.get("displayWidth", self.screen_width))
        self.screen_height = int(info.get("displayHeight", self.screen_height))
        self._enforce_landscape()

        # 校准有效游戏画布 (只在 connect() 做一次, 之后缓存; 重检走 revalidate_canvas())
        cb_cfg = self.cfg.get("device", {}).get("canvas_bounds", {})
        manual = cb_cfg.get("manual_override")
        if manual:
            x1, y1, x2, y2 = self._validate_manual_override(manual)
            self.canvas = CanvasBounds(
                int(x1 * self.screen_width),
                int(y1 * self.screen_height),
                int(x2 * self.screen_width),
                int(y2 * self.screen_height),
            )
            self._canvas_validated = True
        elif cb_cfg.get("auto_detect", True):
            frame = self.raw_screenshot()
            if frame is None:
                log_warning(logger, "E_ADB_DISCONNECT", "启动画布检测跳过: 截不到帧, 暂用整帧画布, 之后由 revalidate_canvas() 重检")
            elif _frame_is_near_black(frame):
                log_warning(logger, "E_ADB_DISCONNECT", "启动画布检测跳过: 当前帧近黑 (黑屏/锁屏?), 暂用整帧画布, 之后由 revalidate_canvas() 重检")
            else:
                h, w = frame.shape[:2]
                self.screen_width, self.screen_height = w, h
                self._enforce_landscape()
                self.canvas = detect_game_canvas(frame)
                self._canvas_validated = True
        else:
            self.canvas = CanvasBounds(0, 0, self.screen_width, self.screen_height)
            self._canvas_validated = True
        logger.info("ADB 已连接: 分辨率=%sx%s 画布=(%s,%s)-(%s,%s)", self.screen_width, self.screen_height,
                    self.canvas.x1, self.canvas.y1, self.canvas.x2, self.canvas.y2)
        return info

    @property
    def driver(self) -> Any:
        """返回已连接的 uiautomator2 driver, 未连接时返回 None。

        本属性不再自动连接 (旧行为会在对局中途触发 connect(), 连带重跑画布
        检测并产生副作用)。调用方必须先显式调用 connect(); 需要 driver 的
        方法在未连接时会直接抛错, 而不是悄悄重连。
        """
        return self._driver

    def _require_driver(self) -> Any:
        """取 driver, 未连接时明错 (替代旧的 driver 属性自动连接)。"""
        if self._driver is None:
            if self.dry_run:
                return None
            log_error(logger, "E_ADB_DISCONNECT", "AdbDeviceClient 未连接: 请先调用 connect(), driver 不再自动连接")
            raise RuntimeError("AdbDeviceClient 未连接: 请先调用 connect() 再截图/点击 (driver 属性不再自动连接)。")
        return self._driver

    def raw_screenshot(self) -> Optional[np.ndarray]:
        if self.dry_run:
            return np.zeros((self.screen_height, self.screen_width, 3), dtype=np.uint8)
        img = self._require_driver().screenshot(format="opencv")
        return img

    def crop_to_canvas(self, raw_frame: np.ndarray) -> np.ndarray:
        """按当前有效画布裁剪图像，使下游视觉层坐标与不同设备刘海解耦。

        帧尺寸变化时: 只在宽高比变化 (旋转/换分辨率) 时才重检画布
        (revalidate_canvas); 纯等比缩放 (如 scrcpy max_width=1200) 只做
        比例映射, 不反复重检、也不把缩放帧的画布当成全分辨率画布存下来。
        """
        h, w = raw_frame.shape[:2]
        if (w != self.screen_width or h != self.screen_height) and self._canvas_validated:
            old_aspect = self.screen_width / max(1, self.screen_height)
            new_aspect = w / max(1, h)
            if abs(new_aspect - old_aspect) > 0.01:
                # 宽高比变了 (旋转/换分辨率): 用现截的全分辨率帧重检, 不要拿
                # 流式帧 (可能是 scrcpy 下采样过的) 直接当全分辨率画布存下来,
                # 否则 canvas_px_to_screen_px 的点击映射会错半个尺度。
                # 重检失败 (截不到/近黑) 时保留旧画布, 只做比例映射。
                self.revalidate_canvas()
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
        """施加 ±[jitter_min_px, jitter_max_px] 随机抖动，且不超出目标可点范围。

        抖动幅度先按目标框尺寸收紧: 幅度不超过框宽/高一半 (扣掉 pad),
        小框上抖动自动趋近 0; pad=2 只在框宽/高 > 4px 时取, 否则取 0;
        最后夹取时若 lo > hi (框比 pad 还小) 则直接取框中心, 绝不让
        max(lo, min(hi, x)) 在 lo > hi 时把夹取结果反转。
        """
        mag_x = random.randint(self.jitter_min_px, self.jitter_max_px)
        mag_y = random.randint(self.jitter_min_px, self.jitter_max_px)
        dx = mag_x * random.choice((-1, 1))
        dy = mag_y * random.choice((-1, 1))

        tx = sx + dx
        ty = sy + dy
        if screen_bounds is not None:
            bx1, by1, bx2, by2 = screen_bounds
            bw, bh = bx2 - bx1, by2 - by1
            pad = 2 if (bw > 4 and bh > 4) else 0
            # 抖动幅度不超过框内可活动范围的一半, 避免抖出框外再靠夹取拉回。
            mag_x = min(mag_x, max(0, (bw - 2 * pad) // 2))
            mag_y = min(mag_y, max(0, (bh - 2 * pad) // 2))
            tx = sx + mag_x * (1 if dx >= 0 else -1)
            ty = sy + mag_y * (1 if dy >= 0 else -1)
            lo_x, hi_x = bx1 + pad, bx2 - pad
            lo_y, hi_y = by1 + pad, by2 - pad
            tx = (bx1 + bx2) // 2 if hi_x < lo_x else max(lo_x, min(hi_x, tx))
            ty = (by1 + by2) // 2 if hi_y < lo_y else max(lo_y, min(hi_y, ty))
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
            self._require_driver().click(tx, ty)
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
            cur = self._require_driver().app_current()
            return cur.get("package") == self.app_package
        except Exception as exc:
            log_warning(logger, "E_ADB_DISCONNECT", "读取前台应用失败, 无法确认游戏是否在前台: %s", exc)
            return False

    def bring_game_to_front(self) -> None:
        if self.dry_run:
            return
        self._require_driver().app_start(self.app_package, stop=False)

    def restart_game(self) -> None:
        if self.dry_run:
            return
        self._require_driver().app_stop(self.app_package)
        time.sleep(1.5)
        self._require_driver().app_start(self.app_package, stop=False)

    @staticmethod
    def list_adb_devices() -> list[str]:
        try:
            out = subprocess.check_output(["adb", "devices"], text=True, timeout=5)
        except Exception as exc:
            log_warning(logger, "E_ADB_DISCONNECT", "adb devices 执行失败 (adb 是否在 PATH?): %s", exc)
            return []
        devices = []
        for line in out.splitlines()[1:]:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] == "device":
                devices.append(parts[0])
        return devices
