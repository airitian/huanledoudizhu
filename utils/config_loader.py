"""配置加载与硬红线校验。

严格校验:
1. mode 必须为 "classic" (方案写死经典洗牌模式，禁止不洗牌配置段)。
2. 禁止在配置文件中硬编码任何 API Key。
3. regions.yaml 中为 null 的 TBD 区域在 require() 时直接报错提示缺项，不用默认值猜。
4. canvas_bounds / reference_resolution / capture.backend / detector 名称 /
   timing 取值 / jitter 上限均做显式校验: 非法值直接报 E_CONFIG_INVALID
   (ConfigError), 绝不静默回退到另一个后端或识别器 (拼写错误必须炸出来)。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


class ConfigError(RuntimeError):
    """配置校验失败异常。"""


class MissingCalibrationError(ConfigError):
    """依赖了尚未在阶段一标定的 TBD ROI (配置值为 null)。"""


# capture.backend 允许值 (未知字符串必须报错, 不静默 auto 回退)
KNOWN_CAPTURE_BACKENDS = ("auto", "scrcpy", "minicap", "u2_screenshot")
# vision.detector 允许值 (拼写错误必须报错, 不静默回退 OpenCV)
KNOWN_DETECTORS = ("opencv", "yolo")
# binary_15 已删除 (审计 M19): 二值化后红/黑同点数模板形状相同, 误判;
# 唯一合法值 split_28。
KNOWN_OPENCV_MODES = ("split_28",)
# 抖动/延迟上限 (防误配把点击抖成大范围乱点; 超出即配置错误)
MAX_JITTER_PX = 50
MAX_CLICK_DELAY_MS = 1000
MAX_THINK_DELAY_MS = 2000


@dataclass
class RegionConfig:
    raw: Dict[str, Any]
    meta: Dict[str, Any]

    def get_optional(self, name: str) -> Any:
        return self.raw.get(name)

    def require(self, name: str) -> Any:
        if name not in self.raw:
            raise MissingCalibrationError(
                f"regions.yaml 缺少区域定义: '{name}'。请先运行 python -m vision.calibrate 完成标定。"
            )
        val = self.raw[name]
        if val is None:
            raise MissingCalibrationError(
                f"区域 '{name}' 当前为 null (阶段一 TBD 未标定项)。"
                f"严禁使用猜测默认值，请连机运行 python -m vision.calibrate --tbd {name} 补采后再启用该功能。"
            )
        return val

    def require_box(self, name: str) -> Tuple[float, float, float, float]:
        val = self.require(name)
        if not (isinstance(val, (list, tuple)) and len(val) == 4):
            raise ConfigError(f"区域 '{name}' 必须为 4 元归一化坐标 [x1, y1, x2, y2]，当前为: {val!r}")
        x1, y1, x2, y2 = [float(v) for v in val]
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            raise ConfigError(f"区域 '{name}' 坐标越界或倒置: {[x1, y1, x2, y2]}")
        return (x1, y1, x2, y2)

    def list_tbd(self) -> List[str]:
        return [k for k, v in self.raw.items() if v is None]


@dataclass
class AppConfig:
    device: Dict[str, Any]
    regions: RegionConfig
    strategy: Dict[str, Any]
    config_dir: Path


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"找不到配置文件: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"配置文件顶层必须为字典: {path}")
    return data


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_number_range(name: str, val: Any, *, lo: float, hi: Optional[float] = None) -> None:
    if not _is_number(val):
        raise ConfigError(f"配置项 {name} 必须为数字，当前为: {val!r}")
    if float(val) < lo or (hi is not None and float(val) > hi):
        bound = f">={lo}" + (f" 且 <={hi}" if hi is not None else "")
        raise ConfigError(f"配置项 {name} 取值越界 (要求 {bound})，当前为: {val!r}")


def _check_pair(name: str, val: Any, *, lo: float, hi: Optional[float] = None) -> None:
    """校验 [下限, 上限] 形式的二元区间 (如 jitter_px / delay_ms)。"""
    if not (isinstance(val, (list, tuple)) and len(val) == 2):
        raise ConfigError(f"配置项 {name} 必须为 [下限, 上限] 二元列表，当前为: {val!r}")
    _check_number_range(f"{name}[0]", val[0], lo=lo, hi=hi)
    _check_number_range(f"{name}[1]", val[1], lo=lo, hi=hi)
    if float(val[0]) > float(val[1]):
        raise ConfigError(f"配置项 {name} 下限大于上限: {val!r}")


def _contains_key(obj: Any, key: str) -> bool:
    """按字段名递归查找 key (精确键匹配, 不是子串匹配)。

    旧实现用 `"no_shuffle" in str(...)` 做检查, 会把注释/说明文字里的
    "不洗牌" 相关子串也误判, 且漏掉嵌套 dict 里真正的字段; 这里只认
    dict 的键名, 与值/注释无关。
    """
    if isinstance(obj, dict):
        if key in obj:
            return True
        return any(_contains_key(v, key) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_key(v, key) for v in obj)
    return False


def load_config(config_dir: str | Path = "config") -> AppConfig:
    cdir = Path(config_dir)
    device_cfg = _load_yaml(cdir / "device.yaml")
    regions_raw = _load_yaml(cdir / "regions.yaml")
    strategy_cfg = _load_yaml(cdir / "strategy.yaml")

    # 校验 1: 模式必须写死 classic
    mode = strategy_cfg.get("mode")
    if mode != "classic":
        raise ConfigError(
            f"策略模式必须锁定为 'classic' (经典洗牌模式)，当前配置为: {mode!r}。"
            "本方案已明确不为不洗牌模式重训或保留配置段。"
        )
    # 按字段名检查禁止的 no_shuffle 配置段 (精确键匹配, 见 _contains_key 说明)
    if _contains_key(strategy_cfg, "no_shuffle"):
        raise ConfigError("配置中检测到禁止的 'no_shuffle' 配置段，请删除后重试。")

    # 校验 2: 禁止在配置文件中硬编码大模型密钥
    review_cfg = strategy_cfg.get("review", {})
    if "api_key" in review_cfg and review_cfg["api_key"]:
        raise ConfigError("严禁将 API Key 写入 strategy.yaml！请仅配置 api_key_env 并通过环境变量注入。")

    # 校验 3: 抖动/延迟参数合理性 (含上限)
    click_cfg = device_cfg.get("click", {})
    jitter = click_cfg.get("jitter_px", [5, 12])
    delay = click_cfg.get("delay_ms", [80, 180])
    _check_pair("device.click.jitter_px", jitter, lo=1, hi=MAX_JITTER_PX)
    _check_pair("device.click.delay_ms", delay, lo=10, hi=MAX_CLICK_DELAY_MS)
    think = click_cfg.get("think_delay_ms", [180, 420])
    _check_pair("device.click.think_delay_ms", think, lo=0, hi=MAX_THINK_DELAY_MS)
    sess = click_cfg.get("session", {})
    if "max_games_per_burst" in sess:
        _check_pair("device.click.session.max_games_per_burst", sess["max_games_per_burst"], lo=1)
    if "rest_seconds_between_bursts" in sess:
        _check_pair("device.click.session.rest_seconds_between_bursts", sess["rest_seconds_between_bursts"], lo=0)

    # 校验 4: reference_resolution 必须为 2 个正数 [宽, 高]
    dev_section = device_cfg.get("device", {})
    ref_res = dev_section.get("reference_resolution")
    if not (isinstance(ref_res, (list, tuple)) and len(ref_res) == 2
            and all(_is_number(v) and float(v) > 0 for v in ref_res)):
        raise ConfigError(
            f"device.reference_resolution 必须为 [宽, 高] 两个正数，当前为: {ref_res!r}"
        )

    # 校验 5: canvas_bounds (auto_detect 为 bool; manual_override 为 null 或
    # 归一化 [x1, y1, x2, y2], x1<x2, y1<y2 且都在 [0, 1] 内)
    canvas = dev_section.get("canvas_bounds", {})
    if not isinstance(canvas, dict):
        raise ConfigError(f"device.canvas_bounds 必须为字典，当前为: {canvas!r}")
    if "auto_detect" in canvas and not isinstance(canvas["auto_detect"], bool):
        raise ConfigError(f"device.canvas_bounds.auto_detect 必须为布尔值，当前为: {canvas['auto_detect']!r}")
    manual = canvas.get("manual_override")
    if manual is not None:
        if not (isinstance(manual, (list, tuple)) and len(manual) == 4
                and all(_is_number(v) for v in manual)):
            raise ConfigError(f"device.canvas_bounds.manual_override 必须为 4 元归一化坐标或 null，当前为: {manual!r}")
        x1, y1, x2, y2 = [float(v) for v in manual]
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            raise ConfigError(f"device.canvas_bounds.manual_override 坐标越界或倒置: {[x1, y1, x2, y2]}")

    # 校验 6: capture.backend 必须是已知值 (未知字符串报错, 不静默回退)
    capture_cfg = device_cfg.get("capture", {})
    backend = str(capture_cfg.get("backend", "auto")).lower()
    if backend not in KNOWN_CAPTURE_BACKENDS:
        raise ConfigError(
            f"device.capture.backend 未知: {backend!r}，允许值: {list(KNOWN_CAPTURE_BACKENDS)}。"
            "请修正拼写，系统不会静默回退到 auto。"
        )
    for k in ("max_frame_ms", "target_frame_ms"):
        if k in capture_cfg:
            _check_number_range(f"device.capture.{k}", capture_cfg[k], lo=0)
    if "max_frame_ms" in capture_cfg and float(capture_cfg["max_frame_ms"]) <= 0:
        raise ConfigError("device.capture.max_frame_ms 必须 > 0")

    # 校验 7: vision.detector 必须是已知识别器 (拼写错误报错, 不静默回退 OpenCV)
    vis_cfg = strategy_cfg.get("vision", {})
    detector = str(vis_cfg.get("detector", "opencv")).lower()
    if detector not in KNOWN_DETECTORS:
        raise ConfigError(
            f"strategy.vision.detector 未知: {detector!r}，允许值: {list(KNOWN_DETECTORS)}。"
            "请修正拼写，系统不会静默回退到 opencv。"
        )
    if "opencv_mode" in vis_cfg and str(vis_cfg["opencv_mode"]) not in KNOWN_OPENCV_MODES:
        raise ConfigError(
            f"strategy.vision.opencv_mode 未知: {vis_cfg['opencv_mode']!r}，允许值: {list(KNOWN_OPENCV_MODES)}。"
        )

    # 校验 8: timing 取值 (非负; 超时类必须 > 0)
    timing = strategy_cfg.get("timing", {})
    timeout_keys = {
        "turn_hard_limit_s", "turn_target_s", "engine_timeout_s", "bid_timeout_s",
        "unhost_target_s", "watchdog_stuck_s",
    }
    if isinstance(timing, dict):
        for k, v in timing.items():
            if not _is_number(v):
                raise ConfigError(f"strategy.timing.{k} 必须为数字，当前为: {v!r}")
            if k in timeout_keys:
                if float(v) <= 0:
                    raise ConfigError(f"strategy.timing.{k} 为超时值，必须 > 0，当前为: {v!r}")
            elif float(v) < 0:
                raise ConfigError(f"strategy.timing.{k} 必须 >= 0，当前为: {v!r}")

    # 校验 9: execution.selected_offset_factor (选牌上浮阈值缩放因子, 默认 1.0)
    exec_cfg = strategy_cfg.get("execution", {})
    if "selected_offset_factor" in exec_cfg:
        _check_number_range("strategy.execution.selected_offset_factor",
                             exec_cfg["selected_offset_factor"], lo=0.01, hi=10.0)
    if "max_select_corrections" in exec_cfg:
        _check_number_range("strategy.execution.max_select_corrections",
                             exec_cfg["max_select_corrections"], lo=0, hi=10)

    # 校验 10: recovery 节 (若存在): restart_after_s > 0, 次数类 >= 1
    rec_cfg = strategy_cfg.get("recovery", {})
    if isinstance(rec_cfg, dict):
        if "restart_after_s" in rec_cfg:
            _check_number_range("strategy.recovery.restart_after_s", rec_cfg["restart_after_s"], lo=0)
            if float(rec_cfg["restart_after_s"]) <= 0:
                raise ConfigError("strategy.recovery.restart_after_s 必须 > 0")
        for k in ("max_back_probes", "hosted_max_attempts"):
            if k in rec_cfg:
                _check_number_range(f"strategy.recovery.{k}", rec_cfg[k], lo=1)
        if "hosted_snapshot_throttle_s" in rec_cfg:
            _check_number_range("strategy.recovery.hosted_snapshot_throttle_s",
                                rec_cfg["hosted_snapshot_throttle_s"], lo=0)

    regions = RegionConfig(
        raw=regions_raw.get("regions", {}),
        meta=regions_raw.get("meta", {}),
    )
    return AppConfig(
        device=device_cfg,
        regions=regions,
        strategy=strategy_cfg,
        config_dir=cdir,
    )
