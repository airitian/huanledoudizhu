"""配置加载与硬红线校验。

严格校验:
1. mode 必须为 "classic" (方案写死经典洗牌模式，禁止不洗牌配置段)。
2. 禁止在配置文件中硬编码任何 API Key。
3. regions.yaml 中为 null 的 TBD 区域在 require() 时直接报错提示缺项，不用默认值猜。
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
    if "no_shuffle" in strategy_cfg or "no_shuffle" in str(strategy_cfg.get("bid_double", {})):
        raise ConfigError("配置中检测到禁止的 'no_shuffle' 配置段，请删除后重试。")

    # 校验 2: 禁止在配置文件中硬编码大模型密钥
    review_cfg = strategy_cfg.get("review", {})
    if "api_key" in review_cfg and review_cfg["api_key"]:
        raise ConfigError("严禁将 API Key 写入 strategy.yaml！请仅配置 api_key_env 并通过环境变量注入。")

    # 校验 3: 抖动参数合理性
    jitter = device_cfg.get("click", {}).get("jitter_px", [5, 12])
    delay = device_cfg.get("click", {}).get("delay_ms", [80, 180])
    if len(jitter) != 2 or jitter[0] < 1 or jitter[0] > jitter[1]:
        raise ConfigError(f"click.jitter_px 配置不合法: {jitter}")
    if len(delay) != 2 or delay[0] < 10 or delay[0] > delay[1]:
        raise ConfigError(f"click.delay_ms 配置不合法: {delay}")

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
