"""强基座统一适配层 (engine_adapter，方案第 22-23 页)。

一期主力基线 (已核实):
- DouZeroAdapter: 兼容 kwai/DouZero 官方 LSTM 权重 (ADP / WP) 及 DouZero_Resnet 权重。

二期进阶候选 (待阶段五本机核实，接口已预留):
- PerfectDouAdapter: 通过 WSL2 / Docker 本地 HTTP/IPC 服务调用预编译 Linux .so。
- AlphaDouAdapter: 预留本地加载钩子，须在阶段五核实 GPL-3.0 许可与 Windows 推理稳定性。
"""
from __future__ import annotations

import json
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from game.card_rules import CardRules
from strategy.douzero_models import (
    HAS_TORCH,
    DouZeroResnetModel,
    FarmerLstmModel,
    LandlordLstmModel,
    encode_douzero_obs,
)

if HAS_TORCH:
    import torch


class BaseEngineAdapter(ABC):
    name: str = "base"

    @abstractmethod
    def is_ready(self, position: str) -> bool:
        """检查该角色权重是否已就绪。"""

    @abstractmethod
    def act(
        self,
        infoset: Dict[str, object],
        legal_actions: Sequence[Sequence[int]],
    ) -> Tuple[List[int], float]:
        """在合法动作列表内返回 (chosen_action_env, score)。"""


class DouZeroAdapter(BaseEngineAdapter):
    """一期主力基线: 支持 DouZero 官方 LSTM (.ckpt) 及 ResNet (.ckpt)。"""

    name = "douzero"

    def __init__(self, model_paths: Dict[str, str], device: str = "auto") -> None:
        self.model_paths = model_paths
        self.device_str = self._resolve_device(device)
        self.models: Dict[str, object] = {}
        self.load_errors: Dict[str, str] = {}
        self._load_all()

    @staticmethod
    def _resolve_device(device: str) -> str:
        if not HAS_TORCH:
            return "cpu"
        if device == "auto":
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        return device

    def _load_all(self) -> None:
        if not HAS_TORCH:
            for pos in ("landlord", "landlord_up", "landlord_down"):
                self.load_errors[pos] = "未安装 PyTorch (torch)"
            return

        for pos in ("landlord", "landlord_up", "landlord_down"):
            path_str = self.model_paths.get(pos, "")
            if not path_str:
                self.load_errors[pos] = "未配置权重路径"
                continue
            p = Path(path_str)
            if not p.exists():
                self.load_errors[pos] = f"权重文件不存在: {p}"
                continue
            try:
                model = self._build_model(pos, p.name)
                state = torch.load(str(p), map_location=self.device_str, weights_only=False)
                if isinstance(state, dict) and "model_state_dict" in state:
                    state = state["model_state_dict"]
                model.load_state_dict(state, strict=True)
                model.to(self.device_str)
                model.eval()
                self.models[pos] = model
            except Exception as exc:
                self.load_errors[pos] = f"加载失败: {exc}"

    @staticmethod
    def _build_model(position: str, filename: str):
        # 遵循 DouZero_For_HLDDZ_FullAuto 约定: 文件名含 "resnet" 自动切换 ResNet 骨架
        if "resnet" in filename.lower():
            x_dim = 373 if position == "landlord" else 484
            return DouZeroResnetModel(x_dim=x_dim)
        return LandlordLstmModel() if position == "landlord" else FarmerLstmModel()

    def is_ready(self, position: str) -> bool:
        return position in self.models

    def act(
        self,
        infoset: Dict[str, object],
        legal_actions: Sequence[Sequence[int]],
    ) -> Tuple[List[int], float]:
        position = str(infoset["player_position"])
        if position not in self.models:
            raise RuntimeError(f"DouZero 角色 '{position}' 未就绪: {self.load_errors.get(position, 'unknown')}")
        if not legal_actions:
            return [], 0.0
        if len(legal_actions) == 1:
            return list(legal_actions[0]), 0.0

        z_batch, x_batch = encode_douzero_obs(infoset, legal_actions)
        z_t = torch.from_numpy(z_batch).to(self.device_str)
        x_t = torch.from_numpy(x_batch).to(self.device_str)

        model = self.models[position]
        with torch.no_grad():
            out = model(z_t, x_t, return_value=True)
            values = out["values"].squeeze(-1).detach().cpu().numpy()

        best_idx = int(values.argmax())
        chosen = list(legal_actions[best_idx])
        if not CardRules.is_legal_move(chosen, legal_actions):
            raise RuntimeError(f"DouZero 输出非法动作: {chosen}")
        return chosen, float(values[best_idx])


class PerfectDouAdapter(BaseEngineAdapter):
    """二期候选 (待阶段五核实): 通过本地 HTTP/IPC 跨进程调用 WSL2/Docker 中的 PerfectDou 服务。"""

    name = "perfectdou"

    def __init__(self, ipc_endpoint: str, timeout_s: float = 0.45, enabled: bool = False) -> None:
        self.ipc_endpoint = ipc_endpoint
        self.timeout_s = timeout_s
        self.enabled = enabled

    def is_ready(self, position: str) -> bool:
        return self.enabled and bool(self.ipc_endpoint)

    def act(
        self,
        infoset: Dict[str, object],
        legal_actions: Sequence[Sequence[int]],
    ) -> Tuple[List[int], float]:
        if not self.enabled:
            raise RuntimeError("PerfectDou 处于未启用状态 (二期核实候选)")
        payload = json.dumps({"infoset": infoset, "legal_actions": [list(a) for a in legal_actions]}).encode("utf-8")
        req = urllib.request.Request(
            self.ipc_endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        chosen = [int(c) for c in data["action"]]
        if not CardRules.is_legal_move(chosen, legal_actions):
            raise RuntimeError(f"PerfectDou IPC 返回非法动作: {chosen}")
        return chosen, float(data.get("score", 0.0))


class AlphaDouAdapter(BaseEngineAdapter):
    """二期候选 (待阶段五核实 GPL-3.0 协议与 Windows 稳定性)。"""

    name = "alphadou"

    def __init__(self, weights_dir: str, enabled: bool = False) -> None:
        self.weights_dir = Path(weights_dir)
        self.enabled = enabled

    def is_ready(self, position: str) -> bool:
        return False

    def act(
        self,
        infoset: Dict[str, object],
        legal_actions: Sequence[Sequence[int]],
    ) -> Tuple[List[int], float]:
        raise NotImplementedError("AlphaDou 属于阶段五待核实候选，未通过本机稳定性与许可核查前不启用。")


def create_engine_adapter(engine_cfg: Dict[str, object]) -> BaseEngineAdapter:
    primary = str(engine_cfg.get("primary", "douzero")).lower()
    device = str(engine_cfg.get("device", "auto"))

    if primary == "douzero":
        dz_cfg = engine_cfg.get("douzero", {})
        paths = dz_cfg.get("model_paths", {}) if isinstance(dz_cfg, dict) else {}
        return DouZeroAdapter(model_paths=paths, device=device)
    if primary == "perfectdou":
        pd_cfg = engine_cfg.get("perfectdou", {}) if isinstance(engine_cfg.get("perfectdou"), dict) else {}
        return PerfectDouAdapter(
            ipc_endpoint=str(pd_cfg.get("ipc_endpoint", "")),
            timeout_s=float(pd_cfg.get("timeout_s", 0.45)),
            enabled=bool(pd_cfg.get("enabled", False)),
        )
    if primary == "alphadou":
        ad_cfg = engine_cfg.get("alphadou", {}) if isinstance(engine_cfg.get("alphadou"), dict) else {}
        return AlphaDouAdapter(
            weights_dir=str(ad_cfg.get("weights_dir", "models/alphadou")),
            enabled=bool(ad_cfg.get("enabled", False)),
        )
    raise ValueError(f"未知的基座引擎配置: {primary!r}")
