"""强基座统一适配层 (engine_adapter，方案第 22-23 页)。

一期主力基线 (已核实):
- DouZeroAdapter: 兼容 kwai/DouZero 官方 LSTM 权重 (ADP / WP) 及 DouZero_Resnet 权重。
  加载规则 (M9): 结构判定以 checkpoint 内 state_dict 的键名为准, 再辅以配置
  architectures 显式指定; 文件名含 "resnet" 不再作为判定依据。checkpoint 常见
  布局 (model_state_dict / state_dict / model / 裸 state_dict / 整模型对象)
  都会解包并在日志里写明用的是哪一种; 加载用 strict=False + 缺失/多余键报告,
  任何缺键都拒载 (随机初始化的参数绝不能静默进对局), 并用探针前向校验输出形状。
  ResNet 骨架未经真实 .ckpt 校验 (见 douzero_models.RESNET_SKELETON_UNVERIFIED)。
  无 torch / 无权重时 fail-fast: is_ready() 为 False, 路由走纯规则兜底。

二期进阶候选 (待阶段五本机核实，接口已预留):
- PerfectDouAdapter: 通过 WSL2 / Docker 本地 HTTP/IPC 服务调用预编译 Linux .so。
- AlphaDouAdapter: 预留本地加载钩子，须在阶段五核实 GPL-3.0 许可与 Windows 推理稳定性。
"""
from __future__ import annotations

import json
import os
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from game.card_rules import CardRules
from utils.logging_setup import get_logger, log_error, log_warning
from strategy.douzero_models import HAS_TORCH, encode_douzero_obs, encode_douzero_resnet_obs

# B1: 模型类做 guarded/lazy 导入。无 torch 时 douzero_models 会把三个名字定义为
# None 而不是抛 ImportError, 这里仍用 try/except 兜底, 保证本模块在任何情况下
# 都能 import, _load_all 里的 "torch 缺失" 分支真正可达。
try:
    from strategy.douzero_models import (
        RESNET_SKELETON_UNVERIFIED,
        DouZeroResnetModel,
        FarmerLstmModel,
        HlddzResnetModel,
        LandlordLstmModel,
    )
except ImportError:
    HAS_TORCH = False
    RESNET_SKELETON_UNVERIFIED = True
    DouZeroResnetModel = None  # type: ignore[assignment]
    FarmerLstmModel = None  # type: ignore[assignment]
    HlddzResnetModel = None   # type: ignore[assignment]
    LandlordLstmModel = None  # type: ignore[assignment]

if HAS_TORCH:
    import torch


logger = get_logger("strategy.engine_adapter")


def _is_trusted_local_path(p: Path) -> bool:
    """可信本地路径 = 解析后落在当前工作目录 (工程目录) 内。

    仅用于决定是否允许 torch.load(weights_only=False) 回退: pickle 反序列化
    有代码执行风险, 工程外的路径一律不回退。
    """
    try:
        resolved = p.resolve()
        cwd = Path.cwd().resolve()
        return resolved == cwd or cwd in resolved.parents
    except Exception:
        return False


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

    def __init__(
        self,
        model_paths: Dict[str, str],
        device: str = "auto",
        architectures: Optional[Dict[str, str]] = None,
    ) -> None:
        self.model_paths = model_paths
        self.device_str = self._resolve_device(device)
        # Windows/CPU 上 PyTorch 默认会按机器逻辑核数开线程。斗地主每次
        # 只对几十个候选动作做一次小批量前向，线程管理开销反而会造成
        # 0.5 秒超时和偶发数秒卡顿。固定为单线程可使单步延迟稳定，仍可
        # 通过环境变量覆盖，便于在不同硬件上复测。
        if HAS_TORCH and self.device_str.startswith("cpu"):
            try:
                n_threads = max(1, int(os.environ.get("HLDDZ_TORCH_THREADS", "1")))
            except ValueError:
                n_threads = 1
            self.cpu_threads = n_threads
            self.prepare_inference_thread()
        # architectures: 显式结构指定, 如 {"landlord": "resnet"}。配置入口见
        # engine.douzero.architectures (config/strategy.yaml 未填时为空, 此时
        # 完全由 checkpoint 键名推断, 推断不出就拒载, 绝不猜文件名)。
        self.architectures = {str(k): str(v).lower() for k, v in (architectures or {}).items()}
        self.models: Dict[str, object] = {}
        self.model_archs: Dict[str, str] = {}  # role -> 实际加载的网络结构
        self.load_errors: Dict[str, str] = {}
        self.load_reports: Dict[str, str] = {}  # role -> 解包布局/结构判定等成功信息
        self._load_all()

    def prepare_inference_thread(self) -> None:
        # Windows OpenMP 工作线程需要在执行推理的线程内初始化。
        if HAS_TORCH and self.device_str.startswith("cpu"):
            torch.set_num_threads(self.cpu_threads)

    @staticmethod
    def _resolve_device(device: str) -> str:
        if not HAS_TORCH:
            return "cpu"
        if device == "auto":
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        return device

    def _load_all(self) -> None:
        if not HAS_TORCH:
            # B1: 本分支在 douzero_models 把三个模型名定义为 None 后真正可达
            # (此前 import 期即 ImportError, 走不到这里)。torch 缺失不是崩溃
            # 理由: 记录每个角色的 "torch missing", is_ready() 全为 False,
            # 路由层走纯规则兜底, 程序照常启动。
            for pos in ("landlord", "landlord_up", "landlord_down"):
                self.load_errors[pos] = "torch missing: 未安装 PyTorch (torch)"
            log_warning(logger, "E_ENGINE_LOAD", "未安装 PyTorch, DouZero 全部角色不可用, 将走纯规则兜底")
            return

        for pos in ("landlord", "landlord_up", "landlord_down"):
            path_str = self.model_paths.get(pos, "")
            if not path_str:
                self.load_errors[pos] = "未配置权重路径"
                continue
            p = Path(path_str)
            if not p.exists():
                self.load_errors[pos] = f"权重文件不存在: {p}"
                log_warning(logger, "E_ENGINE_LOAD", "DouZero 权重文件不存在 role=%s path=%s, 该角色将走纯规则兜底", pos, p)
                continue
            try:
                self._load_one(pos, p)
            except Exception as exc:
                self.load_errors[pos] = f"加载失败: {exc}"
                log_error(logger, "E_ENGINE_LOAD", "DouZero 权重加载失败 role=%s path=%s: %s", pos, p, exc)

    def _load_one(self, pos: str, p: Path) -> None:
        """加载单个角色权重: 解包 -> 判定结构 -> 建模型 -> 校验加载 -> 探针前向。"""
        raw, layout = self._torch_load(p)
        unwrapped, layout = self._unwrap_checkpoint(raw, pos, layout)
        if HAS_TORCH and isinstance(unwrapped, torch.nn.Module):
            # 整模型对象: 权重已在对象内, 不再建模型/灌 state_dict。
            model = unwrapped
            arch = self._arch_of_module(model)
            if arch == "resnet_hlddz":
                logger.info("DouZero 权重为整模型对象且属上游真实 ResNet 结构 role=%s", pos)
            if arch == "resnet" and RESNET_SKELETON_UNVERIFIED:
                log_warning(
                    logger, "E_ENGINE_LOAD",
                    "整模型对象为 ResNet 结构 role=%s, 但 ResNet 骨架未经真实 .ckpt 校验; 探针前向通过才标记就绪",
                    pos,
                )
        else:
            arch = self._infer_architecture(pos, unwrapped, p.name)
            model = self._build_model(pos, arch)
            missing, unexpected = model.load_state_dict(unwrapped, strict=False)
            # M9: strict=False 只用于"看清差异", 不是"容忍缺失"。值网络一旦有参数
            # 保持随机初始化, 输出就是不可信的分数, 还不如纯规则; 因此任何缺键
            # 都拒载。多余键只告警 (常见于带优化器/多余头的 checkpoint)。
            if missing:
                raise RuntimeError(
                    f"state_dict 缺失 {len(missing)} 个键 (arch={arch}, layout={layout}): "
                    + ", ".join(sorted(missing)[:10])
                    + (" ..." if len(missing) > 10 else "")
                )
            if unexpected:
                log_warning(
                    logger, "E_ENGINE_LOAD",
                    "DouZero 权重有多余键 role=%s arch=%s layout=%s: %d 个 (已忽略): %s",
                    pos, arch, layout, len(unexpected), ", ".join(sorted(unexpected)[:10]),
                )
        model.to(self.device_str)
        model.eval()
        self._smoke_test(pos, model, arch)
        self.models[pos] = model
        self.model_archs[pos] = arch
        self.load_reports[pos] = f"arch={arch} layout={layout}"
        logger.info("DouZero 权重就绪 role=%s path=%s arch=%s layout=%s", pos, p, arch, layout)

    @staticmethod
    def _arch_of_module(model) -> str:
        """从整模型对象的子模块判定结构 (dense1 -> lstm, input_layer -> resnet)。"""
        if hasattr(model, "layer3") and hasattr(model, "conv1"):
            return "resnet_hlddz"
        if hasattr(model, "dense1"):
            return "lstm"
        if hasattr(model, "input_layer"):
            return "resnet"
        raise RuntimeError(
            f"整模型对象既无 dense1 也无 input_layer, 无法判定结构: {type(model).__name__}"
        )

    @staticmethod
    def _torch_load(p: Path):
        """torch.load: 优先 weights_only=True; 仅当其失败且路径在工程目录内
        (可信本地路径) 时才回退 weights_only=False, 并记一条告警。

        背景: .ckpt 若是裸 state_dict (纯张量), weights_only=True 即可; 若是
        整模型对象 pickle, 只有 weights_only=False 能读, 而任意 pickle 都有
        代码执行风险, 因此回退限定在工程目录内的本地文件, 工程外的路径直接拒载。
        """
        try:
            return torch.load(str(p), map_location="cpu", weights_only=True), "weights_only=True"
        except Exception as exc_first:
            trusted = _is_trusted_local_path(p)
            if not trusted:
                raise RuntimeError(
                    f"weights_only=True 加载失败且路径不在工程目录内, 拒绝以 weights_only=False 读取 (防 pickle 风险): {exc_first}"
                ) from exc_first
            log_warning(
                logger, "E_ENGINE_LOAD",
                "权重 %s 无法用 weights_only=True 读取 (%s), 路径在工程目录内视为可信, 回退 weights_only=False",
                p, exc_first,
            )
            return torch.load(str(p), map_location="cpu", weights_only=False), "weights_only=False(trusted local path)"

    @staticmethod
    def _unwrap_checkpoint(raw, pos: str, layout: str):
        """解包常见 checkpoint 布局, 并报告实际用的是哪一种。

        支持: {"model_state_dict": ...} / {"state_dict": ...} / {"model": ...} /
        裸 state_dict (值全为张量) / 整模型对象 (nn.Module, 直接使用)。
        官方 DouZero 的 Model 包装还会在键前加角色前缀 ("landlord." 或
        "models.landlord."), 一并剥离并在 layout 里写明。
        返回 (state_dict 或 nn.Module, layout 描述)。
        """
        if HAS_TORCH and isinstance(raw, torch.nn.Module):
            return raw, layout + "+full_model_object"
        if not isinstance(raw, dict):
            raise RuntimeError(f"无法识别的 checkpoint 内容类型: {type(raw).__name__} (期望 dict 或 nn.Module)")
        state = raw
        for key in ("model_state_dict", "state_dict", "model"):
            if key in raw and isinstance(raw[key], dict):
                state = raw[key]
                layout = layout + f"+{key}"
                break
        if not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
            raise RuntimeError(
                f"无法识别的 checkpoint 结构: 顶层键={sorted(raw.keys())[:10]}, "
                "期望裸 state_dict 或含 model_state_dict/state_dict/model 的 dict"
            )
        for prefix in (f"models.{pos}.", f"{pos}.", "model."):
            if all(k.startswith(prefix) for k in state):
                state = {k[len(prefix):]: v for k, v in state.items()}
                layout = layout + f"+strip_prefix:{prefix}"
                break
        return state, layout

    def _infer_architecture(self, pos: str, state, filename: str) -> str:
        """从 state_dict 键名判定结构; 文件名只作日志参考, 绝不单独决定结构。

        判定顺序: 配置 architectures 显式指定 > 键名特征 (dense1.* -> lstm,
        input_layer.*/block*.* -> resnet) > 无法判定则拒载并报错 (提示去配置
        architectures)。文件名含 "resnet" 时若键名无特征, 同样拒载, 因为
        仅凭文件名切换结构正是 M9 要修的隐患。
        """
        hint = self.architectures.get(pos)
        if hint in ("lstm", "resnet", "resnet_hlddz"):
            return hint
        if hint:
            raise RuntimeError(f"architectures 配置非法 role={pos}: {hint!r} (仅支持 lstm/resnet/resnet_hlddz)")
        keys = list(state.keys())
        # 上游 DouZero_For_HLDDZ_FullAuto 的真实 ResNet 权重: Conv1d 残差主干
        # (conv1/bn1/layer1-3) + linear1-4 头, 与本项目自定 resnet 骨架不同。
        if {"conv1.weight", "layer1.0.conv1.weight", "linear1.weight"}.issubset(keys):
            return "resnet_hlddz"
        if any(k.startswith("dense1.") for k in keys):
            return "lstm"
        if any(k.startswith(("input_layer.", "block1.", "block2.", "resblock", "res_block")) for k in keys):
            return "resnet"
        raise RuntimeError(
            f"无法从 state_dict 键名判定结构 role={pos} file={filename} "
            f"(示例键={sorted(keys)[:6]}), 请在 engine.douzero.architectures 中显式指定 "
            "lstm 或 resnet, 拒绝仅凭文件名猜测"
        )

    def _build_model(self, position: str, architecture: str):
        """按判定出的结构建模型。M9: 不再看文件名, 只认 architecture 参数。"""
        if not HAS_TORCH:
            raise RuntimeError("PyTorch 未安装, 无法构建 DouZero 模型")
        if architecture == "resnet_hlddz":
            return HlddzResnetModel()
        if architecture == "resnet":
            if RESNET_SKELETON_UNVERIFIED:
                log_warning(
                    logger, "E_ENGINE_LOAD",
                    "ResNet 骨架未经真实 .ckpt 校验 role=%s (参数名 input_layer/block1/block2/head "
                    "为本项目自定, 上游键名可能不同); 只有缺键为 0 且探针前向通过才会标记就绪",
                    position,
                )
            x_dim = 373 if position == "landlord" else 484
            return DouZeroResnetModel(x_dim=x_dim)
        if architecture == "lstm":
            return LandlordLstmModel() if position == "landlord" else FarmerLstmModel()
        raise ValueError(f"未知的 DouZero 结构: {architecture!r} (仅支持 lstm/resnet)")

    def _smoke_test(self, pos: str, model, arch: str) -> None:
        """加载后一次性探针前向: 校验输出形状 (1,1) 与有限性。

        全零输入只是形状/数值 sanity check, 不是棋力评估; 形状不对或出现
        NaN/Inf 说明结构与权重不匹配, 拒载。
        """
        if arch == "resnet_hlddz":
            z_t = torch.zeros((1, 40, 54), dtype=torch.float32).to(self.device_str)
            x_t = torch.zeros((1, 15), dtype=torch.float32).to(self.device_str)
        else:
            x_dim = 373 if pos == "landlord" else 484
            z_t = torch.zeros((1, 5, 162), dtype=torch.float32).to(self.device_str)
            x_t = torch.zeros((1, x_dim), dtype=torch.float32).to(self.device_str)
        with torch.no_grad():
            out = model(z_t, x_t, return_value=True)
        values = out["values"]
        if tuple(values.shape) != (1, 1) or not bool(torch.isfinite(values).all()):
            raise RuntimeError(
                f"探针前向校验失败 role={pos} arch={arch}: 输出 shape={tuple(values.shape)} "
                "(期望 (1, 1)) 或含非有限值, 结构与权重不匹配"
            )
        logger.debug("DouZero 权重探针前向通过 role=%s arch=%s value=%.4f", pos, arch, float(values[0, 0]))

    def is_ready(self, position: str) -> bool:
        return position in self.models

    def act(
        self,
        infoset: Dict[str, object],
        legal_actions: Sequence[Sequence[int]],
    ) -> Tuple[List[int], float]:
        ranked = self.rank_actions(infoset, legal_actions)
        return ranked[0] if ranked else ([], 0.0)

    def rank_actions(self, infoset, legal_actions):
        """One inference for all candidates. Scores are model values, not probabilities."""
        position = str(infoset["player_position"])
        if position not in self.models:
            raise RuntimeError(f"DouZero 角色 '{position}' 未就绪: {self.load_errors.get(position, 'unknown')}")
        if not legal_actions:
            return []
        if len(legal_actions) == 1:
            return [(list(legal_actions[0]), 0.0)]

        model = self.models[position]
        if self.model_archs.get(position) == "resnet_hlddz":
            z_batch, x_batch = encode_douzero_resnet_obs(infoset, legal_actions)
        else:
            # 只对本项目的 CPU LSTM 使用共享牌史。外部整模型保留原批次格式。
            share = self.device_str.startswith("cpu") and type(model) in (LandlordLstmModel, FarmerLstmModel)
            z_batch, x_batch = encode_douzero_obs(infoset, legal_actions, shared_history=share)
        z_t = torch.from_numpy(z_batch).to(self.device_str)
        x_t = torch.from_numpy(x_batch).to(self.device_str)

        with torch.inference_mode():
            out = model(z_t, x_t, return_value=True)
            values = out["values"].squeeze(-1).detach().cpu().numpy()

        if len(values) != len(legal_actions) or not bool(np.isfinite(values).all()):
            raise RuntimeError("DouZero 动作估值无效")
        return sorted(((list(m), float(v)) for m, v in zip(legal_actions, values)),
                      key=lambda pair: -pair[1])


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
        payload = json.dumps({"infoset": infoset, "legal_actions": [list(a) for a in legal_actions]}).encode("utf-8")  # 仅牌局状态, 不含任何密钥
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
        archs = dz_cfg.get("architectures", {}) if isinstance(dz_cfg, dict) else {}
        return DouZeroAdapter(model_paths=paths, device=device, architectures=archs)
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
