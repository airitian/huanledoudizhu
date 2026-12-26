"""经典场 EV 叫牌/抢地主与局前加倍/明牌决策模块 (方案第 21-22 页)。

设计要点 (M7/M12, 审计后):
1. 仅适用于 classic (经典洗牌模式)，经典 EV 阈值由 config/strategy.yaml 的 bid_double 提供。
   - 无人叫过且评分 > 0.00 时叫地主 (2026-12-24 二万组独立验证)。
     缺少配置时记 E_CONFIG_INVALID 错误日志并回退到已验证默认值
     0.00/0.40/0.50, 不再静默使用旧的 0.20 首叫门槛。
   - 有人叫过 >= 0.40 抢地主 (等于 0.40 即抢)
   - 自己叫过被抢 > 0.50 再抢 (等于 0.50 不再抢)
   - 明牌阈值 1.50 (仅地主)
2. net 分数未标定前一律不用: decide_bid/decide_double 只用经典 EV 决策。
   DouZero_For_HLDDZ_FullAuto 的 bid_weights.pkl / landlord_weights.pkl /
   farmer_weights.pkl 若存在, 仅加载后做探针校验与 DEBUG 记录, 其原始分
   绝不直接与经典阈值 (叫抢门槛、0.35/0.85/0.30/0.80 加倍、
   1.50 明牌) 比较 —— 两者量纲不同, 直接比较是错的。
   标定钩子: 只有当调用方以代码传入标定映射 net_calibration (把 net 原始
   分映射到经典 EV 量纲) 且映射与 net 专属阈值通过 load 时校验
   (探针输出有限且在合理范围内), net_calibrated 才会为 True, 此时 net 分
   经映射后用 net_thresholds 里单独的阈值决策。标定映射无法写进 yaml
   (yaml 表达不了函数), 须由 main.py 或评估脚本在构造时传入。
3. 明牌执行约定 (M12): DoubleDecision.mingpai=True 时 mingpai_action="mingpai"。
   main.py 在 DOUBLING 阶段必须先点 "mingpai" 按钮, 再点加倍/超级加倍/不加倍
   按钮 (两按钮同屏共存, 明牌点击不关闭加倍面板; 该顺序按当前游戏 UI 理解
   编写, main.py 侧首次实测时复核)。本模块只负责决策信号, 不直接点按钮。
4. 超时 (M6): bid_timeout_s (默认 0.2s, 与 timing.bid_timeout_s 同值;
   main.py 应把 timing 节的 bid_timeout_s 合并进本模块 cfg 再构造, 否则
   用默认值) 是 net 推理的时间盒: 推理前后都查 elapsed, 超时即弃用 net 分
   回落经典 EV。经典 EV 本身是纯算术 (<1ms), 不受此限。
"""
from __future__ import annotations

import inspect
import math
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from game.card_rules import ranks_to_env, is_valid_card_multiset
from strategy.douzero_models import HAS_TORCH, cards2array
from utils.logging_setup import get_logger, log_error, log_warning

logger = get_logger("strategy.bid_double")


BID_BUTTONS = {"call", "no_call", "rob", "no_rob"}


def opening_bid(evaluator, hand, buttons, already_called=False):
    keys = set(buttons)
    if keys not in ({"call", "no_call"}, {"rob", "no_rob"}):
        return None
    if len(hand) != 17 or not is_valid_card_multiset(hand):
        return None
    if any(b.confidence < .80 for b in buttons.values()):
        return None
    if [ranks_to_env([c])[0] for c in hand] != sorted(ranks_to_env(hand), reverse=True):
        return None
    return evaluator.decide_bid(hand, someone_called="rob" in keys, i_already_called=already_called)


class BidRound:
    """Only commit a stage once the matching button has actually been tapped."""
    def __init__(self):
        self.hand = ()
        self.actions = {}

    def propose(self, evaluator, hand, buttons):
        stage = "rob" if "rob" in buttons else "call"
        same = self.hand == tuple(hand)
        if same and stage in self.actions:
            return None
        return opening_bid(evaluator, hand, buttons, same and self.actions.get("call") == "call")

    def commit(self, hand, action):
        if self.hand != tuple(hand):
            self.actions.clear()
            self.hand = tuple(hand)
        self.actions[action.removeprefix("no_")] = action

if HAS_TORCH:
    import torch
    from torch import nn

# M7: net 未标定警告每个进程只打一次 (构造多个 evaluator 时不刷屏)。
_NET_UNCALIBRATED_WARNED = False
# 标定映射校验用探针 (net 原始分的合理输入范围) 与标定后分数的合理范围。
_NET_CALIBRATION_PROBES = (-5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0)
_NET_CALIBRATED_RANGE = (-2.0, 5.0)
_NET_THRESHOLD_KEYS = (
    "call_threshold", "rob_threshold", "rerob_threshold", "mingpai_threshold",
    "landlord_double_ev", "landlord_super_double_ev",
    "farmer_double_ev", "farmer_super_double_ev",
)


@dataclass
class BidDecision:
    action: str          # "call" | "no_call" | "rob" | "no_rob"
    score: float
    ev: float
    source: str          # "classic_ev" | "bid_weights_calibrated"
    reason: str


@dataclass
class DoubleDecision:
    action: str          # "no_double" | "double" | "super_double"
    mingpai: bool
    ev: float            # 原始经典 EV (未加任何修正, 农民队友加倍的 +0.08 不在这里)
    source: str          # "classic_ev" | "<role>_pre_weights_calibrated"
    reason: str
    adjusted_score: float = 0.0   # 实际与阈值比较的分数: 地主等于 ev, 农民队友已加倍时为 ev+0.08
    mingpai_action: str = ""      # "mingpai" | "": main.py 在 DOUBLING 阶段先点此按钮再点加倍按钮

    def __post_init__(self) -> None:
        if self.mingpai and not self.mingpai_action:
            self.mingpai_action = "mingpai"


def estimate_hand_turns(hand_env: Sequence[int]) -> int:
    """估算清空该手牌大致需要的最小手数 (越少越强)。"""
    rem = Counter(hand_env)
    turns = 0

    # 王炸算 1 手强控
    if rem[20] >= 1 and rem[30] >= 1:
        rem[20] -= 1
        rem[30] -= 1
        turns += 1

    # 炸弹算 1 手
    for r in list(rem.keys()):
        if rem[r] == 4:
            rem[r] = 0
            turns += 1

    # 提取 5 张及以上单顺
    while True:
        avail = sorted(r for r, c in rem.items() if c >= 1 and r < 17)
        best_run: list[int] = []
        cur: list[int] = []
        for r in avail:
            if not cur or r == cur[-1] + 1:
                cur.append(r)
            else:
                if len(cur) > len(best_run):
                    best_run = list(cur)
                cur = [r]
        if len(cur) > len(best_run):
            best_run = list(cur)
        if len(best_run) >= 5:
            for r in best_run:
                rem[r] -= 1
            turns += 1
        else:
            break

    # 统计三张、对子、单张 (三张可带一张单或一对，抵消 1 手散牌)
    triples = [r for r, c in rem.items() if c == 3]
    pairs = [r for r, c in rem.items() if c == 2]
    singles = [r for r, c in rem.items() if c == 1]

    attachable = len(triples)
    turns += len(triples)
    # 优先抵消小单张，其次小对子
    small_singles = [r for r in singles if r <= 12]
    used_s = min(attachable, len(small_singles))
    attachable -= used_s
    rem_singles = len(singles) - used_s

    small_pairs = [r for r in pairs if r <= 11]
    used_p = min(attachable, len(small_pairs))
    rem_pairs = len(pairs) - used_p

    turns += rem_pairs + rem_singles
    return max(1, turns)


def compute_classic_hand_ev(hand_env: Sequence[int]) -> float:
    """经典洗牌模式独立 EV 评分 (启发式加权和，叫抢阈值由 BidDoubleEvaluator 读取)。

    取值范围 (M7 修正): 旧文档称 [-1.0, +2.0] 是错的。本分是无界加权和
    (王炸 +0.72、每炸 +0.48、手数项 (7.5-turns)*0.085 等), 实测弱牌约 -0.48,
    王炸+三炸 17 张约 2.38、20 张约 2.67, 不存在理论上下界, 因此不再宣称
    固定范围; 阈值只在实测分布内有意义。
    """
    counts = Counter(hand_env)
    has_rocket = counts[20] >= 1 and counts[30] >= 1
    bombs = sum(1 for r, c in counts.items() if c == 4)
    num_bj = counts[30]
    num_sj = counts[20]
    num_2 = counts[17]
    num_a = counts[14]
    num_k = counts[13]

    # 大牌控制分
    score = -0.38  # 基准偏移 (普通无大牌 17 张手牌应落在 0 以下)
    if has_rocket:
        score += 0.72
    else:
        score += 0.34 * num_bj + 0.22 * num_sj

    score += 0.48 * bombs
    score += 0.19 * num_2
    score += 0.09 * num_a
    score += 0.04 * num_k

    # 三张与成串增益
    triples = sum(1 for r, c in counts.items() if c == 3)
    score += 0.06 * triples

    # 预计手数惩罚/奖励 (17 张标准手数约 7.5 手)
    turns = estimate_hand_turns(hand_env)
    score += (7.5 - turns) * 0.085

    # 小散单张惩罚 (3..10 孤张越多越难出清)
    low_singles = sum(1 for r, c in counts.items() if c == 1 and r <= 10)
    score -= low_singles * 0.045

    return round(float(score), 4)


if HAS_TORCH:
    class BidNet(nn.Module):
        """叫牌网骨架: 单输入 54 维 cards2array -> 标量分。

        结构说明: DouZero_For_HLDDZ_FullAuto 的 bid_weights.pkl 是单输入
        (54 维手牌向量) 标量输出的小网络; 本骨架按此接口推定为
        Linear(54->128) -> ReLU -> Linear(128->128) -> ReLU -> Linear(128->1)。
        未经真实 .pkl 校验: 只有当 .pkl 解包为 state_dict 且键与本骨架完全
        匹配 (strict=True) 才加载; 键不匹配 / 2-arg DouZero 式 forward /
        其它类型一律记明原因并回落经典 EV。
        """

        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(54, 128)
            self.fc2 = nn.Linear(128, 128)
            self.fc3 = nn.Linear(128, 1)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            x = torch.relu(self.fc1(x))
            x = torch.relu(self.fc2(x))
            return self.fc3(x)

    class PreDoubleNet(nn.Module):
        """局前加倍网骨架: 与 BidNet 同构 (54 维单输入 -> 标量分), 名称区分用途。

        landlord_weights.pkl / farmer_weights.pkl 同样按单输入标量输出处理;
        校验与回落规则与 BidNet 相同 (见 BidNet 文档)。
        """

        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(54, 128)
            self.fc2 = nn.Linear(128, 128)
            self.fc3 = nn.Linear(128, 1)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            x = torch.relu(self.fc1(x))
            x = torch.relu(self.fc2(x))
            return self.fc3(x)
else:
    # 无 torch 时名字仍存在 (为 None), 供 _try_load_pickle_net 明确判断。
    BidNet = None  # type: ignore[assignment]
    PreDoubleNet = None  # type: ignore[assignment]


def _is_trusted_local_path(p: Path) -> bool:
    """可信本地路径 = 解析后落在当前工作目录 (工程目录) 内。

    仅用于决定是否允许 torch.load(weights_only=False) 回退; 与
    engine_adapter._is_trusted_local_path 同规则, 此处独立实现以避免
    bid_double 与 engine_adapter 互相 import。
    """
    try:
        resolved = p.resolve()
        cwd = Path.cwd().resolve()
        return resolved == cwd or cwd in resolved.parents
    except Exception:
        return False


class BidDoubleEvaluator:
    """叫牌/加倍评估器。默认只用经典 EV; net 分须标定后才参与决策 (见模块文档)。

    构造参数:
        cfg: bid_double 节 (阈值 + 三个权重路径 + 可选 bid_timeout_s)。
            bid_timeout_s 正常在 timing 节, main.py 应把 timing.bid_timeout_s
            合并进本 cfg 再构造; 未合并时用默认 0.2s。
        net_calibration: 可选, 把 net 原始分映射到经典 EV 量纲的可调用对象
            f(raw_score) -> ev_like_score。仅当它与 net_thresholds 同时提供
            且通过校验时, net_calibrated 才为 True。
        net_thresholds: 可选, net 标定后专用的阈值 dict, 键与经典阈值同名
            (call/rob/rerob/mingpai/landlord_double_ev/...), 但取值须针对
            标定后分数单独测定, 绝不能直接抄经典阈值。
    """

    def __init__(
        self,
        cfg: Dict[str, object],
        net_calibration: Optional[Callable[[float], float]] = None,
        net_thresholds: Optional[Dict[str, float]] = None,
    ) -> None:
        # Validated defaults (call 0.00 / rob 0.40 / rerob 0.50). A
        # missing key is a config error: log it loudly instead of
        # silently falling back to the pre-validation 0.20 call gate.
        defaults = {
            "call_threshold": 0.00, "rob_threshold": 0.40,
            "rerob_threshold": 0.50, "mingpai_threshold": 1.50,
            "landlord_double_ev": 0.35, "landlord_super_double_ev": 0.85,
            "farmer_double_ev": 0.30, "farmer_super_double_ev": 0.80,
        }
        missing = [k for k in defaults if cfg.get(k) is None]
        if missing:
            log_error(
                logger, "E_CONFIG_INVALID",
                "bid_double 配置缺失 %s, 使用已验证默认值 %s; 请检查 config/strategy.yaml",
                missing, {k: defaults[k] for k in missing},
            )
        values = {k: float(cfg[k]) if cfg.get(k) is not None else v
                  for k, v in defaults.items()}
        self.call_th = values["call_threshold"]
        self.rob_th = values["rob_threshold"]
        self.rerob_th = values["rerob_threshold"]
        self.mingpai_th = values["mingpai_threshold"]
        self.ld_double_ev = values["landlord_double_ev"]
        self.ld_super_ev = values["landlord_super_double_ev"]
        self.fm_double_ev = values["farmer_double_ev"]
        self.fm_super_ev = values["farmer_super_double_ev"]

        self.bid_timeout_s = float(cfg.get("bid_timeout_s", 0.2))

        # M7: 标定状态。默认 False; 只有映射 + 阈值同时提供且通过校验才为 True。
        self.net_calibrated: bool = False
        self._net_calibration: Optional[Callable[[float], float]] = None
        self._net_thresholds: Optional[Dict[str, float]] = None
        declared = bool(cfg.get("net_calibrated", False))
        if net_calibration is not None or declared:
            if net_calibration is None or not callable(net_calibration):
                log_error(
                    logger, "E_ENGINE_LOAD",
                    "net_calibrated 已声明但未提供可调用的标定映射 net_calibration, 视为未标定, 一律走经典 EV",
                )
            elif net_thresholds is None:
                log_error(
                    logger, "E_ENGINE_LOAD",
                    "已提供标定映射但未提供 net_thresholds, 视为未标定, 一律走经典 EV",
                )
            else:
                ok, why = self._validate_calibration(net_calibration, net_thresholds)
                if ok:
                    self.net_calibrated = True
                    self._net_calibration = net_calibration
                    self._net_thresholds = {k: float(v) for k, v in net_thresholds.items()}
                    logger.info("net 标定已启用: 映射与阈值均通过校验, net 分经映射后用 net 专属阈值决策")
                else:
                    log_error(
                        logger, "E_ENGINE_LOAD",
                        "net 标定校验失败 (%s), 视为未标定, 一律走经典 EV", why,
                    )

        self.net_status: Dict[str, str] = {}  # kind -> 加载结果/回落原因, 供诊断
        self._bid_net = self._try_load_pickle_net(cfg.get("bid_weights_path"), "bid")
        self._ld_net = self._try_load_pickle_net(cfg.get("landlord_pre_weights_path"), "landlord_pre")
        self._fm_net = self._try_load_pickle_net(cfg.get("farmer_pre_weights_path"), "farmer_pre")

        global _NET_UNCALIBRATED_WARNED
        if not self.net_calibrated and not _NET_UNCALIBRATED_WARNED:
            _NET_UNCALIBRATED_WARNED = True
            logger.warning(
                "net 分数未标定 (net_calibrated=false): 叫牌/加倍一律使用经典 EV, "
                "net 原始分只记录不参与决策; 标定前不得把 net 分与经典阈值比较"
            )
        logger.info(
            "BidDoubleEvaluator 就绪: 经典阈值 call=%.2f rob=%.2f rerob=%.2f mingpai=%.2f "
            "ld_double=%.2f ld_super=%.2f fm_double=%.2f fm_super=%.2f bid_timeout=%.2fs "
            "net_calibrated=%s net_status=%s",
            self.call_th, self.rob_th, self.rerob_th, self.mingpai_th,
            self.ld_double_ev, self.ld_super_ev, self.fm_double_ev, self.fm_super_ev,
            self.bid_timeout_s, self.net_calibrated, self.net_status,
        )

    # ------------------------------------------------------------------
    # 标定校验
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_calibration(
        mapping: Callable[[float], float],
        thresholds: Dict[str, float],
    ) -> tuple:
        """校验标定映射与 net 专属阈值, 返回 (ok, 原因)。

        映射: 在探针值上求值, 须有限且落在合理范围 (-2.0, 5.0) 内
        (经典 EV 实测约 -0.5..2.7, 标定后分数不应离谱)。
        阈值: 8 个键齐全、有限、在合理范围内, 且叫抢/加倍顺序单调合理。
        任一失败都导致 net_calibrated=False, 绝不带病启用。
        """
        lo, hi = _NET_CALIBRATED_RANGE
        for v in _NET_CALIBRATION_PROBES:
            try:
                out = float(mapping(v))
            except Exception as exc:  # noqa: BLE001 - 映射是外部传入的可调用对象
                return False, f"标定映射在探针 {v} 上抛错: {exc}"
            if not math.isfinite(out) or not (lo <= out <= hi):
                return False, f"标定映射输出 {out} (探针 {v}) 超出合理范围 [{lo}, {hi}]"
        for key in _NET_THRESHOLD_KEYS:
            if key not in thresholds:
                return False, f"net_thresholds 缺少 {key}"
            try:
                tv = float(thresholds[key])
            except (TypeError, ValueError):
                return False, f"net_thresholds[{key}] 不是数值: {thresholds[key]!r}"
            if not math.isfinite(tv) or not (lo <= tv <= hi):
                return False, f"net_thresholds[{key}]={tv} 超出合理范围 [{lo}, {hi}]"
        th = {k: float(thresholds[k]) for k in _NET_THRESHOLD_KEYS}
        if not (th["call_threshold"] < th["rob_threshold"] <= th["rerob_threshold"]):
            return False, "net 叫抢阈值顺序异常 (须 call < rob <= rerob)"
        if not (th["landlord_double_ev"] < th["landlord_super_double_ev"]):
            return False, "net 地主加倍阈值顺序异常 (须 double < super)"
        if not (th["farmer_double_ev"] < th["farmer_super_double_ev"]):
            return False, "net 农民加倍阈值顺序异常 (须 double < super)"
        return True, ""

    # ------------------------------------------------------------------
    # .pkl 加载 (M8)
    # ------------------------------------------------------------------
    @staticmethod
    def _torch_load_pickle(p: Path, kind: str):
        """优先 weights_only=True; 仅当其失败且路径在工程目录内 (可信本地
        路径) 时才回退 weights_only=False 并记告警, 其余情况直接抛错。"""
        try:
            return torch.load(str(p), map_location="cpu", weights_only=True)
        except Exception as exc_first:
            if not _is_trusted_local_path(p):
                raise RuntimeError(
                    f"weights_only=True 加载失败且路径不在工程目录内, 拒绝以 "
                    f"weights_only=False 读取 (防 pickle 风险): {exc_first}"
                ) from exc_first
            log_warning(
                logger, "E_ENGINE_LOAD",
                "叫牌/加倍网 %s 无法用 weights_only=True 读取 (%s), 路径在工程目录内视为可信, 回退 weights_only=False",
                kind, exc_first,
            )
            return torch.load(str(p), map_location="cpu", weights_only=False)

    @staticmethod
    def _unwrap_pickle_net(obj, kind: str):
        """把 .pkl 内容分类为 state_dict 或拒载原因。

        返回 (state_dict 或 None, 布局描述/拒载原因)。M8 要求: 2-arg
        DouZero 式 net (forward(z, x)) 与裸 state_dict 都不得静默返回 None,
        必须记明 exact 原因。
        """
        if isinstance(obj, dict):
            if obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
                return obj, "plain_state_dict"
            for key in ("state_dict", "model_state_dict", "model"):
                inner = obj.get(key)
                if isinstance(inner, dict) and inner and all(
                    isinstance(v, torch.Tensor) for v in inner.values()
                ):
                    return inner, f"wrapped:{key}"
            return None, (
                f"dict 内容无法识别为 state_dict (顶层键={sorted(obj.keys())[:8]}, "
                "期望裸 state_dict 或含 state_dict/model_state_dict/model 的 dict)"
            )
        if isinstance(obj, torch.nn.Module):
            # 区分单输入叫牌网与 DouZero 式双输入 (z, x) 模型。
            try:
                sig = inspect.signature(obj.forward)
            except (TypeError, ValueError):
                return None, f"整模型对象 {type(obj).__name__} 无法检查 forward 签名"
            required_positional = [
                prm for prm in sig.parameters.values()
                if prm.kind in (prm.POSITIONAL_ONLY, prm.POSITIONAL_OR_KEYWORD)
                and prm.default is prm.empty
            ]
            if len(required_positional) >= 2:
                return None, (
                    f"2-arg DouZero-style net (forward 需 {len(required_positional)} 个位置参数, "
                    "如 forward(z, x)), 不能作为单输入叫牌/加倍网使用"
                )
            if len(required_positional) == 1:
                return obj.state_dict(), f"full_module_object:{type(obj).__name__}"
            return None, f"整模型对象 {type(obj).__name__} 的 forward 不接受位置参数, 无法使用"
        return None, f"内容类型 {type(obj).__name__} 无法识别为 state_dict 或 nn.Module"

    @staticmethod
    def _probe_net(net, kind: str) -> Optional[float]:
        """加载后一次性探针前向: 全零与一手示例牌各跑一次, 校验输出为标量、
        有限、且在合理范围 [-10, 10] 内。返回探针输出值, 失败返回 None。"""
        try:
            with torch.no_grad():
                for vec in (np.zeros(54, dtype=np.float32),
                            cards2array([20, 30, 17, 17, 14, 7, 7, 7, 7, 3, 3, 3, 3])):
                    out = net(torch.from_numpy(vec).unsqueeze(0))
                    val = float(out.reshape(-1)[0].item())
                    if not math.isfinite(val) or abs(val) > 10.0:
                        logger.debug("叫牌/加倍网 %s 探针输出异常: %s", kind, val)
                        return None
            return val
        except Exception as exc:  # noqa: BLE001 - 探针失败即拒载, 原因记日志
            logger.debug("叫牌/加倍网 %s 探针前向失败: %s", kind, exc)
            return None

    def _try_load_pickle_net(self, path_obj: object, kind: str):
        """加载一个 .pkl 叫牌/加倍网, 返回 eval 模式的 net; 失败返回 None。

        kind: "bid" | "landlord_pre" | "farmer_pre" (仅用于日志与 net_status)。
        每个失败分支都会记明原因 (缺 torch / 未配置 / 文件不存在 / torch.load
        失败 / 内容无法识别 / 2-arg net / 键不匹配 / 探针异常), 绝不静默 None。
        """
        if not HAS_TORCH:
            self.net_status[kind] = "classic_ev: torch 缺失"
            logger.info("叫牌/加倍网 %s 未加载: torch 缺失, 走经典 EV", kind)
            return None
        if not path_obj:
            self.net_status[kind] = "classic_ev: 未配置权重路径"
            logger.debug("叫牌/加倍网 %s 未配置权重路径, 走经典 EV", kind)
            return None
        p = Path(str(path_obj))
        if not p.exists():
            self.net_status[kind] = f"classic_ev: 权重文件不存在 {p}"
            log_warning(logger, "E_ENGINE_LOAD", "叫牌/加倍网 %s 权重文件不存在 path=%s, 走经典 EV", kind, p)
            return None
        try:
            obj = self._torch_load_pickle(p, kind)
        except Exception as exc:  # noqa: BLE001 - 加载失败即回落经典 EV
            self.net_status[kind] = f"classic_ev: torch.load 失败: {exc}"
            log_error(logger, "E_ENGINE_LOAD", "叫牌/加倍网 %s 加载失败 path=%s: %s", kind, p, exc)
            return None
        net_cls = BidNet if kind == "bid" else PreDoubleNet
        state, layout = self._unwrap_pickle_net(obj, kind)
        if state is None:
            self.net_status[kind] = f"classic_ev: {layout}"
            log_warning(logger, "E_ENGINE_LOAD", "叫牌/加倍网 %s 无法使用 path=%s: %s, 走经典 EV", kind, p, layout)
            return None
        net = net_cls()
        try:
            net.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            reason = f"state_dict 与 {net_cls.__name__} 键不匹配 (layout={layout}): {exc}"
            self.net_status[kind] = f"classic_ev: {reason}"
            log_warning(logger, "E_ENGINE_LOAD", "叫牌/加倍网 %s 键不匹配 path=%s: %s, 走经典 EV", kind, p, reason)
            return None
        net.eval()
        probe = self._probe_net(net, kind)
        if probe is None:
            self.net_status[kind] = "classic_ev: 探针前向输出形状/范围异常"
            log_warning(logger, "E_ENGINE_LOAD", "叫牌/加倍网 %s 探针前向异常 path=%s, 走经典 EV", kind, p)
            return None
        self.net_status[kind] = f"net: 已加载 (layout={layout}, 探针输出={probe:.4f})"
        logger.info("叫牌/加倍网 %s 已加载 path=%s layout=%s 探针输出=%.4f", kind, p, layout, probe)
        return net

    # ------------------------------------------------------------------
    # net 推理 (时间盒 + 标定解析)
    # ------------------------------------------------------------------
    def _predict_net_score(
        self, net, hand_env: Sequence[int], t0: float, what: str,
    ) -> Optional[float]:
        """带时间盒的单次 net 推理。M6: 推理前后都查 elapsed, 超过
        bid_timeout_s 即弃用本次 net 分 (返回 None), 回落经典 EV。"""
        if net is None or not HAS_TORCH:
            return None
        if time.monotonic() - t0 > self.bid_timeout_s:
            logger.debug("net 推理跳过 (%s): 调用前已超 bid_timeout_s %.2fs", what, self.bid_timeout_s)
            return None
        try:
            vec = cards2array(hand_env)
            tensor = torch.from_numpy(vec).unsqueeze(0)
            with torch.no_grad():
                out = net(tensor)
            score = float(out.reshape(-1)[0].item())
        except Exception as exc:  # noqa: BLE001 - 推理异常即回落经典 EV
            logger.debug("net 推理异常 (%s): %s, 回落经典 EV", what, exc)
            return None
        if time.monotonic() - t0 > self.bid_timeout_s:
            log_warning(
                logger, "E_ENGINE_TIMEOUT",
                "net 推理超时 (%s): 耗时 %.3fs > bid_timeout_s %.3fs, 弃用 net 分回落经典 EV",
                what, time.monotonic() - t0, self.bid_timeout_s,
            )
            return None
        return score

    def _resolve_score(self, net_score: Optional[float], ev: float, what: str):
        """决定本次比较用的分数、来源与阈值组。

        未标定 (默认): 一律返回经典 EV 与经典阈值; net 原始分只在 DEBUG
        里记录, 绝不参与比较。已标定: net 分经映射后返回, 配 net 专属阈值;
        net 推理失败时回落经典 EV 并记明原因。
        返回 (score, source, thresholds_dict)。
        """
        classic_th = {
            "call_threshold": self.call_th, "rob_threshold": self.rob_th,
            "rerob_threshold": self.rerob_th, "mingpai_threshold": self.mingpai_th,
            "landlord_double_ev": self.ld_double_ev,
            "landlord_super_double_ev": self.ld_super_ev,
            "farmer_double_ev": self.fm_double_ev,
            "farmer_super_double_ev": self.fm_super_ev,
        }
        if net_score is None:
            if self.net_calibrated:
                logger.debug("net 推理无结果 (%s), 回落经典 EV", what)
            return ev, "classic_ev", classic_th
        if not self.net_calibrated:
            logger.debug("net 原始分 %.4f (%s) 未标定, 仅记录不用于决策 (经典 EV=%.4f)", net_score, what, ev)
            return ev, "classic_ev", classic_th
        mapped = float(self._net_calibration(net_score))  # type: ignore[misc]
        logger.debug("net 原始分 %.4f (%s) 经标定映射 -> %.4f", net_score, what, mapped)
        return mapped, f"{what}_weights_calibrated", self._net_thresholds  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # 决策
    # ------------------------------------------------------------------
    def decide_bid(
        self,
        hand_ranks: Sequence[str],
        someone_called: bool = False,
        i_already_called: bool = False,
    ) -> BidDecision:
        t0 = time.monotonic()
        hand_env = ranks_to_env(hand_ranks)
        ev = compute_classic_hand_ev(hand_env)
        net_score = self._predict_net_score(self._bid_net, hand_env, t0, "bid")
        score, source, th = self._resolve_score(net_score, ev, "bid")

        if not someone_called:
            if score > th["call_threshold"]:
                dec = BidDecision("call", score, ev, source, f"无人叫过且得分 {score:.3f} > {th['call_threshold']}")
            else:
                dec = BidDecision("no_call", score, ev, source, f"边缘/弱牌得分 {score:.3f} <= {th['call_threshold']}，不叫")
        elif i_already_called:
            if score > th["rerob_threshold"]:
                dec = BidDecision("rob", score, ev, source, f"自己叫过被抢且得分 {score:.3f} > {th['rerob_threshold']}，再抢")
            else:
                dec = BidDecision("no_rob", score, ev, source, f"再抢阈值未达 ({score:.3f} <= {th['rerob_threshold']})")
        elif score >= th["rob_threshold"]:
            dec = BidDecision("rob", score, ev, source, f"有人叫过且得分 {score:.3f} >= {th['rob_threshold']}，抢地主")
        else:
            dec = BidDecision("no_rob", score, ev, source, f"抢地主阈值未达 ({score:.3f} < {th['rob_threshold']})")
        logger.info(
            "叫牌决策: action=%s score=%.3f ev=%.3f net=%s source=%s (%s)",
            dec.action, dec.score, dec.ev,
            f"{net_score:.4f}" if net_score is not None else "None",
            dec.source, dec.reason,
        )
        return dec

    def decide_double(
        self,
        my_role: str,
        hand_ranks: Sequence[str],
        bottom_ranks: Sequence[str] = (),
        teammate_doubled: bool = False,
    ) -> DoubleDecision:
        t0 = time.monotonic()
        hand_env = list(ranks_to_env(hand_ranks))
        # M12-minor: bottom_ranks 必须被使用。地主在 DOUBLING 阶段若视觉手牌
        # 仍是 17 张 (底牌未并入手牌), 把 3 张底牌并入后再算 EV; 手牌已是
        # 20 张时不再并入 (防重复计牌)。农民的底牌属于地主, 绝不并入。
        if my_role == "landlord" and len(hand_ranks) == 17 and len(bottom_ranks) == 3:
            hand_env = hand_env + list(ranks_to_env(bottom_ranks))
            logger.info(
                "加倍 EV: 地主 17 张手牌 + 底牌 3 张合并为 20 张计算 (bottom=%s)",
                list(bottom_ranks),
            )
        counts = Counter(hand_env)
        has_rocket = counts[20] >= 1 and counts[30] >= 1
        num_2 = counts[17]
        bombs = sum(1 for c in counts.values() if c == 4)

        ev = compute_classic_hand_ev(hand_env)
        net = self._ld_net if my_role == "landlord" else self._fm_net
        net_score = self._predict_net_score(net, hand_env, t0, f"{my_role}_pre")
        score, source, th = self._resolve_score(net_score, ev, f"{my_role}_pre")

        if my_role == "landlord":
            mingpai = score >= th["mingpai_threshold"]
            super_struct = has_rocket or (bombs >= 1 and num_2 >= 2) or (counts[30] >= 1 and num_2 >= 3)
            if score >= th["landlord_super_double_ev"] and super_struct:
                dec = DoubleDecision("super_double", mingpai, ev, source, f"地主强牌 EV={score:.3f}，超级加倍", adjusted_score=score)
            elif score >= th["landlord_double_ev"]:
                dec = DoubleDecision("double", mingpai, ev, source, f"地主正 EV={score:.3f} >= {th['landlord_double_ev']}，加倍", adjusted_score=score)
            else:
                dec = DoubleDecision("no_double", False, ev, source, f"地主 EV={score:.3f} 不足，不加倍", adjusted_score=score)
        elif my_role in ("landlord_up", "landlord_down"):
            # 农民若队友已加倍，可略放宽跟加门槛；永远不明牌。
            # ev 保持原始经典 EV, +0.08 队友加倍奖励只进 adjusted_score。
            adjusted_score = score + (0.08 if teammate_doubled else 0.0)
            super_struct = has_rocket or (bombs >= 1 and num_2 >= 2)
            if adjusted_score >= th["farmer_super_double_ev"] and super_struct:
                dec = DoubleDecision("super_double", False, ev, source, f"农民强结构 EV={adjusted_score:.3f}，超级加倍", adjusted_score=adjusted_score)
            elif adjusted_score >= th["farmer_double_ev"]:
                dec = DoubleDecision("double", False, ev, source, f"农民正 EV={adjusted_score:.3f}，加倍", adjusted_score=adjusted_score)
            else:
                dec = DoubleDecision("no_double", False, ev, source, f"农民 EV={adjusted_score:.3f} 不足，不加倍", adjusted_score=adjusted_score)
        else:
            log_warning(logger, "E_ENGINE_LOAD", "加倍决策角色未知 role=%s, 兜底不加倍", my_role)
            dec = DoubleDecision("no_double", False, 0.0, "fallback", "角色未知，兜底不加倍", adjusted_score=0.0)

        logger.info(
            "加倍决策: role=%s action=%s mingpai=%s mingpai_action=%s ev=%.3f adjusted=%.3f "
            "net=%s source=%s (%s)",
            my_role, dec.action, dec.mingpai, dec.mingpai_action, dec.ev, dec.adjusted_score,
            f"{net_score:.4f}" if net_score is not None else "None",
            dec.source, dec.reason,
        )
        return dec
