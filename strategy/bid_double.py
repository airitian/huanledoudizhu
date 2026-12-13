"""经典场 EV 叫牌/抢地主与局前加倍/明牌决策模块 (方案第 21-22 页)。

设计要点:
1. 仅适用于 classic (经典洗牌模式)，阈值沿用原项目 data.json 经典口径:
   - 无人叫过 > 0.20 叫地主
   - 有人叫过 >= 0.40 抢地主
   - 自己叫过被抢 > 0.50 再抢
   - 明牌阈值 1.50 (仅地主)
2. 若存在 DouZero_For_HLDDZ_FullAuto 的 bid_weights.pkl / landlord_weights.pkl / farmer_weights.pkl，
   优先加载神经网络预测分；权重缺失或格式不匹配时自动回落至内置经典 EV 评分模型 (王炸、炸弹、2、
   大牌结构、预计手数与断门散度综合评估)。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from game.card_rules import ranks_to_env
from strategy.douzero_models import HAS_TORCH, cards2array

if HAS_TORCH:
    import torch


@dataclass
class BidDecision:
    action: str          # "call" | "no_call" | "rob" | "no_rob"
    score: float
    ev: float
    source: str          # "bid_weights" | "classic_ev"
    reason: str


@dataclass
class DoubleDecision:
    action: str          # "no_double" | "double" | "super_double"
    mingpai: bool
    ev: float
    source: str
    reason: str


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
    """经典洗牌模式独立 EV 评分 (大致对齐 [-1.0, +2.0] 期望收益量纲，0.2/0.4/0.5 为叫/抢阈值)。"""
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


class BidDoubleEvaluator:
    def __init__(self, cfg: Dict[str, object]) -> None:
        self.call_th = float(cfg.get("call_threshold", 0.20))
        self.rob_th = float(cfg.get("rob_threshold", 0.40))
        self.rerob_th = float(cfg.get("rerob_threshold", 0.50))
        self.mingpai_th = float(cfg.get("mingpai_threshold", 1.50))

        self.ld_double_ev = float(cfg.get("landlord_double_ev", 0.35))
        self.ld_super_ev = float(cfg.get("landlord_super_double_ev", 0.85))
        self.fm_double_ev = float(cfg.get("farmer_double_ev", 0.30))
        self.fm_super_ev = float(cfg.get("farmer_super_double_ev", 0.80))

        self._bid_net = self._try_load_pickle_net(cfg.get("bid_weights_path"))
        self._ld_net = self._try_load_pickle_net(cfg.get("landlord_pre_weights_path"))
        self._fm_net = self._try_load_pickle_net(cfg.get("farmer_pre_weights_path"))

    @staticmethod
    def _try_load_pickle_net(path_obj: object):
        if not HAS_TORCH or not path_obj:
            return None
        p = Path(str(path_obj))
        if not p.exists():
            return None
        try:
            obj = torch.load(str(p), map_location="cpu", weights_only=False)
            if hasattr(obj, "eval"):
                obj.eval()
                return obj
        except Exception:
            return None
        return None

    def _predict_net_score(self, net, hand_env: Sequence[int]) -> Optional[float]:
        if net is None or not HAS_TORCH:
            return None
        try:
            vec = cards2array(hand_env)
            tensor = torch.from_numpy(vec).unsqueeze(0)
            with torch.no_grad():
                out = net(tensor)
            return float(out.squeeze().item())
        except Exception:
            return None

    def decide_bid(
        self,
        hand_ranks: Sequence[str],
        someone_called: bool = False,
        i_already_called: bool = False,
    ) -> BidDecision:
        hand_env = ranks_to_env(hand_ranks)
        ev = compute_classic_hand_ev(hand_env)
        net_score = self._predict_net_score(self._bid_net, hand_env)
        score = net_score if net_score is not None else ev
        source = "bid_weights" if net_score is not None else "classic_ev"

        if not someone_called:
            if score > self.call_th:
                return BidDecision("call", score, ev, source, f"无人叫过且得分 {score:.3f} > {self.call_th}")
            return BidDecision("no_call", score, ev, source, f"边缘/弱牌得分 {score:.3f} <= {self.call_th}，不叫")

        if i_already_called:
            if score > self.rerob_th:
                return BidDecision("rob", score, ev, source, f"自己叫过被抢且得分 {score:.3f} > {self.rerob_th}，再抢")
            return BidDecision("no_rob", score, ev, source, f"再抢阈值未达 ({score:.3f} <= {self.rerob_th})")

        if score >= self.rob_th:
            return BidDecision("rob", score, ev, source, f"有人叫过且得分 {score:.3f} >= {self.rob_th}，抢地主")
        return BidDecision("no_rob", score, ev, source, f"抢地主阈值未达 ({score:.3f} < {self.rob_th})")

    def decide_double(
        self,
        my_role: str,
        hand_ranks: Sequence[str],
        bottom_ranks: Sequence[str] = (),
        teammate_doubled: bool = False,
    ) -> DoubleDecision:
        hand_env = ranks_to_env(hand_ranks)
        counts = Counter(hand_env)
        has_rocket = counts[20] >= 1 and counts[30] >= 1
        num_2 = counts[17]
        bombs = sum(1 for c in counts.values() if c == 4)

        ev = compute_classic_hand_ev(hand_env)
        net = self._ld_net if my_role == "landlord" else self._fm_net
        net_score = self._predict_net_score(net, hand_env)
        score = net_score if net_score is not None else ev
        source = f"{my_role}_pre_weights" if net_score is not None else "classic_ev"

        if my_role == "landlord":
            mingpai = score >= self.mingpai_th
            super_struct = has_rocket or (bombs >= 1 and num_2 >= 2) or (counts[30] >= 1 and num_2 >= 3)
            if score >= self.ld_super_ev and super_struct:
                return DoubleDecision("super_double", mingpai, score, source, f"地主强牌 EV={score:.3f}，超级加倍")
            if score >= self.ld_double_ev:
                return DoubleDecision("double", mingpai, score, source, f"地主正 EV={score:.3f} >= {self.ld_double_ev}，加倍")
            return DoubleDecision("no_double", False, score, source, f"地主 EV={score:.3f} 不足，不加倍")

        if my_role in ("landlord_up", "landlord_down"):
            # 农民若队友已加倍，可略放宽跟加门槛；永远不明牌
            adj_score = score + (0.08 if teammate_doubled else 0.0)
            super_struct = has_rocket or (bombs >= 1 and num_2 >= 2)
            if adj_score >= self.fm_super_ev and super_struct:
                return DoubleDecision("super_double", False, adj_score, source, f"农民强结构 EV={adj_score:.3f}，超级加倍")
            if adj_score >= self.fm_double_ev:
                return DoubleDecision("double", False, adj_score, source, f"农民正 EV={adj_score:.3f}，加倍")
            return DoubleDecision("no_double", False, adj_score, source, f"农民 EV={adj_score:.3f} 不足，不加倍")

        return DoubleDecision("no_double", False, 0.0, "fallback", "角色未知，兜底不加倍")
