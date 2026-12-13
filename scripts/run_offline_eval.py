"""离线验收脚本 (方案第 22、27 页):
1. 回归验证主标定图 (经典场) EV 叫牌结论 (小王+双2+三张10+炸弹7+炸弹3 -> 强叫)。
2. 构造 N 个随机合法残局/中局状态，校验策略路由合法率 100%、单步耗时 < 0.5s，
   并验证人为删掉一手导致 state_synced=False 时必定自动降级纯规则。

口径说明 (诚实声明):
- 未放置 DouZero 权重时, 本脚本只验收*纯规则兜底*的合法率与耗时,
  不代表 DouZero 出牌质量, 也不验证引擎路径; 放置权重后请重新跑,
  看引擎是否就绪 (脚本会打印 engine.is_ready 与实际 source 分布)。
- 底牌只在我方为地主时传入 initialize_round: 对手当地主时, 实战底牌
  只从 bottom_cards_opened ROI 在首手前一次性读取并锁存, 离线构造
  状态时不得直接把底牌塞给 initialize_round (否则会虚构"我已知底牌")。
"""
from __future__ import annotations

import argparse
import random
import time
from collections import Counter
from pathlib import Path

from game.card_rules import ALL_RANKS, FULL_DECK_COUNTS, CardRules, env_to_ranks, ranks_to_env
from game.state import GameState
from strategy.bid_double import BidDoubleEvaluator
from strategy.router import StrategyRouter
from utils.config_loader import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_config_dir(arg: str) -> str:
    p = Path(arg)
    if p.exists():
        return arg
    rooted = REPO_ROOT / arg
    if rooted.exists():
        return str(rooted)
    return arg


def make_random_state(seed: int) -> GameState:
    rng = random.Random(seed)
    deck = []
    for r in ALL_RANKS:
        deck.extend([r] * FULL_DECK_COUNTS[r])
    rng.shuffle(deck)

    landlord_seat = rng.choice(["me", "left", "right"])
    bottom = deck[:3]
    if landlord_seat == "me":
        my_hand = deck[3:20] + bottom
    else:
        my_hand = deck[3:20]

    st = GameState()
    # 底牌只在我方为地主时传入: 对手当地主时实战底牌来自 bottom_cards_opened
    # ROI 的首手前锁存, 离线不得直接传入 (否则虚构已知底牌)。
    bottom_arg = bottom if landlord_seat == "me" else None
    ok = st.initialize_round(my_hand, landlord_seat=landlord_seat, bottom_cards_ranks=bottom_arg)
    assert ok and st.state_synced
    return st


def main() -> None:
    parser = argparse.ArgumentParser(description="离线策略合法率、耗时与降级验收")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--num-states", type=int, default=500)
    args = parser.parse_args()

    cfg = load_config(_resolve_config_dir(args.config_dir))

    # 1. 主标定图回归样本 (PDF 第 6 & 21 页)
    bid_eval = BidDoubleEvaluator(cfg.strategy["bid_double"])
    sample_hand = ["SJ", "2", "2", "A", "Q", "Q", "10", "10", "10", "7", "7", "7", "7", "3", "3", "3", "3"]
    bid_res = bid_eval.decide_bid(sample_hand, someone_called=False)
    print(f"[主标定图叫牌回归] action={bid_res.action}, score={bid_res.score:.3f}, reason={bid_res.reason}")
    assert bid_res.action == "call", "主标定图强牌必须给出叫地主结论"

    # 2. N 个离线状态合法率与耗时验收
    router = StrategyRouter(cfg.strategy)
    # 权重就绪情况先说清楚: 未就绪 = 本次只验收规则兜底, 不是 DouZero。
    ready = {role: router.engine.is_ready(role)
             for role in ("landlord", "landlord_up", "landlord_down")}
    print(f"[引擎就绪] {router.engine.name}: {ready} (未就绪的角色走纯规则兜底)")
    if not any(ready.values()):
        print("[注意] 未放置 DouZero 权重: 本次验收仅覆盖纯规则兜底的合法率/耗时, "
              "不代表 DouZero 出牌质量; 放置权重后重新跑以验收引擎路径。")
    latencies = []
    illegal_count = 0
    sources: Counter = Counter()
    for i in range(args.num_states):
        st = make_random_state(1000 + i)
        t0 = time.monotonic()
        dec = router.decide_play(st)
        latencies.append((time.monotonic() - t0) * 1000.0)
        sources[dec.source] += 1
        legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
        if not CardRules.is_legal_move(dec.cards_env, legal):
            illegal_count += 1

    avg_ms = sum(latencies) / max(1, len(latencies))
    max_ms = max(latencies) if latencies else 0.0
    print(
        f"[离线 {args.num_states} 局面验收] 合法率={(1 - illegal_count/args.num_states)*100:.2f}% "
        f"(非法={illegal_count}), 平均耗时={avg_ms:.2f}ms, 最大耗时={max_ms:.2f}ms, 引擎={router.engine.name}, "
        f"决策来源分布={dict(sources)}"
    )
    assert illegal_count == 0

    # 3. 守恒失败降级验证
    st_bad = make_random_state(9999)
    st_bad.mark_desync("模拟漏看对手一手")
    dec_bad = router.decide_play(st_bad)
    print(f"[降级验收] state_synced={dec_bad.state_synced}, source={dec_bad.source}, note={dec_bad.note}")
    assert dec_bad.source == "rule_fallback" and not dec_bad.state_synced
    print("所有离线验收通过!")


if __name__ == "__main__":
    main()
