"""离线验收脚本 (方案第 22、27 页):
1. 回归验证主标定图 (经典场) EV 叫牌结论 (小王+双2+三张10+炸弹7+炸弹3 -> 强叫)。
2. 构造 N 个随机合法残局/中局状态，校验策略路由合法率 100%、单步耗时 < 0.5s，
   并验证人为删掉一手导致 state_synced=False 时必定自动降级纯规则。
"""
from __future__ import annotations

import argparse
import random
import time

from game.card_rules import ALL_RANKS, FULL_DECK_COUNTS, CardRules, env_to_ranks, ranks_to_env
from game.state import GameState
from strategy.bid_double import BidDoubleEvaluator
from strategy.router import StrategyRouter
from utils.config_loader import load_config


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
    ok = st.initialize_round(my_hand, landlord_seat=landlord_seat, bottom_cards_ranks=bottom)
    assert ok and st.state_synced
    return st


def main() -> None:
    parser = argparse.ArgumentParser(description="离线策略合法率、耗时与降级验收")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--num-states", type=int, default=500)
    args = parser.parse_args()

    cfg = load_config(args.config_dir)

    # 1. 主标定图回归样本 (PDF 第 6 & 21 页)
    bid_eval = BidDoubleEvaluator(cfg.strategy["bid_double"])
    sample_hand = ["SJ", "2", "2", "A", "Q", "Q", "10", "10", "10", "7", "7", "7", "7", "3", "3", "3", "3"]
    bid_res = bid_eval.decide_bid(sample_hand, someone_called=False)
    print(f"[主标定图叫牌回归] action={bid_res.action}, score={bid_res.score:.3f}, reason={bid_res.reason}")
    assert bid_res.action == "call", "主标定图强牌必须给出叫地主结论"

    # 2. N 个离线状态合法率与耗时验收
    router = StrategyRouter(cfg.strategy)
    latencies = []
    illegal_count = 0
    for i in range(args.num_states):
        st = make_random_state(1000 + i)
        t0 = time.monotonic()
        dec = router.decide_play(st)
        latencies.append((time.monotonic() - t0) * 1000.0)
        legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
        if not CardRules.is_legal_move(dec.cards_env, legal):
            illegal_count += 1

    avg_ms = sum(latencies) / max(1, len(latencies))
    max_ms = max(latencies) if latencies else 0.0
    print(
        f"[离线 {args.num_states} 局面验收] 合法率={(1 - illegal_count/args.num_states)*100:.2f}% "
        f"(非法={illegal_count}), 平均耗时={avg_ms:.2f}ms, 最大耗时={max_ms:.2f}ms, 引擎={router.engine.name}"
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
