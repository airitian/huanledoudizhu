"""G06 残局假必胜回归: 有限采样全胜不得标 guaranteed, 路由不得抢引擎优先级。

G06 公开信息: 我方地主 2+四张10, 左家出 99、右家过, 两家各剩 5 张。
事后确认的反例分配为左家 KKKKJ、右家 22QQ9 (炸10留2被 KKKK 反压)。
该分配只用于离线验证, 不作为出牌前已知条件喂给求解器 (已知分配用例除外,
那是验证求解器在该分配下确实判负)。
"""
import time
from collections import Counter

import pytest

from game.card_rules import FULL_DECK_COUNTS, CardRules, ranks_to_env
from game.state import GameState, PlayEvent
from strategy.endgame_solver import EndgameSolver
from strategy.router import StrategyRouter

G06_HAND = ["2", "10", "10", "10", "10"]
G06_UNKNOWN = ["K", "K", "K", "K", "J", "2", "2", "Q", "Q", "9"]
G06_BOMB = ranks_to_env(["10", "10", "10", "10"])


def solve_g06(solver, **overrides):
    kwargs = dict(
        my_role="landlord",
        my_hand_env=ranks_to_env(G06_HAND),
        rival_move_env=ranks_to_env(["9", "9"]),
        last_non_pass_role="landlord_up",
        num_left_by_role={"landlord": 5, "landlord_down": 5, "landlord_up": 5},
        unknown_cards_env=ranks_to_env(G06_UNKNOWN),
    )
    kwargs.update(overrides)
    return solver.solve(**kwargs)


def test_g06_counterexample_allocation_is_not_a_win():
    # 已知反例分配 (左=landlord_up KKKKJ, 右=landlord_down 22QQ9):
    # 炸10被 KKKK 反压, 过牌也输, 求解器不得给出任何必胜动作。
    res = solve_g06(
        EndgameSolver(sampling_seed=0),
        known_mingpai_by_role={
            "landlord_down": ranks_to_env(["2", "2", "Q", "Q", "9"]),
            "landlord_up": ranks_to_env(["K", "K", "K", "K", "J"]),
        },
    )
    assert res is None or (not res.guaranteed_win and res.action_env != G06_BOMB)


def test_g06_unknown_pool_exhaustive_probability_not_guaranteed():
    # 只给公开信息 (未知牌池): 完整分配评估应找到 KKKK 反例,
    # 炸10只是高概率 (加权胜率 < 1), 绝不是必胜。
    # 修复前固定种子 0 的 6 次采样全胜曾标 guaranteed=True。
    res = solve_g06(EndgameSolver(sampling_seed=0))
    assert res is not None
    assert res.guaranteed_win is False
    assert res.proof == "exhaustive"
    assert res.exhaustive is True
    assert res.allocations_checked == res.allocations_total == 34
    assert res.win_rate == pytest.approx(0.9524, abs=0.001)
    assert res.win_rate < 1.0


def test_sampled_all_win_is_never_guaranteed():
    # 禁用完整验证后只剩有限采样: 种子 0 采样 6/6 全胜也只能是采样胜率。
    solver = EndgameSolver(
        sampling_seed=0, exhaustive_max_worlds=1, exact_max_worlds=0,
    )
    res = solve_g06(solver)
    assert res is not None
    assert res.action_env == G06_BOMB
    assert res.win_rate == 1.0
    assert res.sampled_win_rate == 1.0
    assert res.completed_worlds == res.total_worlds == 6
    assert res.proof == "sampled"
    assert res.exhaustive is False
    assert res.guaranteed_win is False


def test_sampled_all_win_refuted_by_exhaustive_verification():
    # 采样全胜但完整验证能找到反例时, 结果仍是采样概率而非必胜。
    solver = EndgameSolver(sampling_seed=0, exact_max_worlds=0)
    res = solve_g06(solver)
    assert res is not None
    assert res.sampled_win_rate == 1.0
    assert res.guaranteed_win is False
    assert res.proof == "sampled"
    assert res.allocations_total == 34


def test_true_guaranteed_win_over_all_allocations():
    # 我方 22+5 领出, 未知 A/K/Q 分给下家2张/上家1张的全部 3 种分配下,
    # 对22无人能压, 再走 5 即走完: 这是完整验证的真必胜。
    solver = EndgameSolver(sampling_seed=0)
    res = solver.solve(
        my_role="landlord",
        my_hand_env=ranks_to_env(["2", "2", "5"]),
        rival_move_env=[],
        last_non_pass_role=None,
        num_left_by_role={"landlord": 3, "landlord_down": 2, "landlord_up": 1},
        unknown_cards_env=ranks_to_env(["A", "K", "Q"]),
    )
    assert res is not None
    assert res.guaranteed_win is True
    assert res.proof == "exhaustive"
    assert res.exhaustive is True
    assert res.allocations_checked == res.allocations_total == 3
    assert res.action_env == ranks_to_env(["2", "2"])
    assert res.win_rate == 1.0


def test_king_bomb_counterexample_blocks_guarantee():
    # 我方四张10+2 领出看似炸后走2, 但未知牌含双王时存在王炸反例分配,
    # 完整验证必须否定必胜 (覆盖王炸反例, 不只更大炸弹)。
    solver = EndgameSolver(sampling_seed=0)
    res = solver.solve(
        my_role="landlord",
        my_hand_env=ranks_to_env(G06_HAND),
        rival_move_env=[],
        last_non_pass_role=None,
        num_left_by_role={"landlord": 5, "landlord_down": 2, "landlord_up": 2},
        unknown_cards_env=ranks_to_env(["SJ", "BJ", "3", "4"]),
    )
    assert res is None or res.guaranteed_win is False


def test_solver_timeout_returns_none_not_partial_guarantee():
    start = time.monotonic()
    res = solve_g06(EndgameSolver(sampling_seed=0), timeout_override_s=0.0001)
    elapsed = time.monotonic() - start
    assert res is None
    assert elapsed < 0.5


# ----------------------------------------------------------------------
# 路由层: 概率结果不得抢引擎优先级; 严格必胜才优先; 超时回退引擎
# ----------------------------------------------------------------------

class PassEngine:
    name = "test_engine"

    def __init__(self, ready=True):
        self.ready = ready

    def is_ready(self, role):
        return self.ready

    def act(self, infoset, legal):
        return [], 1.0


def make_state(my_hand, unknown, num_left, history):
    """构造守恒的残局状态: 已出牌 = 全副牌 - 我手牌 - 未知牌池。"""
    st = GameState()
    st.landlord_seat = "me"
    st.seat_to_role = {"me": "landlord", "right": "landlord_down", "left": "landlord_up"}
    st.role_to_seat = {role: seat for seat, role in st.seat_to_role.items()}
    st.my_hand_env = ranks_to_env(my_hand)
    st.num_cards_left = dict(num_left)
    deck = Counter()
    for rank, cnt in FULL_DECK_COUNTS.items():
        deck[ranks_to_env([rank])[0]] = cnt
    played = deck - Counter(st.my_hand_env) - Counter(ranks_to_env(unknown))
    st.played_by_seat = {
        "me": [],
        "left": sorted(played.elements()),
        "right": [],
    }
    st.play_history = [
        PlayEvent(seat=seat, role=st.seat_to_role[seat], cards_env=ranks_to_env(cards))
        for seat, cards in history
    ]
    st.last_move_by_seat = {"me": [], "left": [], "right": []}
    for seat, cards in history:
        st.last_move_by_seat[seat] = ranks_to_env(cards)
    st.state_synced = True
    assert st.get_unknown_cards_env() == sorted(ranks_to_env(unknown))
    return st


def g06_state():
    return make_state(
        G06_HAND, G06_UNKNOWN,
        {"me": 5, "left": 5, "right": 5},
        [("left", ["9", "9"]), ("right", [])],
    )


def make_router(engine, engine_timeout_s=0.5, **endgame_overrides):
    endgame = {"enabled": True, "solver_timeout_s": 1.5, "pimc_samples": 6}
    endgame.update(endgame_overrides)
    cfg = {
        "timing": {"turn_hard_limit_s": 4.0, "engine_timeout_s": engine_timeout_s},
        "endgame": endgame,
        # 隔离变量: 不启用队友保护, 不让其它收尾规则抢先
        "teammate_protection": False,
        "bomb_control": False,
        "exit_guard": False,
        "partner_last_card": False,
        "pressure_review": False,
        "cover_finish": False,
    }
    router = StrategyRouter(cfg, engine)
    router.endgame_solver.sampling_seed = 0
    return router


def test_router_does_not_preempt_engine_with_probability_result():
    # G06 炸10完整分配胜率约 95% 但非必胜: 引擎可用时必须走引擎 (过牌),
    # 不得像修复前那样以 endgame 必胜名义直接炸10。
    router = make_router(PassEngine())
    dec = router.decide_play(g06_state())
    assert dec.source == "test_engine"
    assert dec.cards_env == []


def test_router_uses_probability_result_only_as_engine_fallback():
    # 引擎不可用时, 高概率残局结果可作回退, 但口径必须是非必胜概率。
    router = make_router(PassEngine(ready=False))
    dec = router.decide_play(g06_state())
    assert dec.source == "endgame_fallback"
    assert dec.cards_env == G06_BOMB
    assert "guaranteed=False" in dec.note


def test_router_adopts_strict_guaranteed_win_before_engine():
    router = make_router(PassEngine(), max_my_cards=2)
    st = make_state(
        ["2", "2", "5"], ["A", "K", "Q"],
        {"me": 3, "left": 1, "right": 2},
        [],
    )
    dec = router.decide_play(st)
    assert dec.source == "endgame"
    assert dec.cards_env == ranks_to_env(["2", "2"])
    assert "严格必胜" in dec.note


def test_router_reserves_engine_budget_and_falls_back_on_tight_deadline():
    # 剩余预算只够引擎+回退时跳过算杀, 直接走引擎且不超 deadline。
    router = make_router(PassEngine(), engine_timeout_s=0.05)
    st = g06_state()
    deadline = time.monotonic() + 0.12
    dec = router.decide_play(st, deadline=deadline)
    assert dec.source == "test_engine"
    assert dec.cards_env == []
    assert time.monotonic() <= deadline + 0.05
    legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
    assert CardRules.is_legal_move(dec.cards_env, legal)
