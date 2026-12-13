from game.card_rules import ranks_to_env
from strategy.endgame_solver import EndgameSolver


def test_endgame_finds_guaranteed_winning_sequence():
    # 经典残局: 我方地主手握 [2, 2, 5] (3张)，地主下家 [A, K] (2张)，地主上家 [Q] (1张)
    # 若先出单 5 会被对手大单拦截输掉；必须先出对 2 压死再走 5 必胜!
    solver = EndgameSolver(timeout_s=1.0, pimc_samples=4, max_depth=12)
    my_hand = ranks_to_env(["2", "2", "5"])
    unknown = ranks_to_env(["A", "K", "Q"])
    res = solver.solve(
        my_role="landlord",
        my_hand_env=my_hand,
        rival_move_env=[],
        last_non_pass_role=None,
        num_left_by_role={"landlord": 3, "landlord_down": 2, "landlord_up": 1},
        unknown_cards_env=unknown,
        known_mingpai_by_role={"landlord_up": ranks_to_env(["Q"])},
    )
    assert res is not None
    assert res.guaranteed_win is True
    assert res.action_env == ranks_to_env(["2", "2"])
