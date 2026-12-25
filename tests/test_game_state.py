from game.state import GameState


def test_54_card_conservation_and_tracker_diff():
    # 使用 PDF 图 3 (20 张地主手牌 + 顶部记牌器 34 张对手牌 = 54 张守恒)
    my_hand = [
        "BJ", "SJ", "2", "A", "A", "J", "J", "J",
        "10", "10", "10", "9", "9", "8", "8", "8", "8", "7", "7", "3",
    ]
    tracker_init = {
        "BJ": 0, "SJ": 0, "2": 3, "A": 2, "K": 4, "Q": 4, "J": 1,
        "10": 1, "9": 2, "8": 0, "7": 2, "6": 4, "5": 4, "4": 4, "3": 3,
    }
    bottom = ["A", "A", "8"]

    st = GameState()
    assert st.initialize_round(my_hand, landlord_seat="me", bottom_cards_ranks=bottom, tracker_counts=tracker_init)
    assert st.state_synced is True
    assert st.my_role == "landlord"
    assert st.bottom_cards_locked is True

    # 我方首攻出 3
    assert st.record_play("me", ["3"]) is True
    assert st.num_cards_left["me"] == 19

    # 右家跟出 A，但假设视觉被动画遮挡漏读成 []，靠记牌器帧间差分补回 A!
    tracker_after = dict(tracker_init)
    tracker_after["A"] -= 1
    assert st.record_play("right", [], observed_remaining=16, new_tracker_counts=tracker_after) is True
    assert st.state_synced is True
    assert st.play_history[-1].source == "tracker_diff"
    assert st.num_cards_left["right"] == 16
    assert st.verify_conservation() is True


def test_missed_play_triggers_desync_without_guessing():
    my_hand = ["3", "3", "4", "4", "5", "5", "6", "6", "7", "7", "8", "8", "9", "9", "10", "10", "J"]
    st = GameState()
    assert st.initialize_round(my_hand, landlord_seat="left")
    # 模拟左家莫名从 20 张变成 15 张，但视觉仅看到 1 张且无记牌器差分 -> 必须置 state_synced=False
    ok = st.record_play("left", ["K"], observed_remaining=15)
    assert ok is False
    assert st.state_synced is False


def test_infoset_last_move_dict_pass_overwrites_like_official_douzero():
    # kwai/DouZero GameEnv.step: last_move_dict[acting] = action, pass included.
    st = GameState()
    hand = ["3", "3", "4", "4", "5", "5", "6", "6", "7", "7", "8", "8", "9", "9", "10", "10", "A"]
    assert st.initialize_round(hand, landlord_seat="left")  # me = landlord_down
    assert st.record_play("left", ["K"])       # landlord leads K
    assert st.record_play("me", ["A"])         # down beats with A
    assert st.record_play("right", [])         # up passes
    assert st.record_play("left", [])          # landlord passes
    info = st.to_douzero_infoset()
    assert info["last_move_dict"]["landlord"] == []
    assert info["last_move_dict"]["landlord_up"] == []
    assert info["last_move_dict"]["landlord_down"] == [14]
    assert info["last_move"] == []  # both passed: free lead
    # Router-facing last non-pass move is unchanged.
    assert st.last_move_by_seat["left"] == [13]


def test_three_landlord_cards_are_remaining_bottom_cards():
    state = GameState()
    hand = ["BJ", "SJ", "2", "2", "A", "A", "K", "K", "Q", "Q",
            "J", "J", "T", "T", "9", "9", "8", "8", "7", "7"]
    assert state.initialize_round(hand, "me", ["7", "7", "8"])
    assert sorted(state.to_douzero_infoset()["three_landlord_cards"]) == [7, 7, 8]
    assert state.record_play("me", ["7", "7"])
    assert state.to_douzero_infoset()["three_landlord_cards"] == [8]
