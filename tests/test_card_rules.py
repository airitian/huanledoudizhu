from game.card_rules import (
    TYPE_1_SINGLE,
    TYPE_2_PAIR,
    TYPE_4_BOMB,
    TYPE_5_KING_BOMB,
    TYPE_6_3_1,
    TYPE_7_3_2,
    TYPE_8_SERIAL_SINGLE,
    TYPE_9_SERIAL_PAIR,
    TYPE_11_SERIAL_3_1,
    TYPE_12_SERIAL_3_2,
    TYPE_13_4_2,
    TYPE_14_4_22,
    CardRules,
    can_beat,
    get_move_type,
    ranks_to_env,
)


def test_move_type_recognition():
    assert get_move_type(ranks_to_env(["A"]))["type"] == TYPE_1_SINGLE
    assert get_move_type(ranks_to_env(["7", "7"]))["type"] == TYPE_2_PAIR
    assert get_move_type(ranks_to_env(["8", "8", "8", "8"]))["type"] == TYPE_4_BOMB
    assert get_move_type(ranks_to_env(["SJ", "BJ"]))["type"] == TYPE_5_KING_BOMB
    assert get_move_type(ranks_to_env(["10", "10", "10", "3"]))["type"] == TYPE_6_3_1
    assert get_move_type(ranks_to_env(["J", "J", "J", "9", "9"]))["type"] == TYPE_7_3_2
    assert get_move_type(ranks_to_env(["3", "4", "5", "6", "7"]))["type"] == TYPE_8_SERIAL_SINGLE
    assert get_move_type(ranks_to_env(["3", "3", "4", "4", "5", "5"]))["type"] == TYPE_9_SERIAL_PAIR
    assert get_move_type(ranks_to_env(["J", "J", "J", "Q", "Q", "Q", "3", "4"]))["type"] == TYPE_11_SERIAL_3_1
    assert get_move_type(ranks_to_env(["J", "J", "J", "Q", "Q", "Q", "3", "3", "4", "4"]))["type"] == TYPE_12_SERIAL_3_2
    assert get_move_type(ranks_to_env(["7", "7", "7", "7", "3", "4"]))["type"] == TYPE_13_4_2
    assert get_move_type(ranks_to_env(["7", "7", "7", "7", "3", "3", "4", "4"]))["type"] == TYPE_14_4_22


def test_can_beat_and_legal_generation():
    assert can_beat(ranks_to_env(["2"]), ranks_to_env(["A"]))
    assert not can_beat(ranks_to_env(["K"]), ranks_to_env(["A"]))
    assert can_beat(ranks_to_env(["3", "3", "3", "3"]), ranks_to_env(["2"]))
    assert can_beat(ranks_to_env(["SJ", "BJ"]), ranks_to_env(["2", "2", "2", "2"]))
    assert not can_beat(ranks_to_env(["2", "2", "2", "2"]), ranks_to_env(["SJ", "BJ"]))

    # 用实机图 5 手牌测试跟单张 A
    hand = ranks_to_env(["BJ", "SJ", "2", "A", "A", "J", "J", "J", "10", "8", "8"])
    legal = CardRules.generate_legal_moves(hand, ranks_to_env(["A"]))
    assert [] in legal
    assert ranks_to_env(["2"]) in legal
    assert ranks_to_env(["SJ"]) in legal
    assert ranks_to_env(["BJ"]) in legal
    assert ranks_to_env(["SJ", "BJ"]) in legal
    assert ranks_to_env(["J"]) not in legal


def test_plane_single_wings_may_share_a_rank():
    # 333444+55 and 333444555+667 are legal plane-with-singles plays.
    assert get_move_type([3, 3, 3, 4, 4, 4, 5, 5])["type"] == TYPE_11_SERIAL_3_1
    assert get_move_type([3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 7])["type"] == TYPE_11_SERIAL_3_1
    legal = CardRules.generate_legal_moves([3, 3, 3, 4, 4, 4, 5, 5], [])
    assert [3, 3, 3, 4, 4, 4, 5, 5] in legal
    # A wing may not use a body rank's fourth card.
    assert get_move_type([3, 3, 3, 3, 4, 4, 4, 5])["type"] != TYPE_11_SERIAL_3_1
