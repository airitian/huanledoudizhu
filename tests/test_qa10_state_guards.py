"""QA10 guards: conservation, duplicate record, init failure recovery."""
from game.card_rules import is_valid_card_multiset
from game.state import GameState
from vision.detector_yolo import YOLODetector
from vision.types import CardInstance


def test_fifth_same_rank_rejected():
    assert not is_valid_card_multiset(["3"] * 5)
    assert is_valid_card_multiset(["3"] * 4)


def test_init_rejects_21_cards_and_recovers():
    st = GameState()
    assert not st.initialize_round(["3"] * 4 + ["4"] * 4 + ["5"] * 4
                                   + ["6"] * 4 + ["7"] * 4 + ["8"], "me")
    hand = ["BJ","SJ","2","2","A","A","K","K","Q","Q",
            "J","J","10","10","10","9","9","9","8","8"]
    assert st.initialize_round(hand, "me")


def test_hand_duplicate_spacing_filter():
    cards = [CardInstance(str(r), "unknown", 400 + 85 * i, 700, 0.98)
             for i, r in enumerate(range(3, 13))]
    cards.append(CardInstance("3", "unknown", 400 + 85 * 9 + 50, 700, 0.35))
    kept = YOLODetector._filter_hand_duplicates(cards)
    assert len(kept) == 10
    # real pair at normal spacing is kept
    pair = [CardInstance("3", "unknown", 400 + 85 * i, 700, 0.98)
            for i in range(4)]
    assert len(YOLODetector._filter_hand_duplicates(pair)) == 4
