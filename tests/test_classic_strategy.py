from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest

from game.card_rules import CardRules, ranks_to_env
from game.state import GameState, PlayEvent
from single_game import check_remaining, opening_bid, ranks
from strategy.bid_double import BidDoubleEvaluator
from strategy.control import RemainingCards
from strategy.router import StrategyRouter
from utils.config_loader import load_config


def test_live_bid_requires_clear_prompt_and_complete_sorted_hand():
    evaluator = BidDoubleEvaluator(load_config("config").strategy["bid_double"])
    buttons = {key: SimpleNamespace(confidence=.99) for key in ("call", "no_call")}
    hand = ["SJ"] + list("22KKKKJJJJT74444")
    assert opening_bid(evaluator, hand, buttons).action == "call"
    assert opening_bid(evaluator, list("KQJ99887766554433"), buttons).action == "no_call"
    assert opening_bid(evaluator, hand[:-1], buttons) is None
    assert opening_bid(evaluator, hand[::-1], buttons) is None
    assert opening_bid(evaluator, hand, {"call": buttons["call"]}) is None
    buttons["call"].confidence = .65
    assert opening_bid(evaluator, hand, buttons) is None


def test_live_bid_and_bottom_replay():
    from vision.detector_yolo import YOLODetector
    root = Path("logs/single_20261220_144244")
    if not root.exists():
        pytest.skip("local screenshots unavailable")
    cfg = load_config("config")
    det = YOLODetector(cfg.regions, cfg.strategy["vision"])
    frame = cv2.imread(str(root / "f008.jpg"))
    d = det.detect(frame)
    ev = BidDoubleEvaluator(cfg.strategy["bid_double"])
    assert opening_bid(ev, ranks(d.my_hand), d.buttons).action == "call"
    assert det.read_open_bottom(frame) == []
    for name in ("f021", "f026"):
        frame = cv2.imread(str(root / (name + ".jpg")))
        assert det.read_open_bottom(frame) == ["Q", "8", "8"]


def test_replay_counts():
    from vision.detector_opencv import OpenCVDetector
    labels = Path("logs/strategy_review/count_labels.txt")
    if not labels.is_file():
        pytest.skip("local screenshots unavailable")
    cfg = load_config("config")
    detector = OpenCVDetector(cfg.regions, cfg.strategy["vision"])
    for row in labels.read_text().splitlines():
        path, left, right = row.split()
        frame = cv2.imread(path)
        assert detector.classic_count(frame, "left") == int(left), path
        assert detector.classic_count(frame, "right") == int(right), path
    assert detector.classic_count(frame[:500], "left") is None
    assert detector.classic_count(frame * 0, "right") is None


def test_count_conflict_requires_agreement():
    st = GameState()
    assert st.initialize_round(list("X22KKKKJJJJT74444"), "left")
    assert st.record_play("left", ["3"])
    det = SimpleNamespace(left_count=18, right_count=17)
    assert check_remaining(st, (None, 17), det)
    assert check_remaining(st, (19, 17), det)
    assert not check_remaining(st, (18, 17), det)
    assert not st.state_synced
    assert st.num_cards_left["left"] == 19


def test_known_bottom_and_rank_multiplicity():
    st = GameState()
    assert st.initialize_round(list("X22KKKKJJJJT74444"), "right")
    assert not st.lock_bottom_cards_if_needed(["K", "8", "8"])
    assert st.lock_bottom_cards_if_needed(["Q", "8", "8"])
    assert st.record_play("right", ["8"])
    remaining = RemainingCards(st)
    assert remaining.valid
    assert remaining.known["right"] == {12: 1, 8: 1}
    assert not remaining.possible("left", [8, 8, 8])
    assert remaining.possible("right", [8, 8, 8])


def test_rocket_then_unbeatable_two_then_single():
    # Late-game snapshot built directly: record_play validates turn
    # order/beating, so the artificial repeated plays cannot be recorded.
    st = GameState()
    assert st.initialize_round(list("DX2KKKKJJJJT74444"), "left")
    st.my_hand_env = ranks_to_env(list("DX27"))
    st.played_by_seat["me"] = ranks_to_env(list("KKKKJJJJT4444"))
    st.num_cards_left["me"] = 4
    st.played_by_seat["left"] = ranks_to_env(list("AA"))
    st.num_cards_left["left"] = 18
    st.play_history = [PlayEvent("left", st.seat_to_role["left"], [14, 14])]
    assert st.verify_conservation()
    legal = CardRules.generate_legal_moves(st.my_hand_env, [14, 14])
    assert RemainingCards(st).close_with_bomb(st.my_hand_env, legal) is None
    # Other ranks have since been split, so no counter-bomb remains.
    st.played_by_seat["left"] = ranks_to_env(list("AA99"))
    st.num_cards_left["left"] = 16
    st.played_by_seat["right"] = ranks_to_env(list("35689Q2"))
    st.num_cards_left["right"] = 10
    st.play_history = [
        PlayEvent("right", st.seat_to_role["right"], [12]),
        PlayEvent("left", st.seat_to_role["left"], [9, 9]),
    ]
    assert st.verify_conservation()
    router = StrategyRouter({"endgame": {"enabled": False, "max_my_cards": 1}}, object())
    decision = router.decide_play(st)
    assert decision.source == "bomb_finish"
    assert decision.cards_env == [20, 30]
    assert st.record_play("me", decision.cards_ranks)
    assert st.record_play("right", [])
    assert st.record_play("left", [])
    follow = router.decide_play(st)
    assert follow.source == "bomb_followup" and follow.cards_ranks == ["2"]
    assert st.record_play("me", ["2"])
    assert st.record_play("right", [])
    assert st.record_play("left", [])
    assert router.decide_play(st).cards_ranks == ["7"]

def test_last_single_and_pair_guard():
    st = GameState()
    assert st.initialize_round(list("DX22KKKJJJT774444"), "right")
    for cards in ("3333", "5555", "6666", "8888", "99"):
        assert st.record_play("right", list(cards))
        assert st.record_play("left", [])
        if cards != "99":
            assert st.record_play("me", [])
    assert st.num_cards_left["right"] == 2
    remaining = RemainingCards(st)
    assert remaining.valid
    assert remaining.prevent_exit(st, [[], [11, 11], [17, 17]]) == [[17, 17]]
    assert st.record_play("me", [])
    assert st.record_play("right", ["9"])
    assert st.record_play("left", ["10"])
    remaining = RemainingCards(st)
    assert remaining.prevent_exit(st, [[], [11], [17]]) == [[17]]
    assert remaining.prevent_exit(st, [[], [11]]) == [[], [11]]
