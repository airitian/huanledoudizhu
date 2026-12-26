from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest

from game.card_rules import CardRules, ranks_to_env
from game.state import GameState, PlayEvent
from single_game import ranks, record_pass, turn_matches_ledger
from strategy.router import StrategyRouter


class TakeSingle:
    name = "test"

    def is_ready(self, role):
        return True

    def act(self, infoset, legal):
        return [20], 1.0


def test_team_control_and_landlord_still_to_act():
    router = StrategyRouter({"endgame": {"enabled": False}, "teammate_protection": True}, TakeSingle())
    st = GameState()
    hand = ["SJ"] + list("22KKKKJJJJT74444")
    assert st.initialize_round(hand, "left")
    for seat, move in [("left", "3"), ("me", "JJJJ"), ("right", ""), ("left", ""),
                       ("me", "T"), ("right", "2"), ("left", "")]:
        assert st.record_play(seat, list(move))
    decision = router.decide_play(st)
    assert decision.source == "teammate_lead_protection" and not decision.cards_env

    assert st.initialize_round(hand, "right")
    assert st.record_play("right", ["3"])
    assert st.record_play("left", ["2"])
    assert not router.decide_play(st).cards_env
    st.num_cards_left["right"] = 1
    assert router.decide_play(st).cards_ranks == ["SJ"]
    st.mark_desync("test")
    assert router.decide_play(st).source == "rule_fallback"


def test_finish_over_teammate():
    st = GameState()
    assert st.initialize_round(["SJ"] + list("22KKKKJJJJT74444"), "right")
    # A late-game snapshot with a single joker remaining.
    st.my_hand_env = [20]
    st.num_cards_left["me"] = 1
    st.played_by_seat["me"] = [4]*4 + [7, 10] + [11]*4 + [13]*4 + [17]*2
    assert st.record_play("right", ["2"])
    assert st.record_play("left", [])
    decision = StrategyRouter({}, TakeSingle()).decide_play(st)
    assert decision.source == "finish" and decision.cards_ranks == ["SJ"]


def snapshot(hand, my_played, right_move, left_move):
    """Late-game snapshot built directly (record_play now validates turn
    order and beating, so artificial repeated plays cannot be recorded).
    Landlord is right; history ends right -> left, so it is my turn."""
    st = GameState()
    assert st.initialize_round(hand, "right")
    played = ranks_to_env(list(my_played))
    st.my_hand_env = CardRules.subtract_cards(st.my_hand_env, played)
    st.played_by_seat["me"] = played
    st.num_cards_left["me"] = len(st.my_hand_env)
    for seat, move in (("right", right_move), ("left", left_move)):
        env = ranks_to_env(list(move))
        st.played_by_seat[seat] = env
        st.num_cards_left[seat] -= len(env)
        st.play_history.append(PlayEvent(seat, st.seat_to_role[seat], env))
    assert st.verify_conservation()
    return st


def test_two_turn_finish_requires_unbeatable_control():
    st = snapshot(list("DX22KKKKJJJJT7444"), "KKKKJJJJ4447T", "5", "6")
    router = StrategyRouter({"endgame": {"enabled": False}, "teammate_protection": True}, TakeSingle())
    decision = router.decide_play(st)
    assert decision.source == "two_turn_finish"
    assert decision.cards_ranks == ["SJ", "BJ"]

    # A four-of-a-kind is not safe as long as both jokers remain unaccounted for.
    st = snapshot(list("22KKKKJJJJT744443"), "KKKKJJJJT73", "5", "6")
    assert router.decide_play(st).source == "teammate_lead_protection"

def test_occlusion_and_failed_selection():
    st = GameState()
    hand = ["BJ", "SJ"] + list("222AAAAKKQQ9977")
    assert st.initialize_round(hand, "left")
    # Snapshot: I already played AAAA earlier; landlord left is to act.
    clear = ["BJ", "SJ"] + list("222KKQQ9977")
    st.my_hand_env = ranks_to_env(clear)
    st.played_by_seat["me"] = [14] * 4
    st.num_cards_left["me"] = len(clear)
    assert not turn_matches_ledger(st, ["BJ"] + list("2KKQQ9977"), [], [], {"play"})
    assert turn_matches_ledger(st, clear, [], [], {"play"})
    # Stale opponent areas on a free lead do not contradict the ledger.
    assert turn_matches_ledger(st, clear, ["2"], ["3"], {"play"})
    assert not turn_matches_ledger(st, clear, [], [], {"play", "pass"})
    assert turn_matches_ledger(st, clear, ["2"], [], {"play", "pass"})
    assert st.record_play("left", ["3"])
    bot = SimpleNamespace(_round_initialized=True, state=st)
    record_pass(bot, False)
    assert len(st.play_history) == 1
    record_pass(bot, True)
    assert len(st.play_history) == 2 and st.play_history[-1].cards_env == []

def test_misread_three_and_low_confidence_two():
    from utils.config_loader import load_config
    from vision.detector_yolo import YOLODetector

    first = Path("logs/single_20261220_124415")
    other = Path("logs/single_20261220_131919/before04.jpg")
    if not (first.is_dir() and other.is_file()):
        pytest.skip("local replay frames unavailable")
    cfg = load_config("config")
    detector = YOLODetector(cfg.regions, cfg.strategy["vision"])
    before = detector.detect(cv2.imread(str(first / "before01.jpg")))
    after = detector.detect(cv2.imread(str(first / "before02.jpg")))
    expected = ["BJ", "SJ"] + list("AAAA86665444433")
    assert ranks(before.my_hand) == expected
    expected.remove("8")
    assert ranks(after.my_hand) == expected
    result = detector.detect(cv2.imread(str(other)))
    assert ranks(result.left_played) == ["2"] and not result.right_played
