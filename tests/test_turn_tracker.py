from collections import Counter
from pathlib import Path

import cv2
import pytest

from game.card_rules import env_to_ranks
from game.state import GameState
from game.turn_tracker import reconcile_table
from single_game import PendingPlay, ranks, record_new_opponent_plays
from utils.config_loader import load_config
from vision.detector_yolo import YOLODetector


@pytest.fixture(scope="module")
def detector():
    cfg = load_config("config")
    return YOLODetector(cfg.regions, cfg.strategy["vision"])


def frame(folder, name):
    path = Path(f"logs/single_20261220_{folder}/{name}.jpg")
    if not path.exists():
        pytest.skip("Local capture unavailable")
    return cv2.imread(str(path))


def test_tracker_airplane_and_guardrails(detector):
    image = frame("222910", "before01")
    counts = detector.read_classic_tracker(image)
    assert list(counts.values()) == [int(x) for x in "014014444102011"]
    hand = ["BJ"] + list("AAAAKKK755444333")
    state = GameState()
    assert state.initialize_round(hand, "left", list("QQ7"))
    partial = list("887776655")
    full = list("8887776655")
    assert reconcile_table(state, partial, [], (10, 17), counts, None) == (full, [], "repaired")
    assert reconcile_table(state, full, [], (10, 17), counts, None)[2] == "verified"
    assert reconcile_table(state, partial, [], (11, 16), counts, None)[2] == "conflict"
    assert reconcile_table(state, partial, [], (None, 17), counts, None)[2] == "unavailable"
    assert reconcile_table(state, [], [], (10,17), counts, None)[2] == "conflict"
    assert not state.play_history
    image[55:104, 880:921] = 0
    assert detector.read_classic_tracker(image) is None
    assert detector.read_classic_tracker(frame("223844", "f007")) is None


def test_replay_sevens_into_tens(detector):
    st = GameState()
    assert st.initialize_round(["BJ"] + list("AAJ9988866655554333"), "me")
    for action, right in [("3334","JJJ3"), ("","QQQ8"), ("","KKKKAT"), ("","99")]:
        assert st.record_play("me", list(action))
        assert st.record_play("right", list(right))
        assert st.record_play("left", [])
    assert st.record_play("me", list("AA"))
    first = detector.read_classic_tracker(frame("223844", "f071"))
    assert reconcile_table(st, list("7777"), [], (13,1), first, None)[2] == "verified"
    assert st.record_play("right", [])
    assert st.record_play("left", list("7777"))
    assert st.record_play("me", [])
    assert Counter(first) == Counter(env_to_ranks(st.get_unknown_cards_env()))
    second = detector.read_classic_tracker(frame("223844", "before06"))
    assert reconcile_table(st, ["10"]*3 + ["7"], [], (9,1), second, first) == (
        ["10"]*3 + ["6"], [], "repaired")
    assert reconcile_table(st, ["10"]*3 + ["7"], [], (9,1), second, None)[2] == "conflict"
    assert reconcile_table(st, ["10"]*3 + ["7"], [], (9,1), second, second)[2] == "conflict"


def test_unaccepted_play_rechecks_same_table(detector):
    before = frame("223844", "before05")
    selected = frame("223844", "selected05_0")
    confirmed = frame("223844", "confirmed05")
    orig, active, done = map(detector.detect, (before, selected, confirmed))
    assert ranks(orig.right_played) == ["9","9"]
    pending = PendingPlay(before, orig, ["A","A"], 0)
    assert pending.observe(selected, active, .8) == "wait"
    assert pending.observe(selected, active, 1.6) == "retry"
    pending.repeats = 1
    assert pending.observe(selected, active, 3) == "pass"
    assert pending.observe(confirmed, done, 4) == "confirmed"
    pending = PendingPlay(before, orig, ["A","A"], 0)
    assert pending.observe(before, orig, 1.3) == "wait"
    assert pending.observe(before, orig, 2) == "pass"
    active.right_played = []
    assert pending.observe(selected, active, 3) == "wait"
    active.trustee = True
    assert pending.observe(selected, active, 4) == "wait"


def test_opponent_visible_play_is_recorded_once():
    state = GameState()
    assert state.initialize_round(["3"]*3 + ["4"]*3 + ["5"]*3 + ["6"]*3 + ["7"]*3 + ["8"]*2, landlord_seat="right")
    seen = {}
    # Landlord right leads KK, left beats with AA, then it is my turn.
    recorded = record_new_opponent_plays(
        state, ["A", "A"], ["K", "K"], "unavailable", seen, counts=(15, 18))
    assert recorded == [("right", ["K", "K"]), ("left", ["A", "A"])]
    # The cards remain in the play areas while my turn is processed:
    # re-reading the same table must not append the events again.
    assert record_new_opponent_plays(
        state, ["A", "A"], ["K", "K"], "unavailable", seen, counts=(15, 18)) == []
    assert len(state.play_history) == 2
