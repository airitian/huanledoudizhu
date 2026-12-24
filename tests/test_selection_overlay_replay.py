from pathlib import Path

import cv2
import pytest


def test_five_bomb_and_unbeatable_sevens():
    from single_game import ranks
    from vision.detector_yolo import YOLODetector
    from utils.config_loader import load_config
    from game.state import GameState
    root = Path("logs/single_20261220_223844")
    if not root.is_dir():
        pytest.skip("local screenshots unavailable")
    cfg = load_config("config")
    detector = YOLODetector(cfg.regions, cfg.strategy["vision"])
    def read(name):
        return detector.detect(cv2.imread(str(root / (name + ".jpg"))))
    state = GameState()
    d = read("before01")
    assert ranks(d.my_hand) == ["BJ"] + list("AAJ9988866655554333")
    assert state.initialize_round(ranks(d.my_hand), "me")
    for action, right in [("3334", "JJJ3"), ("", "QQQ8"), ("", "KKKKAT"), ("", "99")]:
        assert state.record_play("me", list(action))
        assert state.record_play("right", list(right))
        assert state.record_play("left", [])
    assert state.record_play("me", list("AA"))
    # The bomb is already on the table in f066, but our turn has not begun.
    assert "no_afford" not in read("f066").buttons
    for name in ("f071", "f076"):
        d = read(name)
        assert set(d.buttons) == {"no_afford"}
        assert ranks(d.left_played) == list("7777")
    assert state.record_play("right", [])
    assert state.record_play("left", ranks(d.left_played))
    assert state.record_play("me", [])
    d = read("before06")
    assert "no_afford" not in d.buttons
    assert ranks(d.my_hand) == ["BJ"] + list("J998886665555")
    assert state.record_play("right", [])
    assert state.record_play("left", ranks(d.left_played))
    assert state.state_synced and state.num_cards_left == {"left": 9, "right": 1, "me": 14}


def test_airplane_and_extra_pair_replay():
    from single_game import ranks, shifted_indices, next_touch
    from vision.detector_yolo import YOLODetector
    from utils.config_loader import load_config
    from game.state import GameState

    root = Path("logs/single_20261220_222910")
    if not root.is_dir():
        pytest.skip("local screenshots unavailable")
    cfg = load_config("config")
    det = YOLODetector(cfg.regions, cfg.strategy["vision"])
    for name in ("f017", "f018", "before01"):
        d = det.detect(cv2.imread(str(root / (name + ".jpg"))))
        assert ranks(d.left_played) == list("8887776655")
        state = GameState()
        assert state.initialize_round(ranks(d.my_hand), "left", list("QQ7"))
        assert state.record_play("left", ranks(d.left_played))
        assert state.state_synced and state.num_cards_left["left"] == 10
    before = cv2.imread(str(root / "before03.jpg"))
    after = cv2.imread(str(root / "selected03_1.jpg"))
    hand = det.detect(before).my_hand
    target = list("4455AAAA")
    raised = shifted_indices(before, after, hand)
    assert [hand[i].rank for i in raised] == list("554433")
    assert hand[next_touch(hand, target, [])[0]].rank == "A"
    for _ in range(2):
        index, undo = next_touch(hand, target, raised)
        assert undo and hand[index].rank == "3"
        raised.remove(index)
    for _ in range(4):
        index, undo = next_touch(hand, target, raised)
        assert not undo and hand[index].rank == "A"
        raised.append(index)
    assert next_touch(hand, target, raised) is None


def test_single_card_selection_survives_one_occluded_unrelated_rank():
    from main import DouZeroMobileBot
    from utils.config_loader import load_config
    from single_game import verified_selection

    root = Path("logs/single_20261220_125214")
    if not root.is_dir():
        pytest.skip("local replay screenshots unavailable")
    before = cv2.imread(str(root / "before04.jpg"))
    after = cv2.imread(str(root / "selected04_0.jpg"))
    assert before is not None and after is not None
    bot = DouZeroMobileBot(load_config("config"), dry_run=True)
    original = bot.detector.detect(before)
    checked = bot.detector.detect(after)
    assert len(original.my_hand) - len(checked.my_hand) == 1
    assert verified_selection(before, after, original, checked, ["7"]) == ["7"]
    assert verified_selection(before, after, original, checked, ["9"]) is None


def test_pair_selection_progress_survives_one_false_extra_rank():
    from main import DouZeroMobileBot
    from utils.config_loader import load_config
    from single_game import selection_progress_indices, verified_selection

    root = Path("logs/single_20261220_131919")
    if not root.is_dir():
        pytest.skip("local replay screenshots unavailable")
    before = cv2.imread(str(root / "before05.jpg"))
    after = cv2.imread(str(root / "selected05_0.jpg"))
    assert before is not None and after is not None
    bot = DouZeroMobileBot(load_config("config"), dry_run=True)
    original = bot.detector.detect(before)
    checked = bot.detector.detect(after)
    progress = selection_progress_indices(before, after, original, checked, ["K", "K"])
    assert progress is not None and len(progress) == 1
    assert [original.my_hand[i].rank for i in progress] == ["K"]
    assert verified_selection(before, after, original, checked, ["K", "K"]) is None
