from pathlib import Path

import cv2
import pytest


def test_fourth_round_selection_and_confirmed_submissions():
    from main import DouZeroMobileBot
    from utils.config_loader import load_config
    from single_game import ranks, shifted_indices, verified_selection

    root = Path("logs/single_20261220_121758")
    if not root.is_dir():
        pytest.skip("local fourth match screenshots unavailable")

    bot = DouZeroMobileBot(load_config("config"), dry_run=True)
    for turn, target in ((3, ["J"]), (4, ["BJ"]), (5, ["8"])):
        before = cv2.imread(str(root / f"before{turn:02}.jpg"))
        selected = cv2.imread(str(root / f"selected{turn:02}_0.jpg"))
        confirmed = cv2.imread(str(root / f"confirmed{turn:02}.jpg"))
        assert before is not None and selected is not None and confirmed is not None
        state = bot.detector.detect(before)
        selected_state = bot.detector.detect(selected)
        assert verified_selection(before, selected, state, selected_state, target) == target
        confirmed_state = bot.detector.detect(confirmed)
        assert len(confirmed_state.my_hand) == len(state.my_hand) - 1
        assert target[0] not in ranks(confirmed_state.my_hand) or ranks(confirmed_state.my_hand).count(target[0]) == ranks(state.my_hand).count(target[0]) - 1

    before = cv2.imread(str(root / "before07.jpg"))
    selected = cv2.imread(str(root / "selected07_0.jpg"))
    assert before is not None and selected is not None
    state = bot.detector.detect(before)
    selected_state = bot.detector.detect(selected)
    assert verified_selection(before, selected, state, selected_state, ["Q"] * 4) is None
    assert verified_selection(before, selected, state, selected_state, ["Q"] * 2) == ["Q"] * 2
    indices = shifted_indices(before, selected, state.my_hand)
    assert indices is not None and len(indices) == 2

    before = cv2.imread(str(root / "before01.jpg"))
    selected = cv2.imread(str(root / "selected01_0.jpg"))
    state = bot.detector.detect(before)
    assert shifted_indices(before, selected, state.my_hand) is not None
    assert len(shifted_indices(before, selected, state.my_hand)) < 4
