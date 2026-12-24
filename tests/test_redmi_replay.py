from pathlib import Path
import cv2
import pytest


def test_redmi_single_game_replay():
    """Never connect or click. Only process the local frames from one real game."""
    first = Path("logs/single_20261220_115603")
    last = Path("logs/single_20261220_115728")
    if not first.exists() or not last.exists():
        pytest.skip("local game capture unavailable")
    from main import DouZeroMobileBot
    from utils.config_loader import load_config
    b = DouZeroMobileBot(load_config("config"), dry_run=True)

    def read(folder, stem):
        return b.detector.detect(cv2.imread(str(folder / (stem + ".jpg"))))

    def selection(d):
        return [v.rank for v in b.executor.detect_selected_cards(
            d.my_hand, d.frame_size[1], b.executor.card_selected_offset_y,
            b.executor.selected_offset_factor)]

    for stem in ("f009", "f013", "f014"):
        d = read(first, stem)
        assert [c.rank for c in d.my_hand][:2] == ["BJ", "SJ"]
        assert len(d.my_hand) == 17
    assert read(first, "f023").landlord_seat == "unknown"
    for stem in ("f051", "f057", "f067", "f075"):
        d = read(first, stem)
        assert d.landlord_seat == "left", stem
        assert len(d.my_hand) == 17
        if stem == "f057":
            assert b.state.initialize_round([v.rank for v in d.my_hand], "left")
            assert [v.rank for v in d.left_played] == ["8"]
            assert b.state.record_play("left", ["8"])
            decision, _ = b._decide_play(None)
            print("replay", decision.source, decision.cards_ranks)
            assert decision.source == "douzero"
    assert not selection(read(last, "f014"))
    for stem in ("selected01", "f022", "f032"):
        assert selection(read(last, stem)) == ["4"]
    assert "continue" in read(last, "end").buttons
