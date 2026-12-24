from pathlib import Path
import pytest
import cv2


def test_second_round_replay():
    """Replay actions taken on the phone, even when the offline recommendation differs."""
    root = Path("logs")
    early = root / "single_20261220_120408"
    late = root / "single_20261220_120510"
    if not (early.exists() and late.exists()):
        pytest.skip("Local second game frames unavailable")
    from main import DouZeroMobileBot
    from utils.config_loader import load_config
    from game.card_rules import CardRules

    b = DouZeroMobileBot(load_config("config"), dry_run=True)
    cases = [(early, "f019", ["J"], ["A"]), (early, "f023", ["SJ"], []),
             (late, "f000", list("99933"), []), (late, "f007", list("AAA22"), []),
             (late, "f012", list("5555"), [])]
    for i, (folder, stem, right, left) in enumerate(cases):
        frame = cv2.imread(str(folder / (stem + ".jpg")))
        d = b.detector.detect(frame)
        hand = [c.rank for c in d.my_hand]
        got = [c.rank for c in d.right_played], [c.rank for c in d.left_played]
        print(stem, d.landlord_seat, hand, got, flush=True)
        assert d.landlord_seat == "right"
        assert hand == ["BJ","2","2","Q","Q","Q","Q","J","10","10","9","8","8","8","8","4","4"]
        assert got == (right, left)
        if i == 0:
            assert b.state.initialize_round(hand, d.landlord_seat)
        assert b.state.record_play("right", got[0])
        assert b.state.record_play("left", got[1])
        decision, _ = b._decide_play(None)
        print(stem, decision.source, decision.cards_ranks, flush=True)
        if i == 0:
            # 队友 A 已压地主 J，地主还剩 19 张，保留队友的牌权。
            assert decision.source == "teammate_lead_protection"
            assert decision.cards_env == []
        else:
            assert decision.source == "douzero"
        legal = CardRules.generate_legal_moves(b.state.my_hand_env, b.state.get_rival_move_env())
        assert CardRules.is_legal_move(decision.cards_env,legal)
        assert b.state.record_play("me", [])
