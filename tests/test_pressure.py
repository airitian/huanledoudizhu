import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest

from game.card_rules import CardRules
from game.state import GameState
from strategy.bid_double import BidDoubleEvaluator, BidRound
from strategy.control import RemainingCards
from strategy.pressure import landlord_hands, review_pass, should_review
from strategy.router import StrategyRouter
from utils.config_loader import load_config


HAND = list("22AKQQQQ996666333")


def replay(turn):
    state = GameState()
    assert state.initialize_round(HAND, "right")
    for i, (right, left) in enumerate([
        ("555444A7", ""), ("88", "AA"), ("", "TT9988"), ("", "7773"),
        ("JJJ2", ""), ("TT", ""), ("KK", ""),
    ], 1):
        assert state.record_play("right", list(right))
        assert state.record_play("left", list(left))
        if i == turn:
            state.joker_counts = (1, 1)
            return state
        assert state.record_play("me", [])


def test_bid_commit_and_redeal():
    ev = BidDoubleEvaluator(load_config("config").strategy["bid_double"])
    book = BidRound()
    call = {k: SimpleNamespace(confidence=.98) for k in ("call", "no_call")}
    rob = {k: SimpleNamespace(confidence=.98) for k in ("rob", "no_rob")}
    assert book.propose(ev, HAND, call).action == "call"
    assert book.propose(ev, HAND, call).action == "call"  # tap failed
    book.commit(HAND, "call")
    assert book.propose(ev, HAND, call) is None
    assert book.propose(ev, HAND, call | rob) is None
    assert book.propose(ev, HAND, {"rob": rob["rob"]}) is None
    retry = book.propose(ev, HAND, rob)
    assert retry.action == "rob" and "再抢" in retry.reason
    book.commit(HAND, retry.action)
    assert book.propose(ev, HAND, rob) is None
    weak = list("KQJT9988776655443")
    assert book.propose(ev, weak, rob).action == "no_rob"
    assert "再抢" not in book.propose(ev, weak, rob).reason
    rob["rob"].confidence = .65
    assert book.propose(ev, weak, rob) is None


def test_classic_screen_replay():
    from vision.detector_opencv import OpenCVDetector
    root = Path("logs/single_20261220_215657")
    if not root.exists():
        pytest.skip("local screenshots unavailable")
    cfg = load_config("config")
    det = OpenCVDetector(cfg.regions, cfg.strategy["vision"])
    for name, keys in [("f009", {"call", "no_call"}), ("f013", {"rob", "no_rob"}),
                       ("f016", {"rob", "no_rob"}), ("f019", set()), ("f020", set()),
                       ("before06", set())]:
        im = cv2.imread(str(root / (name + ".jpg")))
        buttons = det.detect_buttons_in_roi(im, det.regions.require_box("btn_bar"), det.button_templates)
        assert keys == set(buttons) & {"call", "no_call", "rob", "no_rob"}
        assert all(buttons[k].confidence >= .8 for k in keys)
        if name.startswith("f0") and name != "f020":
            assert det.detect_jokers(im) is None
    for name, expected in [("215657/before07", (1, 1)), ("215657/f064", (0, 0)),
                           ("121000/before01", (1, 0)), ("121758/before01", (0, 1))]:
        frame = cv2.imread("logs/single_20261220_" + name + ".jpg")
        assert det.detect_jokers(frame) == expected
        assert det.detect_jokers(frame[:500]) is None
        assert det.detect_jokers(frame * 0) is None


def test_rocket_public_constraints_and_conflict():
    state = replay(6)
    assert RemainingCards(state).rocket_possible("right")
    state.mingpai_by_seat["left"] = [20]
    assert not RemainingCards(state).rocket_possible("right")
    assert all(20 not in hand for hand in landlord_hands(RemainingCards(state)))
    state.joker_counts = (1, 0)
    assert RemainingCards(state).rocket_possible("right") is None
    assert StrategyRouter({}, object()).decide_play(state).source == "rule_fallback"
    assert state.record_play("me", [])
    assert state.record_play("right", ["4"])  # free lead after two passes
    assert state.record_play("left", ["SJ"])
    assert state.joker_counts is None
    assert not RemainingCards(state).rocket_possible("right")
    assert state.initialize_round(list("X2AKQQQQ996666333"), "right")
    assert not RemainingCards(state).rocket_possible("right")


def test_short_budget_and_unavoidable_rocket():
    state = replay(6)
    rem = RemainingCards(state)
    ranked = [([], .01), ([17, 17], 0.)]
    assert review_pass(state, rem, ranked, time.monotonic() - 1) is None
    state.mingpai_by_seat["right"] = [13, 13, 20, 30]
    assert review_pass(state, RemainingCards(state), ranked, time.monotonic() + 1) is None
    assert not should_review(replay(4), [[], [6]*4])


def test_pressure_real_model_alternative_branches():
    cfg = load_config("config").strategy
    router = StrategyRouter(cfg)
    if not router.engine.is_ready("landlord_up"):
        pytest.skip("local DouZero checkpoint unavailable")
    for turn, count, expected in [(5, 462, [6]*4), (6, 126, [17, 17])]:
        state = replay(turn)
        assert sum(landlord_hands(RemainingCards(state)).values()) == count
        moves = CardRules.generate_legal_moves(state.my_hand_env, state.get_rival_move_env())
        model_action = router.engine.act(state.to_douzero_infoset(), moves)[0]
        result = router.decide_play(state)
        assert CardRules.is_legal_move(result.cards_env, moves)
        if model_action == []:
            assert result.source == "pressure_review" and result.cards_env == expected
        else:
            # The farmer model is configurable. A model-selected cover is already
            # a valid pressure response, so the test keeps checking the router's
            # legality and countdown fast path without fixing one checkpoint's move.
            assert result.cards_env == model_action or result.source == "pressure_review"
        assert router.decide_play(state, countdown_s=3).cards_env in moves
    # teammate_lead_protection disabled by 2026-12-24 ablation (-3.83pp pooled)
    assert router.decide_play(replay(4)).source == "douzero"


def test_cover_big_joker_into_three_aces():
    from scripts.replay_cover import states_for
    state = states_for([12]*3 + [13]*2 + [17]*3)[0]
    state.joker_counts = (0, 0)
    legal = CardRules.generate_legal_moves(state.my_hand_env, [20])
    rem = RemainingCards(state)
    risk, move, last = rem.finish_after_cover(state, legal)
    assert risk == pytest.approx(70 / 1365)
    assert move == [30] and last == [12, 14, 14, 14]

    class Pass:
        name = "pass"
        def is_ready(self, role):
            return True
        def act(self, infoset, legal):
            return [], -.059

    # A revealed hand also activates the randomized endgame solver. Isolate
    # the post-model cover decision being tested here.
    router = StrategyRouter({"cover_finish": True, "endgame": {"enabled": False}}, Pass())
    assert router.decide_play(state).cards_env == [30]
    state.mingpai_by_seat["left"] = [6, 6, 6]
    assert router.decide_play(state).cards_env == []
    state.mingpai_by_seat["left"] = []
    assert state.record_play("me", ["BJ"])
    assert state.record_play("right", [])
    assert state.record_play("left", [])
    assert router.decide_play(state).cards_env == last
