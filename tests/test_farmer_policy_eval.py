import time

import pytest

from game.state import GameState
from scripts.compare_hybrid_router import model_paths
from scripts.farmer_replay import advance, deal
from strategy.router import StrategyRouter


def test_model_comparison_keeps_one_landlord_and_two_distinct_farmer_pairs():
    old, wp = model_paths("current"), model_paths("hybrid_wp")
    assert old["landlord"] == wp["landlord"]
    for role in ("landlord_down", "landlord_up"):
        assert old[role].endswith("resnet_" + role + ".ckpt")
        assert wp[role].endswith("douzero_WP/" + role + ".ckpt")
    with pytest.raises(ValueError):
        model_paths("unknown")


class PartnerEngine:
    name = "test"

    def __init__(self, move):
        self.move = move

    def is_ready(self, role):
        return True

    def act(self, infoset, legal):
        assert self.move in legal
        return self.move, 0.3


def partner_state(role):
    st = GameState()
    assert st.initialize_round(["SJ"] + list("22KKKKJJJJT74444"), "left" if role == "down" else "right")
    plays = [("left", "3"), ("me", ""), ("right", "A"), ("left", "")] if role == "down" else [
        ("right", "3"), ("left", "A")]
    for seat, move in plays:
        assert st.record_play(seat, list(move))
    return st


@pytest.mark.parametrize("role,other", [("down", "up"), ("up", "down")])
def test_partner_review_is_seat_specific_and_respects_time(role, other):
    st = partner_state(role)
    cfg = {"endgame": {"enabled": False}, "teammate_protection": True, other + "_partner_review": True}
    assert StrategyRouter(cfg, PartnerEngine([20])).decide_play(st).source == "teammate_lead_protection"
    cfg[role + "_partner_review"] = True
    router = StrategyRouter(cfg, PartnerEngine([20]))
    assert router.decide_play(st).cards_env == [20]
    assert router.decide_play(st, deadline=time.monotonic()).source == "teammate_lead_protection"
    assert StrategyRouter(cfg, PartnerEngine([])).decide_play(st).cards_env == []


def test_fixed_deal_and_public_history_replay():
    states = deal(1140000)
    assert [st.my_role for st in states] == ["landlord", "landlord_down", "landlord_up"]
    for turn, move in enumerate(([4, 4], [7, 7], [])):
        advance(states, turn, move)
    assert all(st.state_synced and st.total_cards_left() == 50 for st in states)
    assert states[0].get_rival_move_env() == [7, 7]
