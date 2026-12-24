from types import SimpleNamespace

import pytest

from scripts.replay_landlord_bombs import alternative, load_deals
from scripts.farmer_replay import advance, deal
from strategy.router import StrategyRouter

BLOCK_PREFIX = [
    [3], [], [10], [], [], [11], [], [], [12],
    [], [], [3, 3, 5, 5, 8, 8, 8, 9, 9, 9], [], [], [12],
    [17], [14, 14, 14, 14], [], [], [4], [], [10], [], [17], [], [], [6],
]


class Ranked:
    def predict(self, state, legal, rank):
        assert rank
        return [(m, 0.) for m in legal]


def test_alternatives_distinguish_pairs_quads_and_rockets():
    state = SimpleNamespace(my_hand_env=[3,3,5,5,5,5,20,30], num_cards_left={"left": 4, "right": 7})
    pair, quad, rocket = [3,3], [5]*4, [20,30]
    legal = [pair, quad, rocket, []]
    assert alternative(state, legal, pair, Ranked()) == ("try_quad", quad)
    assert alternative(state, legal, quad, Ranked()) == ("hold_quad", pair)
    assert alternative(state, legal, rocket, Ranked()) == ("hold_rocket", pair)
    assert alternative(state, [pair, []], pair, Ranked()) is None
    state.my_hand_env = rocket
    assert alternative(state, [rocket, []], rocket, Ranked()) is None


def test_load_only_wp_and_reject_duplicate_deals(tmp_path):
    path = tmp_path / "deals.csv"
    path.write_text("variant,seed,landlord_win,turns,bombs\ncurrent,3,0,21,4\nwp,3,1,22,6\n")
    assert list(load_deals([path])) == [(3, 1, 22)]
    with pytest.raises(ValueError, match="duplicate"):
        list(load_deals([path, path]))


def test_block_last_is_opt_in_and_only_overrides_a_pass():
    from game.card_rules import CardRules

    class PassFirst:
        name = "test"

        def is_ready(self, role):
            return True

        def act(self, info, legal):
            return [], 1.

        def rank_actions(self, info, legal):
            return [([], 1.)] + [(m, 0.) for m in legal if m]

    from game.state import GameState
    from strategy.control import RemainingCards
    state = GameState()
    assert state.initialize_round(list("33445566778899TTJJQQ"), "me")
    assert state.record_play("me", ["3"])
    assert state.record_play("right", ["4"])
    assert state.record_play("left", [])
    router = StrategyRouter({"endgame": {"enabled": False}}, PassFirst())
    router.landlord_block_last = True
    assert router.decide_play(state).cards_env == []
    # Rebuild a complete history from a real deal with one farmer on a single.
    states = deal(1250028)
    for turn, move in enumerate(BLOCK_PREFIX):
        advance(states, turn, move)
    state = states[0]
    assert RemainingCards(state).valid and state.num_cards_left["left"] == 1
    assert state.get_last_non_pass_seat() == "left"
    decision = router.decide_play(state)
    assert decision.note.startswith("landlord_block_last ")
    assert decision.cards_env in CardRules.generate_legal_moves(state.my_hand_env, [6])
    assert decision.cards_env
    assert StrategyRouter({}, PassFirst()).decide_play(state).cards_env == []
