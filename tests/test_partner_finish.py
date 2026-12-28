from types import SimpleNamespace

import pytest

from game.card_rules import CardRules
from strategy.endgame_solver import EndgameSolver
from strategy.partner_finish import can_finish_in_two, one_group, partner_options, select_cover


def snapshot(hand, mate_cards, rival, *, exposed=False):
    pool = mate_cards + [11, 12, 13, 14]
    st = SimpleNamespace(
        state_synced=True, is_teammate_leading=lambda: True, get_rival_move_env=lambda: rival,
        get_last_non_pass_seat=lambda: "right", landlord_seat="left", bottom_cards_locked=False,
        my_hand_env=hand, num_cards_left={"me": len(hand), "left": 4, "right": len(mate_cards)},
        joker_counts=None, get_unknown_cards_env=lambda: pool,
        mingpai_by_seat={"right": mate_cards if exposed else []})
    return st, CardRules.generate_legal_moves(hand, rival)


def test_take_pair_then_triple_single():
    st, legal = snapshot([7,7,7,9,9,14], [3,4,5,6,8,10,12], [4,4])
    opts = partner_options(st, legal)
    assert opts[(9,9)] == 1
    ranked = [([], 0.4), ([9,9], 0.3)]
    assert select_cover(opts, ranked, "one") == [9,9]
    assert not select_cover(opts, ranked, "model")
    assert select_cover(opts, ranked[::-1], "model") == [9,9]

    st.state_synced = False
    assert not partner_options(st, legal)


def test_take_single_then_pair_and_triple_single():
    st, legal = snapshot([11,12,12,13,13,13,17], [3,4,5,6,8,10,12], [6])
    opts = partner_options(st, legal)
    assert opts[(17,)] == 2
    assert not select_cover(opts, [([17], 1)], "one")
    assert select_cover(opts, [([17], 1)], "model") == [17]
    assert not one_group([])
    assert not can_finish_in_two([3,5,7])
    assert can_finish_in_two([3,3,4,4,5,5,7])


@pytest.mark.parametrize("cards,shown", [([12], False), ([9,9], False), ([6,6,6,10], True)])
def test_leave_partner_in_control(cards, shown):
    st, legal = snapshot([7,7,7,9,9,14], cards, [4,4], exposed=shown)
    assert not partner_options(st, legal)


def test_joker_conflict_and_bomb_reserves():
    st, legal = snapshot([7,7,7,7,9,9,20,30], [3,4,5,6,8,10], [4])
    assert not any(7 in opt or 20 in opt or 30 in opt for opt in partner_options(st, legal))
    st, legal = snapshot([7,7,7,9,9,14], [3,4,5,6,8,10,12], [4,4])
    st.joker_counts = (1, 1)
    assert not partner_options(st, legal)


def test_solver_can_replay_the_same_allocations():
    args = ("landlord_down", [3,4], {"landlord":3, "landlord_up":3, "landlord_down":2},
            [5,6,7,8,9,10], {"landlord":[5]})
    first = EndgameSolver(sampling_seed=0)._sample_worlds(*args)
    assert first and first == EndgameSolver(sampling_seed=0)._sample_worlds(*args)
    assert all(5 in w["landlord"] for w in first)
    assert first != EndgameSolver(sampling_seed=1)._sample_worlds(*args)
    assert EndgameSolver().sampling_seed is None


def last_card_state():
    from scripts.farmer_replay import advance, deal
    states = deal(1140226)
    history = [
        [6,7,8,9,10,11], [7,8,9,10,11,12], [], [], [4], [], [17], [30], [], [],
        [8], [], [20], [], [], [3,4,5,6,7,8], [], [], [13,13], [], [17,17], [], [],
        [7], [], [], [5], [], [], [3,3,3,4,4], [], [], [10,10,11,11,12,12], [], [], [14], [],
    ]
    for i, m in enumerate(history):
        advance(states, i, m)
    return states


def test_last_card_guard_wins_without_search():
    from scripts.farmer_replay import advance
    from strategy.router import StrategyRouter
    from utils.config_loader import load_config
    states = last_card_state()
    cfg=dict(load_config("config").strategy); cfg.update(partner_last_card=True, teammate_protection=True)
    router = StrategyRouter(cfg, object())
    decision = router.decide_play(states[1])
    assert decision.source == "partner_last_card" and decision.cards_env == []
    advance(states, 37, decision.cards_env)
    assert not states[2].get_rival_move_env()
    assert router.decide_play(states[2]).cards_env == [12]


def test_guard_must_see_landlord_pass_and_trust_ledger():
    from strategy.router import StrategyRouter
    router = StrategyRouter({"partner_last_card": True, "endgame": {"enabled": False}}, object())
    st = last_card_state()[1]
    st.play_history.pop()
    assert router.decide_play(st).source == "teammate_lead_protection"
    st = last_card_state()[1]
    st.mark_desync("missing play")
    assert router.decide_play(st).source == "rule_fallback"
    st = last_card_state()[1]
    st.joker_counts = (1, 1)
    assert router.decide_play(st).source == "rule_fallback"


def test_own_immediate_finish_still_first():
    from strategy.router import StrategyRouter
    st = last_card_state()[1]
    for rank in st.my_hand_env[:-1]:
        st.played_by_seat["me"].append(rank)
    st.my_hand_env = [17]
    st.num_cards_left["me"] = 1
    assert st.verify_conservation()
    dec = StrategyRouter({"partner_last_card": True}, object()).decide_play(st)
    assert dec.source == "finish" and dec.cards_env == [17]
