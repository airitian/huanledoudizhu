from types import SimpleNamespace

import pytest

from game.card_rules import CardRules, env_to_ranks
from scripts import paired_opening as opening, trial_wp_bid as trial
from scripts.farmer_replay import deal
from scripts.summarize_opening import load_runs, summarize
from strategy.bid_double import BidDoubleEvaluator, opening_bid
from utils.config_loader import load_config


def test_auction_boundaries_and_order():
    auction = opening.auction
    assert auction([.10, .20, .20], 0, .10) is None
    assert auction([.20, .20, .20], 0, .20) is None
    assert auction([.20, .20, .20], 0, .10) == 0
    assert auction([.15, .21, .20], 1, .10) == 1
    assert auction([.40, .21, .20], 1, .10) == 0
    assert auction([.50, .40, .41], 0, .10) == 2
    assert auction([.51, .40, .41], 0, .10) == 0
    assert auction([.40, .51, .41], 1, .10) == 1
    assert auction([.11, .35, .20], 0, .10, 'active') == 1
    assert auction([.11, .45, .20], 0, .10, 'tight') == 0


def test_redeal_rotation_and_shared_result(monkeypatch):
    cards = {30: [0, 0, 0], 961: [.25, .25, .25]}
    monkeypatch.setattr(opening, 'hand_scores', cards.__getitem__)
    calls = []
    monkeypatch.setattr(opening, 'outcome', lambda *args: calls.append(args) or 1)
    assert opening.compare(30) == (30, 0, 961, 1, 1, 961, 1, 1, 1, 1)
    assert calls == [(961, 1)]
    cards[30] = [.15, 0, 0]
    assert opening.compare(30) == (30, 0, 961, 1, 1, 30, 0, 0, 1, 1)
    assert calls[1:] == [(961, 1), (30, 0)]
    monkeypatch.setattr(opening, 'hand_scores', lambda seed: [0]*3)
    with pytest.raises(RuntimeError, match='too many redeals'):
        opening.select_deal(30, 0, .10)


def test_rotations_preserve_hands_and_correct_team(monkeypatch):
    seed = 1410000
    original = deal(seed)
    bottom = original[0].bottom_cards_env
    hands = [s.my_hand_env for s in original]
    hands[0] = CardRules.subtract_cards(hands[0], bottom)
    assert trial.hand_scores(seed) == [trial.compute_classic_hand_ev(h) for h in hands]
    monkeypatch.setattr(trial.sim, 'ROUTER', SimpleNamespace())

    def fake_play(seed, *, states):
        for offset, st in enumerate(states):
            expected = hands[(landlord + offset) % 3] + (bottom if offset == 0 else [])
            assert sorted(st.my_hand_env) == sorted(expected)
            assert st.bottom_cards_env == bottom
            assert st.my_role == ('landlord', 'landlord_down', 'landlord_up')[offset]
        return {'win': landlord_won}

    monkeypatch.setattr(trial, 'play', fake_play)
    for landlord in range(3):
        for landlord_won in (0, 1):
            assert trial.outcome(seed, landlord) == (landlord_won if landlord == 0 else 1-landlord_won)


def test_summary_checks_shared_results_and_duplicates(tmp_path):
    path = tmp_path / 'pairs.csv'
    header = 'seed,first,old_seed,old_role,old_redraw,new_seed,new_role,new_redraw,old_win,new_win\n'
    path.write_text(header + '30,0,30,1,0,30,0,0,0,1\n31,1,31,2,0,31,2,0,1,1\n')
    stats = summarize(load_runs([path], expected=2))
    assert (stats['gain'], stats['loss'], stats['pp']) == (1, 0, 50.)
    assert stats['ci'] == pytest.approx((-48., 148.))
    with pytest.raises(ValueError, match='duplicate'):
        load_runs([path, path])
    with pytest.raises(ValueError, match='incomplete'):
        load_runs([path], expected=3)
    path.write_text(header + '30,0,30,1,0,30,1,0,0,1\n')
    with pytest.raises(ValueError, match='inconsistent'):
        load_runs([path])


def test_marginal_hand_uses_configured_first_call_only():
    state = deal(1410000)[0]
    hand = env_to_ranks(CardRules.subtract_cards(state.my_hand_env, state.bottom_cards_env))[::-1]
    old_gate = BidDoubleEvaluator(dict(
        load_config('config').strategy['bid_double'], call_threshold=.20))
    configured = BidDoubleEvaluator(load_config('config').strategy['bid_double'])
    assert (configured.call_th, configured.rob_th, configured.rerob_th) == (.00, .40, .50)
    buttons = {k: SimpleNamespace(confidence=.98) for k in ('call', 'no_call')}
    assert opening_bid(old_gate, hand, buttons).action == 'no_call'
    decision = opening_bid(configured, hand, buttons)
    assert decision.score == .1225 and decision.action == 'call'
    assert configured.decide_bid(hand, someone_called=True).action == 'no_rob'
    assert configured.decide_bid(hand, someone_called=True, i_already_called=True).action == 'no_rob'
