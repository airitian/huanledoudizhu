import json
import pytest

from scripts.evaluate_wp import check_range
from scripts.train_wp import samples
from scripts.farmer_replay import deal
from game.card_rules import env_to_ranks


def test_evaluation_seed_boundaries():
    history = [dict(first_seed=20, last_seed=39)]
    check_range(history, 15, 5)
    check_range(history, 40, 10)
    for start, n in [(15, 6), (39, 1), (10, 50)]:
        with pytest.raises(ValueError, match='overlap'):
            check_range(history, start, n)


def test_farmers_share_returns_even_if_seat_zero_lost(tmp_path):
    states = deal(2100000)
    rows = []
    for turn, state in enumerate(states):
        info = state.to_douzero_infoset()
        action = env_to_ranks(info['player_hand_cards'][:1])
        if turn == 2:
            info['player_hand_cards'] = info['player_hand_cards'][:1]
        rows.append(dict(seed=2100000, turn=turn, role=state.my_role, infoset=info,
                         winner_role='farmer', game_result=0, chosen_action=action,
                         legal_actions=[action], role_return=-1 if turn == 0 else 1))
    data = tmp_path / 'train.jsonl'
    data.write_text('\n'.join(map(json.dumps, rows)))
    for role in ('landlord', 'landlord_down', 'landlord_up'):
        (seed, z, x, target), = list(samples(data, role))
        assert seed == 2100000 and z.shape == (5, 162)
        assert x.shape == ((373,) if role == 'landlord' else (484,))
        assert target == (-1 if role == 'landlord' else 1)
    rows[1]['role_return'] = -1
    data.write_text('\n'.join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match='Invalid record'):
        list(samples(data, 'landlord_down'))
    data.write_text(json.dumps(rows[0]))
    with pytest.raises(ValueError, match='incomplete'):
        list(samples(data, 'landlord'))
