"""Compare one trained WP role against its baseline using fixed roles on unseen deals."""
import argparse
import copy
import csv
import json
import math
from pathlib import Path

import torch

from game.card_rules import CardRules
from scripts.farmer_replay import advance, deal
from scripts.prepare_assets import WP, digest
from strategy.engine_adapter import DouZeroAdapter


def check_range(history, seed, games):
    if games < 1 or seed < 0:
        raise ValueError('Invalid evaluation range')
    for epoch in history:
        if epoch['first_seed'] < seed + games and seed <= epoch['last_seed']:
            raise ValueError('Evaluation and training seeds overlap')


def play(engine, seed, role):
    states = deal(seed)
    for turn in range(162):
        state = states[turn % 3]
        legal = CardRules.generate_legal_moves(state.my_hand_env, state.get_rival_move_env())
        action, _ = engine.act(state.to_douzero_infoset(), legal)
        if not CardRules.is_legal_move(action, legal):
            raise ValueError((seed, turn, action))
        if len(action) == len(state.my_hand_env):
            return int((turn % 3 == 0) == (role == 'landlord'))
        advance(states, turn, action)
    raise RuntimeError(('turn limit', seed))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--games', type=int, required=True)
    args = ap.parse_args()
    report = json.loads((args.run / 'training.json').read_text(encoding='utf8'))
    check_range(report['epochs'], args.seed, args.games)
    role = report['role']
    if role not in WP or report['base_sha256'] != WP[role]:
        raise ValueError('Unexpected baseline or role')
    weights = args.run / (role + '.ckpt')
    paths = {r: f'models/douzero_official/douzero_WP/{r}.ckpt' for r in WP}
    if digest(weights) != report['candidate_sha256'] or any(digest(Path(paths[r])) != WP[r] for r in WP):
        raise ValueError('Checkpoint mismatch')
    baseline = DouZeroAdapter(paths, device='cpu')
    if baseline.load_errors:
        raise RuntimeError(baseline.load_errors)
    candidate = copy.copy(baseline)
    candidate.models = baseline.models.copy()
    candidate.models[role] = copy.deepcopy(baseline.models[role])
    candidate.models[role].load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    out = args.run / f'paired_{args.seed}_{args.games}.csv'
    old = new = gain = loss = 0
    with out.open('x', newline='', encoding='utf8') as fh:
        writer = csv.writer(fh)
        writer.writerow(['seed', 'role', 'baseline_win', 'candidate_win'])
        for seed in range(args.seed, args.seed + args.games):
            a, b = play(baseline, seed, role), play(candidate, seed, role)
            writer.writerow([seed, role, a, b])
            old += a
            new += b
            gain += b > a
            loss += b < a
            if (seed - args.seed + 1) % 100 == 0:
                fh.flush()
                print(seed - args.seed + 1, old, new, flush=True)
    n = args.games
    delta = (new-old)/n
    ci = None
    if n > 1 and min(gain, loss) >= 10:
        half = 1.96 * math.sqrt(((gain+loss)/n - delta**2)/(n-1))
        ci = [100*(delta-half), 100*(delta+half)]
    result = dict(role=role, seed=args.seed, games=n, baseline_wins=old, candidate_wins=new,
                  gain=gain, loss=loss, delta_pp=100*delta, approximate_ci95_pp=ci,
                  candidate_sha256=report['candidate_sha256'])
    with out.with_suffix('.json').open('x', encoding='utf8') as fh:
        json.dump(result, fh, indent=2)
    print(result)


if __name__ == '__main__':
    main()
