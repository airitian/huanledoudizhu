"""Fine-tune one WP LSTM on completed self-play games, without changing deployment."""
import argparse
import json
import math
from itertools import groupby
from pathlib import Path

import numpy as np
import torch

from game.card_rules import ranks_to_env
from scripts.prepare_assets import WP, digest
from strategy.douzero_models import FarmerLstmModel, LandlordLstmModel, encode_douzero_obs


def samples(path, role):
    previous = -1
    with path.open(encoding='utf8') as fh:
        rows = (json.loads(line) for line in fh)
        for seed, group in groupby(rows, key=lambda r: r['seed']):
            game = list(group)
            last = game[-1]
            if (seed <= previous or len(last['chosen_action']) != len(last['infoset']['player_hand_cards'])
                    or not last['chosen_action']):
                raise ValueError(f'Out of order or incomplete deal {seed}')
            previous = seed
            landlord_won = last['role'] == 'landlord'
            for turn, r in enumerate(game):
                target = 1 if (r['role'] == 'landlord') == landlord_won else -1
                info = r['infoset']
                if (r['turn'] != turn or r['role'] != ('landlord', 'landlord_down', 'landlord_up')[turn % 3]
                        or info['player_position'] != r['role'] or not info['state_synced']
                        or r['winner_role'] != ('landlord' if landlord_won else 'farmer')
                        or r['role_return'] != target or r['chosen_action'] not in r['legal_actions']):
                    raise ValueError(f'Invalid record {seed=} {turn=}')
                if r['role'] == role:
                    z, x = encode_douzero_obs(info, [ranks_to_env(r['chosen_action'])])
                    yield seed, z[0], x[0], target


def train_epoch(model, optimizer, args):
    total = count = steps = 0
    low = high = None
    batch = []

    def update():
        z, x, y = zip(*batch)
        z = torch.as_tensor(np.stack(z), device=args.device)
        x = torch.as_tensor(np.stack(x), device=args.device)
        y = torch.tensor(y, device=args.device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        pred = model(z, x, return_value=True)['values'].flatten()
        loss = torch.nn.functional.mse_loss(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        return loss.item() * len(batch)

    for seed, z, x, y in samples(args.data, args.role):
        if low is None:
            low = seed
        high = seed
        batch.append((z, x, y))
        count += 1
        if len(batch) == args.batch_size:
            total += update()
            steps += 1
            batch.clear()
    if batch:
        total += update()
        steps += 1
    if not count:
        raise ValueError('No samples for this role')
    return dict(samples=count, steps=steps, mse=total/count, first_seed=low, last_seed=high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', choices=WP, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New experiment folder')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('Expected positive epochs, batch size and finite learning rate')
    torch.set_num_threads(1)
    base = Path('models/douzero_official/douzero_WP') / (args.role + '.ckpt')
    if digest(base) != WP[args.role]:
        raise ValueError('WP baseline mismatch. Run python -m scripts.prepare_assets --check')
    model = LandlordLstmModel() if args.role == 'landlord' else FarmerLstmModel()
    model.load_state_dict(torch.load(base, map_location='cpu', weights_only=True))
    model.to(args.device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=False)
    history = []
    for epoch in range(args.epochs):
        metrics = train_epoch(model, optimizer, args)
        history.append(metrics)
        print(epoch+1, metrics, flush=True)
    dest = args.out / (args.role + '.ckpt')
    torch.save(model.cpu().state_dict(), dest)
    report = dict(role=args.role, base_sha256=WP[args.role], data_sha256=digest(args.data),
                  candidate_sha256=digest(dest), device=args.device, lr=args.lr,
                  batch_size=args.batch_size, epochs=history, torch=str(torch.__version__))
    (args.out / 'training.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
