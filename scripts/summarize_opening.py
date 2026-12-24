"""Summarize paired_opening CSVs. Keep opponent profiles separate or specify the mixture being reported."""
import argparse
import csv
from math import sqrt
from pathlib import Path


def load_runs(paths, expected=None):
    seen = set()
    rows = []
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            batch = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)]
        if not batch or (expected is not None and len(batch) != expected):
            raise ValueError(f"{path}: incomplete batch ({len(batch)})")
        for i, row in enumerate(batch):
            seed = row['seed']
            if seed in seen or seed != batch[0]['seed'] + i or row['first'] != seed % 3:
                raise ValueError(f"{path}: duplicate or invalid seed {seed}")
            seen.add(seed)
            for arm in ('old', 'new'):
                n = row[arm + '_redraw']
                if (not 0 <= n < 32 or row[arm + '_seed'] != (seed*32+n if n else seed)
                        or row[arm + '_role'] not in range(3) or row[arm + '_win'] not in (0, 1)):
                    raise ValueError(f"{path}: invalid {arm} branch for {seed}")
            if not changed(row) and row['old_win'] != row['new_win']:
                raise ValueError(f"{path}: inconsistent shared outcome for {seed}")
        rows.extend(batch)
    return rows


def changed(row):
    return row['old_seed'] != row['new_seed'] or row['old_role'] != row['new_role']


def summarize(rows):
    n = len(rows)
    if not n:
        raise ValueError('empty sample')
    old = sum(r['old_win'] for r in rows)
    new = sum(r['new_win'] for r in rows)
    gain = sum(r['new_win'] > r['old_win'] for r in rows)
    loss = sum(r['new_win'] < r['old_win'] for r in rows)
    # One paired difference in {-1, 0, 1} per initial seed, including all redeals.
    delta = (new - old) / n
    ci = None
    if n > 1 and gain + loss:
        half = 1.96 * sqrt(max(0., (gain + loss) / n - delta**2) / (n - 1))
        ci = (100*(delta-half), 100*(delta+half))
    return dict(n=n, old=old, new=new, gain=gain, loss=loss, pp=100*delta, ci=ci,
                old_landlord=sum(r['old_role'] == 0 for r in rows),
                new_landlord=sum(r['new_role'] == 0 for r in rows))


def groups(rows):
    yield 'all', rows
    yield 'changed', [r for r in rows if changed(r)]
    yield 'same_cards_changed_landlord', [r for r in rows if r['old_seed'] == r['new_seed'] and changed(r)]
    yield 'different_deal', [r for r in rows if r['old_seed'] != r['new_seed']]
    for seat in range(3):
        yield f'first_{seat}', [r for r in rows if r['first'] == seat]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', type=Path)
    parser.add_argument('--expected', type=int, help='expected rows per CSV')
    args = parser.parse_args()
    rows = load_runs(args.paths, args.expected)
    for label, subset in groups(rows):
        if subset:
            stats = summarize(subset)
            print(label, f"{stats['old']/len(subset):.2%} -> {stats['new']/len(subset):.2%}", stats)


if __name__ == '__main__':
    main()
