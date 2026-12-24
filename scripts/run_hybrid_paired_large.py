from __future__ import annotations
import argparse, csv, time
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import scripts.compare_hybrid_router as m
VARIANT = ""

def init_worker(variant):
    global VARIANT
    VARIANT = variant
    m.setup(variant)

def worker(seed):
    return m.play((seed, VARIANT))

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--deals', type=int, default=600)
    p.add_argument('--seed', type=int, default=1120000)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--out', default='logs/hybrid_wp_router_paired_large.csv')
    a = p.parse_args()
    by = {}
    started = time.time()
    for variant in ('current', 'hybrid_wp'):
        with ProcessPoolExecutor(a.workers, initializer=init_worker, initargs=(variant,)) as pool:
            for seed, wins, turns in pool.map(worker, range(a.seed, a.seed + a.deals), chunksize=2):
                by.setdefault(seed, {})[variant] = (wins, turns)
        print(variant, 'done', flush=True)
    with open(a.out, 'w', newline='', encoding='utf8') as f:
        out = csv.writer(f)
        out.writerow(['seed','current','hybrid_wp','current_turns','hybrid_wp_turns'])
        for seed in sorted(by):
            out.writerow([seed, by[seed]['current'][0], by[seed]['hybrid_wp'][0], by[seed]['current'][1], by[seed]['hybrid_wp'][1]])
    counts = Counter((v['current'][0], v['hybrid_wp'][0]) for v in by.values())
    current = sum(v['current'][0] for v in by.values())
    hybrid = sum(v['hybrid_wp'][0] for v in by.values())
    print('pair_counts', counts)
    print('current', current, len(by), round(current / max(1, len(by)), 4))
    print('hybrid_wp', hybrid, len(by), round(hybrid / max(1, len(by)), 4))
    print('elapsed_sec', round(time.time() - started, 1))

if __name__ == '__main__':
    main()
