"""Replay WP deals and change one landlord decision per branch, offline only."""
import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from game.card_rules import CardRules
from scripts import compare_landlord_variants as sim
from scripts.farmer_replay import advance, deal
from strategy.control import bomb


def alternative(state, legal, move, router):
    """Use only public information to rank the opposite choice."""
    if len(move) == len(state.my_hand_env):
        return None
    used = bomb(move)
    if not used and min(state.num_cards_left[s] for s in ("left", "right")) > 5:
        return None
    if not any(bomb(m) != used for m in legal):
        return None
    ranked = router.predict(state, legal, rank=True)
    alt = next(m for m, _ in ranked if bomb(m) != used)
    kind = "rocket" if len(move if used else alt) == 2 else "quad"
    return ("hold_" if used else "try_") + kind, alt


def play(seed, prefix=(), inspect=False, *, states=None):
    if states is None:
        states = deal(seed)
    history, checks = [], {}
    counts = Counter()
    for turn in range(162):
        actor = turn % 3
        st = states[actor]
        legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
        if turn < len(prefix):
            move = prefix[turn]
        else:
            dec = sim.ROUTER.decide_play(st)
            if dec.source == "rule_fallback":
                raise RuntimeError((seed, turn, dec.note))
            move = dec.cards_env
            if inspect and actor == 0:
                result = alternative(st, legal, move, sim.ROUTER)
                if result:
                    tag, alt = result
                    # Inspect every bomb used, and only the last unused opportunity per deal.
                    key = turn if bomb(move) else "last_unused"
                    checks[key] = dict(tag=tag, turn=turn, alt=alt, action=move,
                                       source=dec.source, left=st.num_cards_left.copy())
        if not CardRules.is_legal_move(move, legal):
            raise ValueError((seed, turn, move))
        if bomb(move):
            counts[("landlord_" if not actor else "farmer_") +
                   ("rocket" if len(move) == 2 else "quad")] += 1
        history.append(move)
        if len(move) == len(st.my_hand_env):
            return dict(seed=seed, win=int(actor == 0), history=history,
                        counts=counts, checks=list(checks.values()))
        advance(states, turn, move)
    raise RuntimeError("turn limit")


def replay(item):
    seed, win, turns = item
    sim.ROUTER.cache = {}
    base = play(seed, inspect=True)
    if (base["win"], len(base["history"])) != (win, turns):
        raise ValueError(("baseline mismatch", seed, win, turns, base["win"], len(base["history"])))
    for check in base["checks"]:
        prefix = base["history"][:check["turn"]] + [check["alt"]]
        branch = play(seed, prefix)
        check.update(win=branch["win"], tail=branch["history"][len(prefix):])
    return base


def load_deals(paths):
    seen = set()
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["variant"] != "wp":
                    continue
                seed = int(row["seed"])
                if seed in seen:
                    raise ValueError(("duplicate deal", seed))
                seen.add(seed)
                yield seed, int(row["landlord_win"]), int(row["turns"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    jobs = list(load_deals(args.inputs))
    if not jobs:
        parser.error("No WP deals in input")
    totals, changes = Counter(), Counter()
    with args.out.open("x", encoding="utf8") as stream, ProcessPoolExecutor(
            args.workers, initializer=sim.setup, initargs=("wp",)) as pool:
        for n, row in enumerate(pool.map(replay, jobs, chunksize=4), 1):
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            totals.update(row["counts"])
            for check in row["checks"]:
                changes[check["tag"], check["win"] - row["win"]] += 1
            if n % 100 == 0 or n == len(jobs):
                stream.flush()
                print(n, totals, changes, flush=True)


if __name__ == "__main__":
    main()
