"""Single-seat paired trials. Baseline and variants share history until their first divergence."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

from game.card_rules import CardRules, env_to_ranks
from scripts.farmer_replay import advance, deal, setup, sim, ROLES
from scripts.validate_down_partner import decide
from strategy.control import RemainingCards
from strategy.partner_finish import partner_options, select_cover


def choices(st, seat, modes):
    legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
    if seat == 2 and st.num_cards_left["right"] <= 2 and sim.ROUTER.exit_guard:
        legal = RemainingCards(st).prevent_exit(st, legal)
    options = partner_options(st, legal)
    if not options:
        return {}
    ranked = sim.ROUTER.predict(st, legal, rank=True)
    moves = {}
    for mode in modes:
        move = select_cover(options, ranked, mode)
        if move:
            if not CardRules.is_legal_move(move, legal):
                raise ValueError(move)
            moves[mode] = (move, options[tuple(move)])
    return moves


def simulate(states, start, seat, modes, row):
    # Split into independent games only at distinct moves. All seats have the
    # same policy except the one being measured. No hidden hands enter choices.
    for turn in range(start, 162):
        st = states[turn % 3]
        dec = decide(states, turn, False, seat)
        if len(dec.cards_env) == len(st.my_hand_env):
            for mode in modes:
                row[mode] = int(turn % 3 != 0)
            return
        if (turn % 3 == seat and dec.source == "teammate_lead_protection"
                and modes != ["base"]):
            alternatives = choices(st, seat, [m for m in modes if m != "base"])
            groups = {}
            for mode, (move, length) in alternatives.items():
                groups.setdefault(tuple(move), []).append(mode)
                if not row.get(mode + "_turn"):
                    row[mode + "_turn"] = turn+1
                    row[mode + "_groups"] = length
                    row[mode + "_mate"] = st.num_cards_left[st.get_last_non_pass_seat()]
                    row[mode + "_ld"] = st.num_cards_left[st.landlord_seat]
                    for key, cards in (("hand", st.my_hand_env), ("rival", st.get_rival_move_env()), ("move", move)):
                        row[mode + "_" + key] = " ".join(env_to_ranks(cards))
            modes = [m for m in modes if m not in alternatives]
            for move, branch in groups.items():
                next_states = deepcopy(states) if modes or len(groups) > 1 else states
                advance(next_states, turn, list(move))
                simulate(next_states, turn+1, seat, branch, row)
            if not modes:
                return
        advance(states, turn, dec.cards_env)
    raise RuntimeError("turn limit")


def compare(job):
    seed, seat, modes = job
    sim.ROUTER.cache = {}
    sim.ROUTER.endgame_solver.sampling_seed = seed
    row = {"seed": seed, "role": ROLES[seat]}
    simulate(deal(seed), 0, seat, ["base", *modes], row)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--deals", type=int, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--roles", nargs="+", choices=("down", "up"), default=["down", "up"])
    p.add_argument("--modes", nargs="+", choices=("one", "model"), default=["one", "model"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    fields = ["seed", "role", "base", *a.modes]
    for mode in a.modes:
        fields.extend(mode+"_"+k for k in ("turn","groups","mate","ld","hand","rival","move"))
    jobs = ((s, ROLES.index(role), a.modes) for s in range(a.seed, a.seed+a.deals) for role in a.roles)
    with a.out.open("x", encoding="utf8", newline="") as f, ProcessPoolExecutor(a.workers, initializer=setup) as pool:
        writer = csv.DictWriter(f, fields, restval=0)
        writer.writeheader()
        wins = {role: dict.fromkeys(["base", *a.modes], 0) for role in a.roles}
        for i, row in enumerate(pool.map(compare, jobs), 1):
            writer.writerow(row)
            for mode in wins[row["role"]]:
                wins[row["role"]][mode] += row[mode]
            if i % 100 == 0 or i == a.deals * len(a.roles):
                f.flush()
                print(i, wins, flush=True)


if __name__ == "__main__":
    main()
