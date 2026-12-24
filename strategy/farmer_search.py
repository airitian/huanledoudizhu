"""Low-latency farmer candidate search.

This is an offline/experimental layer. It evaluates one public-information
continuation after the model has ranked the legal actions. It never invents an
opponent hand and never changes a clear model lead.
"""
from __future__ import annotations
from collections import Counter
from typing import Sequence
from game.card_rules import CardRules, TYPE_15_WRONG, get_move_type
from strategy.control import bomb


def _units(cards: Sequence[int]) -> int:
    counts = Counter(cards)
    units = sum(1 if n >= 3 else n for n in counts.values())
    ranks = sorted(r for r, n in counts.items() if n and r < 17)
    run = 0
    prev = None
    for rank in ranks + [None]:
        if rank is not None and (prev is None or rank == prev + 1):
            run += 1
        else:
            if run >= 5:
                units -= run - 4
            run = 1 if rank is not None else 0
        prev = rank
    return max(1, units)


def _future_exit_score(rest: Sequence[int]) -> float:
    if not rest:
        return 1.0
    if get_move_type(rest)["type"] != TYPE_15_WRONG:
        return 0.85
    legal = CardRules.generate_legal_moves(rest, [])
    if not legal:
        return 0.0
    best = 0.0
    for move in legal:
        left = CardRules.subtract_cards(rest, move)
        if not left:
            value = 1.0
        elif get_move_type(left)["type"] != TYPE_15_WRONG:
            value = 0.75
        else:
            value = min(0.65, len(move) / max(1, len(rest)) + 0.15)
        best = max(best, value)
    return best


def choose_short_line(state, ranked, *, margin: float = 0.008, max_candidates: int = 8):
    """Return ``(move, score, reason)`` for a close farmer decision.

    The model remains authoritative when its best score is clear. The search
    only uses the public unknown-card pool to estimate whether a defensive move
    preserves control, then evaluates the next own lead from the remaining hand.
    """
    if not ranked:
        return None
    best_move, best_score = ranked[0]
    if state.my_role not in ("landlord_up", "landlord_down"):
        return best_move, float(best_score), "model_non_farmer"
    if len(ranked) < 2 or float(best_score) - float(ranked[1][1]) > margin:
        return best_move, float(best_score), "model_clear_lead"

    rival = state.get_rival_move_env()
    defending = bool(rival)
    teammate_lead = state.is_teammate_leading()
    urgent = (state.my_role == "landlord_down"
              and state.get_last_non_pass_seat() == state.landlord_seat
              and state.num_cards_left.get(state.landlord_seat, 17) <= 4)
    unknown = state.get_unknown_cards_env()
    scored = []
    for move, model_score in ranked[:max_candidates]:
        move = list(move)
        rest = CardRules.subtract_cards(state.my_hand_env, move) if move else list(state.my_hand_env)
        if rest and get_move_type(rest)["type"] == TYPE_15_WRONG:
            continue
        utility = -0.025 * _units(rest) + 0.04 * _future_exit_score(rest)
        if teammate_lead:
            utility += 0.035 if not move else -0.055
        if urgent and not move:
            utility -= 0.16
        if defending and move:
            # Fewer public replies means a better chance of retaining control.
            replies = CardRules.generate_legal_moves(unknown, move)
            utility -= min(0.08, 0.008 * len(replies))
        if bomb(move) and rest:
            utility -= 0.05
        scored.append((float(model_score) + utility, move, float(model_score), utility))
    if not scored:
        return best_move, float(best_score), "model_no_safe_candidate"
    chosen = max(scored, key=lambda item: item[0])
    reason = "short_line_search" if chosen[1] != list(best_move) else "model_close_tie_kept"
    return chosen[1], chosen[2], reason
