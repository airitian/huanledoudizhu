"""Conservative offline reranking of close DouZero candidates.

The model remains the primary policy. This module only changes a move when the
leading candidates are close in value and a public-state safety signal is clear.
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

from game.card_rules import CardRules, TYPE_15_WRONG, TYPE_4_BOMB, TYPE_5_KING_BOMB, get_move_type


def _is_bomb(move: Sequence[int]) -> bool:
    return get_move_type(move)["type"] in (TYPE_4_BOMB, TYPE_5_KING_BOMB)


def _hand_units(cards: Sequence[int]) -> int:
    """Cheap lower-ish estimate of how many turns the remaining hand needs."""
    counts = Counter(cards)
    units = 0
    for n in counts.values():
        units += 1 if n >= 3 else n
    # Reward adjacent same-shape groups without attempting full decomposition.
    for width, need in ((3, 2), (2, 2), (1, 5)):
        ranks = sorted(r for r, n in counts.items() if n >= need and r < 17)
        run = 0
        for rank in ranks + [None]:
            if rank is not None and (run == 0 or rank == prev + 1):
                run += 1
            else:
                if run >= width:
                    units -= max(0, run - width + 1)
                run = 1 if rank is not None else 0
            prev = rank
    return max(1, units)


def choose_ranked_action(state, ranked, *, margin=0.012, max_candidates=6):
    """Return one ranked action, changing the model choice only on a close tie."""
    if not ranked:
        return None
    best_move, best_score = ranked[0]
    if len(ranked) < 2 or float(best_score) - float(ranked[1][1]) > margin:
        return best_move, float(best_score), "model_clear_lead"
    candidates = ranked[:max_candidates]
    rival = state.get_rival_move_env()
    defending = bool(rival)
    role = state.my_role
    opp_left = min(state.num_cards_left.get("left", 17), state.num_cards_left.get("right", 17))
    scored = []
    for move, model_score in candidates:
        move = list(move)
        info = get_move_type(move)
        rest = CardRules.subtract_cards(state.my_hand_env, move) if move else list(state.my_hand_env)
        if rest and info["type"] == TYPE_15_WRONG:
            continue
        units = _hand_units(rest)
        bomb_penalty = 0.0
        if _is_bomb(move) and len(rest) > 0:
            bomb_penalty = 0.35
        # On defense, preserve the smallest legal answer unless an opponent is
        # nearly out. Against a 1-2 card threat, spend the least costly stopper.
        if defending:
            size_pref = -0.015 * len(move)
            threat_bonus = 0.10 * int(opp_left <= 2 and bool(move))
        else:
            size_pref = 0.025 * len(move)
            threat_bonus = 0.0
        teammate_guard = 0.08 if role in ("landlord_up", "landlord_down") and state.is_teammate_leading() and not move else 0.0
        shape = -0.055 * units
        # Keep DouZero's value dominant. Utility only breaks close ties.
        utility = shape + size_pref + threat_bonus + teammate_guard - bomb_penalty
        scored.append((float(model_score) + utility, move, float(model_score), utility))
    if not scored:
        return best_move, float(best_score), "model_no_safe_candidate"
    chosen = max(scored, key=lambda x: x[0])
    reason = "rerank_close_tie" if chosen[1] != list(best_move) else "model_close_tie_kept"
    return chosen[1], chosen[2], reason
