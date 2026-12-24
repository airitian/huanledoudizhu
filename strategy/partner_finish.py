"""Evaluate taking over a partner lead using only the acting farmer's information."""
from collections import Counter

from game.card_rules import CardRules, TYPE_15_WRONG, get_move_type
from strategy.control import RemainingCards, bomb


def one_group(cards):
    return bool(cards) and get_move_type(cards)["type"] != TYPE_15_WRONG


def can_finish_in_two(cards):
    if one_group(cards):
        return True
    # Every partition has a group containing the lowest card.
    return any(cards[0] in m and one_group(CardRules.subtract_cards(cards, m))
               for m in CardRules.generate_legal_moves(cards, []))


def partner_options(state, legal):
    """Return non-bomb covers and number of groups left, capped at two."""
    if (not state.state_synced or not state.is_teammate_leading()
            or not state.get_rival_move_env() or [] not in legal or len(legal) < 2):
        return {}
    mate = state.get_last_non_pass_seat()
    left = state.num_cards_left[mate]
    hand = state.my_hand_env
    if left <= 2 or len(hand) > 10:
        return {}
    rem = RemainingCards(state)
    if not rem.valid or rem.joker_conflict:
        return {}
    known = list(rem.known[mate].elements())
    if len(known) == left and one_group(known):
        return {}
    counts = Counter(hand)
    reserve = {rank for rank, n in counts.items() if n == 4}
    if 20 in counts and 30 in counts:
        reserve.update((20, 30))
    options = {}
    for move in legal:
        if not move or bomb(move) or reserve.intersection(move):
            continue
        rest = CardRules.subtract_cards(hand, move)
        if not rest:
            continue
        if one_group(rest):
            options[tuple(move)] = 1
        elif left >= 5 and len(rest) <= 7 and can_finish_in_two(rest):
            options[tuple(move)] = 2
    return options


def select_cover(options, ranked, mode):
    """one = force a one-group finish attempt, model = trust only a top-ranked takeover."""
    if not options or not ranked:
        return []
    if mode == "one":
        return next((m for m, _ in ranked if options.get(tuple(m)) == 1), [])
    if mode == "model":
        move = ranked[0][0]
        return move if tuple(move) in options else []
    raise ValueError(mode)
