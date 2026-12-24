"""Review a pass when the landlord would regain a free lead immediately."""
from collections import Counter
from itertools import combinations
from math import comb
import random
import time

from game.card_rules import CardRules, TYPE_15_WRONG, can_beat, get_move_type
from strategy.control import bomb


def should_review(state, legal):
    return (state.my_role == "landlord_up" and 3 <= state.num_cards_left["right"] <= 6
            and state.get_last_non_pass_seat() == "right" and [] in legal
            and len(legal) > 1 and bool(state.get_rival_move_env()))


def landlord_hands(remaining):
    """Weight physical copies separately. Share the same deals across candidates."""
    fixed = list(remaining.known["right"].elements())
    free = sorted(remaining.free.elements())
    n = remaining.left["right"] - len(fixed)
    if comb(len(free), n) <= 512:
        draws = combinations(free, n)
    else:
        rng = random.Random(8317)
        draws = (rng.sample(free, n) for _ in range(96))
    return Counter(tuple(sorted(fixed + list(draw))) for draw in draws)


def review_pass(state, remaining, ranked, deadline):
    """Compare legal covers by immediate exit and ability to reply, not a win forecast."""
    if ranked[0][0] or not remaining.valid or remaining.joker_conflict:
        return None
    hand = Counter(state.my_hand_env)
    bombs = {r for r, count in hand.items() if count == 4}
    rocket = {20, 30} <= hand.keys()
    reserve = len(bombs) + int(rocket)
    urgent = remaining.left["right"] <= 4
    worlds = landlord_hands(remaining)
    total = sum(worlds.values())
    # A pass gives a free lead. A rocket followed by a legal last group
    # wins even against a bomb. Do not give any cover credit in those deals.
    live = {}
    exits = 0
    for cards, weight in worlds.items():
        if time.monotonic() >= deadline:
            return None
        if cards[-2:] == (20, 30) and get_move_type(cards[:-2])["type"] != TYPE_15_WRONG:
            continue
        live[cards] = weight
        if get_move_type(cards)["type"] != TYPE_15_WRONG:
            exits += weight
    live_count = sum(live.values())
    if not live or (not urgent and reserve < 2 and exits / total < .08):
        return None

    best = None
    best_value = float("-inf")
    for move, score in ranked[1:]:
        if not move:
            continue
        split = not bomb(move) and (bool(bombs.intersection(move))
                                    or (rocket and max(move) >= 20))
        losses = replies = 0
        for cards, weight in live.items():
            if time.monotonic() >= deadline:
                return None
            if can_beat(cards, move):
                losses += weight
                replies += weight
            elif any(CardRules.generate_legal_moves(cards, move)):
                replies += weight
        blocked = (exits - losses) / total
        control = (live_count - replies) / total
        if blocked <= 0 and (control < .55 or (not urgent and reserve < 2)):
            continue
        # Keep neural ordering within each tactical class. Preserve a complete
        # bomb when an ordinary cover provides comparable protection.
        value = score + .35 * control + 1.5 * blocked - .18 * split - .08 * bomb(move)
        if value > best_value:
            best_value = value
            best = (move, score, control, blocked)
    if best is None or best_value <= ranked[0][1]:
        return None
    move, score, control, blocked = best
    return move, (f"过牌分={ranked[0][1]:.4f} 接牌分={score:.4f} 分配数={total} "
                  f"地主无法接牌占比={control:.1%} 避免直接走完占比={blocked:.1%} "
                  f"地主可能有王炸={remaining.rocket_possible('right')}")
