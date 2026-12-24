"""Cross-check the two opponents together at the start of our turn."""
from collections import Counter

from game.card_rules import FULL_DECK_COUNTS, TYPE_15_WRONG, env_to_ranks, get_move_type, ranks_to_env


def reconcile_table(state, left, right, counts, tracker, previous):
    """Return (left, right, status) without mutating history.

    Counts and tracker must be stable across two frames. The tracker describes
    both hands together, so never attribute a joint change to a single player.
    """
    unchanged = (left, right, "unavailable")
    if not state.state_synced or tracker is None or set(tracker) != set(FULL_DECK_COUNTS):
        return unchanged
    if any(not 0 <= n <= FULL_DECK_COUNTS[r] for r, n in tracker.items()):
        return unchanged
    if None in counts or sum(counts) != sum(tracker.values()):
        return unchanged
    pool = Counter(env_to_ranks(state.get_unknown_cards_env()))
    now = Counter(tracker)
    drops = [state.num_cards_left[s] - n for s, n in zip(("left", "right"), counts)]
    conflict = (left, right, "conflict")
    if min(drops) < 0 or now - pool:
        return conflict
    diff = pool - now
    if drops == [len(left), len(right)] and diff == Counter(left + right):
        return left, right, "verified"
    if drops.count(0) != 1 or sum(drops) != sum(diff.values()):
        return conflict
    active = 0 if drops[0] else 1
    cards = [left, right]
    if cards[1-active] or not cards[active]:
        return conflict
    # Only restore a missing printed rank or correct one misread glyph. Do
    # not manufacture a whole missing play or change an unverified baseline.
    visual = Counter(cards[active])
    if sum((diff - visual).values()) != 1 or sum((visual - diff).values()) > 1:
        return conflict
    if previous is None and (state.play_history or visual - diff):
        return conflict
    if previous is not None and Counter(previous) != pool:
        return conflict
    recovered = ranks_to_env(list(diff.elements()))
    if get_move_type(recovered)["type"] == TYPE_15_WRONG:
        return conflict
    cards[active] = env_to_ranks(recovered)[::-1]
    return cards[0], cards[1], "repaired"
