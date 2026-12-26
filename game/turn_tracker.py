"""Cross-check the two opponents together at the start of our turn.

Opponent actions are recorded in true turn order (me -> right -> left),
including passes. An empty or unchanged play area is NOT by itself a
pass: a pass is only inferred when turn state proves the seat acted --
it is now my turn, a later seat's proven play shows the turn moved on,
the remaining-card count is unchanged while the trick moved on, or the
visible area is the seat's stale previous play facing a rival trick.
"""
from collections import Counter

from game.card_rules import (
    FULL_DECK_COUNTS, TYPE_15_WRONG, can_beat, env_to_ranks, get_move_type,
    ranks_to_env,
)

SEAT_ORDER = ("me", "right", "left")


def reconcile_table(state, left, right, counts, tracker, previous):
    """Return (left_action, right_action, status) without mutating history.

    The returned pair is the action each opponent took since my last
    turn (``[]`` = pass), not necessarily what their play area shows:
    a passer may still display their previous play, so a seat whose
    remaining count did not drop is a pass whatever its area shows.
    Counts and tracker must be stable across two frames. The tracker
    describes both hands together, so never attribute a joint change
    to a single player.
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
    cards = [left, right]
    # Every seat that dropped cards shows exactly those cards, and the
    # tracker diff is exactly their union: verified. Seats with no drop
    # passed, even if their area still shows a stale previous play.
    active_visible = [c for c, d in zip(cards, drops) if d > 0]
    if (all(d == 0 or d == len(c) for c, d in zip(cards, drops))
            and diff == Counter([r for c in active_visible for r in c])):
        actions = [list(c) if d > 0 else [] for c, d in zip(cards, drops)]
        return actions[0], actions[1], "verified"
    if drops.count(0) != 1 or sum(drops) != sum(diff.values()):
        return conflict
    active = 0 if drops[0] else 1
    if not cards[active]:
        return conflict
    # Only restore a missing printed rank or correct one misread glyph. Do
    # not manufacture a whole missing play or change an unverified baseline.
    # The other seat passed; its area may be empty or stale.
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
    actions = [[], []]
    actions[active] = env_to_ranks(recovered)[::-1]
    return actions[0], actions[1], "repaired"


def _next_seat(seat):
    return SEAT_ORDER[(SEAT_ORDER.index(seat) + 1) % len(SEAT_ORDER)]


def record_opponent_turns(state, left, right, counts=(None, None), last_seen=None,
                          *, my_turn=False, status="verified", actions=None,
                          tracker_counts=None, confirmed=()):
    """Record opponent actions since the last recorded event, in turn order.

    ``left``/``right`` are the visible play areas, ``counts`` the observed
    remaining counts (left, right). ``actions`` optionally carries
    tracker-reconciled actions per seat (from reconcile_table). ``last_seen``
    persists per-seat dedup signatures across calls:
    ``(visible_area_tuple, remaining_count, history_len)`` captured when
    that seat's action was recorded, so the same visible cards replayed
    in a later round (history advanced, count dropped) are a new event,
    while a stale area facing a rival trick is a pass.

    A pass is committed only when the seat is proven to have acted:
    ``my_turn`` (my play buttons are up, so every opponent before me has
    acted), reconciled ``actions``, or a later seat's proven play in the
    same sweep. In waiting frames with no such proof, nothing is guessed
    from an empty area. Returns the list of (seat, action_ranks) recorded.
    """
    if status == "conflict":
        return []
    if state.play_history and any(n == 0 for n in state.num_cards_left.values()):
        return []  # someone went out; no further opponent turns exist
    if last_seen is None:
        last_seen = {}
    start = state.expected_next_seat()
    if start is None or start == "me":
        return []
    seats = []
    seat = start
    while seat != "me":
        seats.append(seat)
        seat = _next_seat(seat)

    visible = {"left": list(left), "right": list(right)}
    count_map = {"left": counts[0], "right": counts[1]}
    _, trick = state.trick_to_beat()
    # Passes already recorded against this trick: one more pass closes
    # it and the next seat leads freely.
    passes = 0
    if trick:
        for ev in reversed(state.play_history):
            if ev.cards_env:
                break
            passes += 1
    ledger = dict(state.num_cards_left)
    candidates = []  # (seat, action, proven_play, observed_count, delegate)
    incomplete = False

    def conflict(reason):
        # Waiting frames may be mid-animation (count already dropped,
        # area not settled): wait for a settled frame instead of
        # desyncing the whole round. At my turn the table must be
        # consistent, so a conflict there is a real desync.
        if my_turn or actions is not None:
            state.mark_desync(reason)
        return []

    for seat in seats:
        vis = visible[seat]
        cnt = count_map[seat]
        drop = ledger[seat] - cnt if cnt is not None else None
        proven = False
        delegate = False
        if actions is not None and seat in actions:
            action = list(actions[seat])
            proven = bool(action)
            if drop is not None and len(action) != drop:
                return conflict(f"对手({seat})对账动作 {action} 与余牌变化 {drop} 不符")
        elif drop is not None:
            if drop < 0:
                return conflict(f"对手({seat})余牌增加: 账本 {ledger[seat]}, 观测 {cnt}")
            if drop == 0:
                action = []  # count unchanged: pass, area may be stale
            else:
                action = list(vis)
                proven = True  # count drop proves a play of `drop` cards
                if len(vis) != drop:
                    if tracker_counts is not None:
                        delegate = True  # record_play arbitrates visual vs tracker
                    else:
                        return conflict(
                            f"对手({seat})余牌减少 {drop} 张但出牌区为 {vis}, 无法确认牌面")
        else:
            sig = last_seen.get(seat)
            last_area = tuple(sig[0]) if sig else ()
            changed = tuple(vis) != last_area
            if vis and changed:
                action = list(vis)
                proven = seat in confirmed
            elif trick is not None and not trick:
                # Free lead: a pass is impossible, so a visible area (even
                # unchanged -- an identical replay) must be the lead.
                if vis:
                    action = list(vis)
                    proven = True
                elif my_turn:
                    return conflict(f"对手({seat})自由领出但出牌区为空, 牌面被遮挡或漏检")
                else:
                    incomplete = True
                    break
            else:
                action = []  # empty / stale area facing a rival trick: pass candidate

        if delegate:
            trick = None  # final cards unknown until record_play arbitrates
        elif trick is not None:
            try:
                env = ranks_to_env(action)
            except ValueError:
                return conflict(f"对手({seat})牌面点数非法: {action}")
            if not can_beat(env, trick):
                if not my_turn and drop is None and seat not in confirmed:
                    # Unconfirmed waiting frame (animation / stale area):
                    # wait for proof instead of guessing or desyncing.
                    incomplete = True
                    break
                return conflict(
                    f"对手({seat})动作 {action} 与当前牌权 {trick} 不符, "
                    "出牌区残留或识别错误")
            if env:
                trick = env
                passes = 0
            else:
                passes += 1
                if passes >= 2:
                    trick = []  # trick closed; next seat leads freely
                    passes = 0
        candidates.append((seat, action, proven, cnt, delegate))
        ledger[seat] -= drop if delegate else len(action)

    if incomplete and my_turn:
        return conflict("轮到我方但对手动作无法确认 (出牌区为空或未压过牌权)")
    if my_turn or actions is not None:
        commit = candidates if not incomplete else []
    else:
        # Waiting: commit only up to the last proven play; passes before
        # it are proven by the turn having moved past them.
        last_proven = max((i for i, c in enumerate(candidates) if c[2]), default=-1)
        commit = candidates[:last_proven + 1]

    recorded = []
    for seat, action, _proven, cnt, _delegate in commit:
        source = "tracker_diff" if status == "repaired" and action else (
            "visual" if action else "inferred_pass")
        if not state.record_play(seat, action, observed_remaining=cnt,
                                 new_tracker_counts=tracker_counts, source=source):
            break
        # Dedup signature: area + remaining count + history length at the
        # moment this seat's action was recorded (audit item 3).
        last_seen[seat] = (tuple(visible[seat]), state.num_cards_left[seat],
                           len(state.play_history))
        recorded.append((seat, list(action)))
    return recorded
