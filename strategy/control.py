"""Short closing lines and immediate threats using only public information."""
from collections import Counter
from math import comb

from game.card_rules import (
    CardRules, MovesGenerator, TYPE_4_BOMB, TYPE_5_KING_BOMB, TYPE_15_WRONG, get_move_type, can_beat,
)


def bomb(move):
    return len(move) in (2, 4) and get_move_type(move)["type"] in (TYPE_4_BOMB, TYPE_5_KING_BOMB)


class RemainingCards:
    """An upper bound for each seat, never a guess at either private hand."""

    def __init__(self, state):
        self.left = state.num_cards_left.copy()
        self.pool = state.get_unknown_cards_env()
        self.known = {s: Counter(state.mingpai_by_seat.get(s, [])) for s in ("left", "right")}
        ld = state.landlord_seat
        if ld in self.known and state.bottom_cards_locked:
            # For repeated ranks, assume played copies may have come from the bottom.
            self.known[ld] |= Counter(state.bottom_cards_env) - Counter(state.played_by_seat[ld])
        self.free = Counter(self.pool) - self.known["left"] - self.known["right"]
        self.valid = (state.state_synced and len(self.pool) == self.left["left"] + self.left["right"]
                      and not (self.known["left"] + self.known["right"] - Counter(self.pool))
                      and all(sum(v.values()) <= self.left[s] for s, v in self.known.items()))
        # A partial screen reading never replaces the 15-rank ledger.
        self.jokers = state.joker_counts
        self.joker_conflict = (self.jokers is not None and
                               self.jokers != (self.pool.count(30), self.pool.count(20)))

    def rocket_possible(self, seat):
        if not self.valid or self.joker_conflict:
            return None
        return self.possible(seat, [20, 30])

    def possible(self, seat, move):
        """Can one seat hold the whole move after accounting for both known subsets?"""
        need = Counter(move) - self.known[seat]
        return (sum(need.values()) + sum(self.known[seat].values()) <= self.left[seat]
                and not (need - self.free))

    def unbeatable(self, move):
        return self.valid and not any(
            reply and any(self.possible(s, reply) for s in self.known)
            for reply in CardRules.generate_legal_moves(self.pool, move)
        )

    def counter_bomb_risk(self, seat, move):
        """Uniform-deal upper bound. Reject the line if a normal reply is possible."""
        if not self.valid or self.joker_conflict:
            return None
        slots = self.left[seat] - sum(self.known[seat].values())
        unseen = sum(self.free.values())
        risk = 0.
        for reply in CardRules.generate_legal_moves(self.pool, move):
            if not reply or not self.possible(seat, reply):
                continue
            if not bomb(reply):
                return None
            # A quad or rocket needs every outstanding copy of its ranks.
            n = sum((Counter(reply) - self.known[seat]).values())
            risk += comb(slots, n) / comb(unseen, n)
        return min(1., risk)

    def finish_after_cover(self, state, legal):
        """As a farmer, take the landlord's lead if only an unlikely bomb can stop us."""
        if (state.my_role not in ("landlord_up", "landlord_down")
                or state.get_last_non_pass_seat() != state.landlord_seat
                or not state.get_rival_move_env() or len(state.my_hand_env) > 9):
            return None
        options = []
        for move in legal:
            if not move or bomb(move):
                continue
            rest = CardRules.subtract_cards(state.my_hand_env, move)
            if not rest or get_move_type(rest)["type"] == TYPE_15_WRONG:
                continue
            risk = self.counter_bomb_risk(state.landlord_seat, move)
            if risk is not None and risk <= .10:
                options.append((risk, move, rest))
        return min(options) if options else None

    def close_with_bomb(self, hand, legal):
        """Bomb, optional unanswerable follow-up, then a legal final hand."""
        for first in legal:
            if not bomb(first) or not self.unbeatable(first):
                continue
            rest = CardRules.subtract_cards(hand, first)
            if rest and get_move_type(rest)["type"] != TYPE_15_WRONG:
                return [first, rest]
            if not rest or len(rest) > 10:
                continue
            for second in CardRules.generate_legal_moves(rest, []):
                last = CardRules.subtract_cards(rest, second)
                if (last and get_move_type(last)["type"] != TYPE_15_WRONG
                        and self.unbeatable(second)):
                    return [first, second, last]
        return None

    def prevent_exit(self, state, legal):
        """Only screen moves when the landlord acts immediately after us."""
        if not self.valid or state.my_role != "landlord_up" or self.left["right"] not in (1, 2):
            return legal
        rival = state.get_rival_move_env()
        gen = MovesGenerator(self.pool)
        candidates = gen.gen_singles() if self.left["right"] == 1 else gen.gen_pairs() + gen.gen_king_bomb()
        exits = [m for m in candidates if self.possible("right", m)]
        if not exits:
            return legal
        safe = []
        for move in legal:
            if not move and not state.is_teammate_leading():
                continue  # 两家都过，地主可直接领出
            if not any(can_beat(exit_move, move or rival) for exit_move in exits):
                safe.append(move)
        return safe or legal
