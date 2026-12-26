"""Regression tests for the 2026-12-26 audit fixes (8 items)."""
import logging
from types import SimpleNamespace

from game.state import GameState
from game.turn_tracker import reconcile_table, record_opponent_turns
from single_game import DecisionRetry, fallback_lead, record_new_opponent_plays
from strategy.bid_double import BidDoubleEvaluator
from strategy.rule_fallback import choose_rule_move
from vision.detector_yolo import YOLODetector
from vision.types import CardInstance

HAND17 = ["3"] * 4 + ["4"] * 4 + ["5"] * 4 + ["6"] * 4 + ["7"]


def make_state(landlord="left", hand=None):
    st = GameState()
    assert st.initialize_round(hand or HAND17, landlord)
    return st


# --- 1. Opponent pass enters history; partner_last_card can trigger ---

def test_opponent_pass_recorded_and_partner_last_triggers():
    from scripts.farmer_replay import advance, deal
    from strategy.router import StrategyRouter
    from utils.config_loader import load_config

    # Full last-card history from test_partner_finish, minus its final
    # two events (right plays [14], landlord left passes), which the
    # recorder must now infer from the table instead.
    history = [
        [6,7,8,9,10,11], [7,8,9,10,11,12], [], [], [4], [], [17], [30], [], [],
        [8], [], [20], [], [], [3,4,5,6,7,8], [], [], [13,13], [], [17,17], [], [],
        [7], [], [], [5], [], [], [3,3,3,4,4], [], [], [10,10,11,11,12,12], [], [],
    ]
    for stale_left in ([], ["K", "K"]):  # landlord's last play was KK
        states = deal(1140226)
        for i, move in enumerate(history):
            advance(states, i, move)
        st = states[1]  # me = landlord_down, teammate right, landlord left
        assert st.expected_next_seat() == "right"
        assert st.num_cards_left["right"] == 2
        # Right plays A (last-but-one card), landlord left passes: left
        # count unchanged, area empty or still showing the stale play.
        recorded = record_opponent_turns(
            st, stale_left, ["A"],
            counts=(st.num_cards_left["left"], 1),
            last_seen={}, my_turn=True)
        assert recorded == [("right", ["A"]), ("left", [])]
        info = st.to_douzero_infoset()
        assert info["card_play_action_seq"][-2:] == [[14], []]
        assert info["last_move_dict"]["landlord"] == []  # pass overwrites
        router = StrategyRouter(load_config("config").strategy, object())
        decision = router.decide_play(st)
        assert decision.source == "partner_last_card" and decision.cards_env == []


def test_empty_area_is_not_a_pass_until_turn_proves_it():
    st = make_state("left")
    assert st.record_play("left", ["K"])
    assert st.record_play("me", [])
    seen = {}
    # Waiting frame: right area empty, count unchanged -- right may not
    # have acted yet, so nothing is recorded.
    assert record_opponent_turns(
        st, ["K"], [], counts=(19, 17), last_seen=seen, my_turn=False) == []
    assert len(st.play_history) == 2
    # Left's new play (count drop) proves right acted: right pass is
    # recorded first, then left's play, in turn order.
    recorded = record_opponent_turns(
        st, ["A", "A"], [], counts=(17, 17), last_seen=seen, my_turn=False)
    assert recorded == [("right", []), ("left", ["A", "A"])]
    assert [ev.seat for ev in st.play_history] == ["left", "me", "right", "left"]


def test_waiting_conflict_waits_instead_of_desync():
    st = make_state("left")
    assert st.record_play("left", ["K"])
    assert st.record_play("me", [])
    # Mid-animation waiting frame: right count dropped but area unsettled.
    assert record_opponent_turns(
        st, ["K"], ["9", "9"], counts=(19, 16), last_seen={},
        my_turn=False) == []
    assert st.state_synced and len(st.play_history) == 2
    # The same inconsistency at my turn is a real desync.
    assert record_opponent_turns(
        st, ["K"], ["9", "9"], counts=(19, 16), last_seen={},
        my_turn=True) == []
    assert not st.state_synced


def test_reconcile_stale_passer_area_is_verified_pass():
    st = make_state("right")  # right landlord leads, then left, then me
    tracker = {r: 4 for r in
               ("3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2")}
    tracker.update({"SJ": 1, "BJ": 1})
    # My hand holds 3333 4444 5555 6666 7, so opponents hold the rest.
    for r in ("3", "4", "5", "6"):
        tracker[r] = 0
    tracker["7"] = 3
    # Right played 99 (tracker drops two 9s); left passed but still
    # shows a stale KK area.
    tracker["9"] = 2
    left, right, status = reconcile_table(
        st, ["K", "K"], ["9", "9"], (17, 18), tracker, None)
    assert status == "verified"
    assert left == [] and right == ["9", "9"]


def test_main_update_opponent_plays_records_pass():
    from game.state_machine import StateMachine
    from main import DouZeroMobileBot

    bot = DouZeroMobileBot.__new__(DouZeroMobileBot)
    bot.state = make_state("left")
    bot.sm = StateMachine()
    bot._round_initialized = True
    bot._opp_last_seen = {}
    assert bot.state.record_play("left", ["K"])
    assert bot.state.record_play("me", [])

    def det(left, right, lc, rc):
        mk = lambda rs: [CardInstance(r, "unknown", 0, 0, 0.98) for r in rs]
        return SimpleNamespace(left_played=mk(left), right_played=mk(right),
                               left_count=lc, right_count=rc, tracker_counts=None)

    bot._update_opponent_plays(det(["K"], [], 19, 17), my_turn=False)
    assert len(bot.state.play_history) == 2  # empty area alone: no pass yet
    bot._update_opponent_plays(det(["A", "A"], [], 17, 17), my_turn=False)
    assert [(ev.seat, ev.cards_env) for ev in bot.state.play_history[2:]] == [
        ("right", []), ("left", [14, 14])]


# --- 2. rule_fallback teammate yield conditions ---

def test_rule_fallback_yield_conditions():
    hand = [8, 9, 11]
    legal = [[], [9]]
    # Landlord down (landlord already passed teammate): yield.
    assert choose_rule_move(hand, legal, "landlord_down", True, 5, 3) == []
    # Landlord has <=2 left: do not yield unconditionally.
    assert choose_rule_move(hand, legal, "landlord_down", True, 2, 3) == [9]
    assert choose_rule_move(hand, legal, "landlord_down", True, 5, 3,
                            landlord_left=1) == [9]
    # I am landlord_up: landlord acts right after me, do not yield.
    assert choose_rule_move(hand, legal, "landlord_up", True, 5, 3) == [9]
    # No teammate lead: normal smallest beating card either way.
    assert choose_rule_move(hand, legal, "landlord_down", False, 5, 3) == [9]


# --- 3. Order right -> left; dedup signature includes count/history ---

def test_opponent_order_and_identical_replay_dedup():
    st = make_state("right")
    seen = {}
    # Landlord right leads 99, left passes (empty area, count unchanged):
    # recorded right first, then left, never left-then-right.
    recorded = record_new_opponent_plays(
        st, [], ["9", "9"], "unavailable", seen, counts=(17, 18))
    assert recorded == [("right", ["9", "9"]), ("left", [])]
    # Same table re-read at my turn: no duplicate events.
    assert record_new_opponent_plays(
        st, [], ["9", "9"], "unavailable", seen, counts=(17, 18)) == []
    assert len(st.play_history) == 2
    assert seen["right"][1:] == (18, 1)  # remaining count + history length
    # I pass too, so right leads freely again and replays an identical
    # 99: area unchanged, but history advanced and the count drops
    # again, so it is a new event, not a dedup hit. Left passes again.
    assert st.record_play("me", [])
    recorded = record_new_opponent_plays(
        st, [], ["9", "9"], "unavailable", seen, counts=(17, 16))
    assert recorded == [("right", ["9", "9"]), ("left", [])]
    assert [ev.seat for ev in st.play_history] == [
        "right", "left", "me", "right", "left"]


# --- 4. record_play turn / beating validation ---

def test_record_play_rejects_illegal_turn_and_beating():
    st = make_state("left")
    assert not st.record_play("me", ["3"])  # landlord left must lead
    assert not st.state_synced and not st.play_history
    assert st.num_cards_left == {"me": 17, "left": 20, "right": 17}

    st = make_state("left")
    assert not st.record_play("left", [])  # pass on a free lead
    assert not st.play_history

    st = make_state("left")
    assert st.record_play("left", ["K"])
    hand_before = list(st.my_hand_env)
    assert not st.record_play("me", ["3"])  # does not beat K
    assert st.my_hand_env == hand_before and len(st.play_history) == 1
    assert not st.state_synced

    st = make_state("left")
    assert st.record_play("left", ["K"])
    assert st.record_play("me", [])
    assert not st.record_play("right", ["Q"])  # Q does not beat K
    assert st.num_cards_left["right"] == 17 and len(st.play_history) == 2

    st = make_state("left")
    assert st.record_play("left", ["K"])
    assert st.record_play("me", ["6", "6", "6", "6"])  # bomb beats single
    assert st.record_play("right", [])
    assert st.record_play("left", [])
    assert st.get_rival_move_env() == []  # free lead again


# --- 5. Decision failure releases prior_action with a cap ---

def test_decision_retry_release_and_cap():
    retry = DecisionRetry(max_retries=3)
    hand = ["A", "K", "3"]
    assert [retry.note_failure(hand) for _ in range(4)] == [True, True, True, False]
    # A new hand (new turn) resets the budget.
    assert retry.note_failure(["A", "K"]) is True
    retry.reset()
    assert retry.failures == 0 and retry.note_failure(hand) is True


# --- 6. Hand spacing dedup: small hands stricter, grid structure ---

def _cards(specs):
    return [CardInstance(rank, "unknown", cx, 700, conf)
            for rank, cx, conf in specs]


def test_spacing_dedup_small_hand_and_grid():
    filt = YOLODetector._filter_hand_duplicates
    # 6 real cards at uniform spacing: nothing dropped.
    real6 = _cards([(str(r), 400 + 70 * i, 0.98) for i, r in enumerate(range(3, 9))])
    assert len(filt(real6)) == 6
    # 6 cards, one tight gap but both boxes confident (real tight pair):
    # kept -- confidence ratio protects it.
    tight = _cards([("8", 400, .98), ("7", 485, .98), ("6", 530, .97),
                    ("5", 615, .98), ("4", 700, .98), ("3", 785, .98)])
    assert len(filt(tight)) == 6
    # 5 real + 1 weak duplicate 35px from the edge card: dropped, and
    # removal restores the even 85px grid.
    dup = _cards([(str(r), 400 + 85 * i, 0.98) for i, r in enumerate(range(8, 3, -1))]
                 + [("3", 400 + 85 * 4 + 35, 0.35)])
    kept = filt(dup)
    assert len(kept) == 5 and all(c.confidence > 0.9 for c in kept)
    # Interior weak duplicate between two real columns: dropped.
    interior = _cards([("9", 400, .98), ("8", 485, .98), ("8", 535, .30),
                       ("7", 570, .98), ("6", 655, .98), ("5", 740, .98),
                       ("4", 825, .98), ("3", 910, .98)])
    kept = filt(interior)
    assert len(kept) == 7 and all(c.confidence > 0.9 for c in kept)
    # Weak box whose removal does NOT restore an even grid (real cards
    # themselves are irregular): kept rather than guessed away.
    irregular = _cards([("9", 400, .98), ("8", 520, .98), ("8", 555, .30),
                        ("7", 640, .98), ("6", 900, .98), ("5", 985, .98),
                        ("4", 1070, .98), ("3", 1155, .98)])
    assert len(filt(irregular)) == 8


# --- 7. bid_double default call threshold 0.00, missing config logged ---

def test_bid_double_defaults_and_missing_config_log(caplog):
    with caplog.at_level(logging.ERROR, logger="strategy.bid_double"):
        ev = BidDoubleEvaluator({})
    assert (ev.call_th, ev.rob_th, ev.rerob_th) == (0.00, 0.40, 0.50)
    assert any(getattr(r, "error_code", None) == "E_CONFIG_INVALID"
               for r in caplog.records)
    assert "call_threshold" in caplog.text
    # Explicit config is honoured and does not log the missing-key error.
    caplog.clear()
    cfg = {"call_threshold": 0.20, "rob_threshold": 0.40, "rerob_threshold": 0.50,
           "mingpai_threshold": 1.50, "landlord_double_ev": 0.35,
           "landlord_super_double_ev": 0.85, "farmer_double_ev": 0.30,
           "farmer_super_double_ev": 0.80}
    with caplog.at_level(logging.ERROR, logger="strategy.bid_double"):
        assert BidDoubleEvaluator(cfg).call_th == 0.20
    assert not any(getattr(r, "error_code", None) == "E_CONFIG_INVALID"
                   for r in caplog.records)


# --- 8. Fallback lead: validate ordering, lead smallest ---

def test_fallback_lead_validates_ordering():
    assert fallback_lead(["BJ", "A", "K", "3"]) == ["3"]
    assert fallback_lead(["2", "2", "9", "9", "4"]) == ["4"]
    assert fallback_lead(["3", "K", "A"]) is None  # shuffled: do not guess
    assert fallback_lead(["3"] * 5) is None  # invalid multiset
    assert fallback_lead([]) is None
