from game.card_rules import CardRules, ranks_to_env
from game.state import GameState
from strategy.bid_double import BidDoubleEvaluator
from strategy.router import StrategyRouter
from utils.config_loader import load_config


def test_classic_bid_regression_from_pdf_page6():
    cfg = load_config("config")
    ev = BidDoubleEvaluator(cfg.strategy["bid_double"])
    # 图 1 主标定图手牌: 小王+双2+A+双Q+三10+炸7+炸3 -> 必叫且必抢
    strong_hand = ["SJ", "2", "2", "A", "Q", "Q", "10", "10", "10", "7", "7", "7", "7", "3", "3", "3", "3"]
    assert ev.decide_bid(strong_hand, someone_called=False).action == "call"
    assert ev.decide_bid(strong_hand, someone_called=True).action == "rob"

    # 极弱散牌: 无王无2无炸
    weak_hand = ["3", "4", "5", "7", "8", "9", "10", "J", "Q", "3", "5", "6", "8", "9", "J", "Q", "K"]
    assert ev.decide_bid(weak_hand, someone_called=False).action == "no_call"


def test_level0_desync_forces_rule_fallback():
    cfg = load_config("config")
    router = StrategyRouter(cfg.strategy)

    st = GameState()
    hand = ["BJ", "SJ", "2", "A", "A", "J", "J", "J", "10", "10", "10", "9", "9", "8", "8", "8", "8", "7", "7", "3"]
    st.initialize_round(hand, landlord_seat="me")
    st.mark_desync("模拟守恒失败")

    dec = router.decide_play(st)
    assert dec.source == "rule_fallback"
    assert dec.state_synced is False
    legal = CardRules.generate_legal_moves(st.my_hand_env, st.get_rival_move_env())
    assert CardRules.is_legal_move(dec.cards_env, legal)
