from strategy.farmer_search import choose_short_line
from game.state import GameState

def test_farmer_search_keeps_clear_model_lead():
    st=GameState(); assert st.initialize_round(list('DX2AKQQJJT9876543'),'left')
    result=choose_short_line(st,[([3],.5),([4],.3)])
    assert result[0]==[3] and result[2]=='model_clear_lead'

def test_farmer_search_uses_only_valid_move():
    st=GameState(); assert st.initialize_round(list('DX2AKQQJJT9876543'),'left')
    result=choose_short_line(st,[([3],.1),([], .095),([4],.09)])
    assert result[0] in ([3],[],[4])
