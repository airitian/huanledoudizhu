from pathlib import Path
import cv2
import pytest


def test_third_round():
    from main import DouZeroMobileBot
    from utils.config_loader import load_config
    from single_game import verified_selection, ranks

    root = Path("logs/single_20261220_121000")
    if not root.is_dir():
        pytest.skip("local third match screenshots unavailable")
    b = DouZeroMobileBot(load_config("config"), dry_run=True)
    hand = ["SJ","2","2","2","A","A","A","K","Q","10","9","9","8","5","5","5","5"]
    plays = [(["8"],["A"]), (["2"],[]), (["10"],["Q"]), (["BJ"],["3"]*4),
             (["4"]*4,[]), (list("777666QQ"),[])]
    failures = []
    for i, expected in enumerate(plays,1):
        before = cv2.imread(str(root/f"before{i:02}.jpg"))
        d = b.detector.detect(before)
        actual = ranks(d.right_played),ranks(d.left_played)
        print(i, d.landlord_seat, ranks(d.my_hand), actual, flush=True)
        if ranks(d.my_hand) != hand or actual != expected or d.landlord_seat != "right":
            failures.append(i)
        if i in (2,3):
            after = cv2.imread(str(root/f"selected{i:02}.jpg"))
            checked = b.detector.detect(after)
            target = ["SJ" if i == 2 else "K"]
            result = verified_selection(before,after,d,checked,target)
            print("selection",result,flush=True)
            assert result == target
            assert verified_selection(before,before,d,d,target) is None
            assert verified_selection(before,after,d,checked,["2"]) is None
            assert verified_selection(before,after,d,checked,target+["2"]) is None
    assert not failures
