from game.state_machine import GamePhase, StateMachine
from vision.types import ButtonInstance, CardInstance, DetectionResult


def test_10_state_transitions_and_hosted_priority():
    sm = StateMachine(opponent_confirm_frames=2, watchdog_stuck_s=15.0)

    # HALL -> BIDDING -> PLAYING -> HOSTED -> PLAYING
    det_hall = DetectionResult(buttons={"start": ButtonInstance("start", 100, 100, 0.95, (80, 80, 120, 120))})
    assert sm.infer_phase(det_hall, now=1.0) == GamePhase.HALL

    det_bid = DetectionResult(
        my_hand=[CardInstance("A", "red", 200, 800, 0.9)],
        buttons={"call": ButtonInstance("call", 400, 500, 0.92, (350, 480, 450, 520))},
    )
    assert sm.infer_phase(det_bid, now=2.0) == GamePhase.BIDDING

    det_play = DetectionResult(
        my_hand=[CardInstance("A", "red", 200, 800, 0.9)],
        landlord_seat="me",
        buttons={"play": ButtonInstance("play", 600, 500, 0.95, (550, 480, 650, 520))},
    )
    assert sm.infer_phase(det_play, now=3.0) == GamePhase.PLAYING

    # 托管最高优先级覆盖
    det_hosted = DetectionResult(
        my_hand=[CardInstance("A", "red", 200, 800, 0.9)],
        trustee=True,
        buttons={"play": ButtonInstance("play", 600, 500, 0.95, (550, 480, 650, 520))},
    )
    assert sm.infer_phase(det_hosted, now=4.0) == GamePhase.HOSTED

    # 解除托管恢复 PLAYING
    assert sm.infer_phase(det_play, now=5.0) == GamePhase.PLAYING

    # 对手出牌双帧确认
    assert sm.confirm_opponent_play("left", ["A"]) is None
    assert sm.confirm_opponent_play("left", ["A"]) == ["A"]
