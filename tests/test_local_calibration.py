"""Offline check using the upstream calibration screenshots. No phone connection."""
from pathlib import Path

import cv2
import pytest


def test_calibration_hands():
    from utils.config_loader import load_config
    from vision.detector_yolo import YOLODetector

    frames = sorted(Path("logs/calib4").glob("*.png"))
    if not frames or not Path("models/yolo_cards_15.pt").is_file():
        pytest.skip("Local calibration images and weights required")
    cfg = load_config("config")
    detector = YOLODetector(cfg.regions, cfg.strategy["vision"])
    targets = {0: "", 3: "2JJJ9988877666555"}
    for n in (6, 8, 10, 11, 12, 13, 14, 16):
        targets[n] = "2KQJJJ99988877666555"
    for n in (20, 26, 32, 37, 40):
        targets[n] = "2KQJJJ999888"
    checked = set()
    for path in frames:
        n = int(path.stem.split("_")[-1])
        if n not in targets:
            continue
        result = detector.detect(cv2.imread(str(path)))
        assert "".join(c.rank for c in result.my_hand) == targets[n], path
        if n == 0:
            assert "start" in result.buttons
            assert result.confidence == pytest.approx(result.buttons["start"].confidence)
        if n in (10, 11, 12):
            assert result.landlord_seat == "me" and result.mode_is_classic
        checked.add(n)
    assert checked == targets.keys()
