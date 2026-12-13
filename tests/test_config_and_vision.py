import numpy as np
import pytest

from device.adb_client import detect_game_canvas
from utils.config_loader import MissingCalibrationError, load_config
from vision.detector_opencv import OpenCVDetector


def test_config_enforces_classic_and_tbd_null():
    cfg = load_config("config")
    assert cfg.strategy["mode"] == "classic"
    # 5 项 TBD 必须如实为 null，require 时报错
    tbd = set(cfg.regions.list_tbd())
    assert {"my_played", "opp_landlord_badge", "card_selected_offset_y", "btn_doubling", "btn_unhost", "btn_continue"} <= tbd
    with pytest.raises(MissingCalibrationError):
        cfg.regions.require("my_played")


def test_canvas_notch_cropping_and_opencv_detector_smoke():
    # 构造 2400x1080 模拟帧，左右各 80px 黑边 (刘海/挖孔)
    frame = np.full((1080, 2400, 3), 120, dtype=np.uint8)
    frame[:, :80] = 0
    frame[:, -80:] = 0
    bounds = detect_game_canvas(frame)
    assert bounds.x1 == 80 and bounds.x2 == 2320

    cfg = load_config("config")
    det = OpenCVDetector(cfg.regions, cfg.strategy["vision"]).detect(frame[:, 80:2320])
    assert det.frame_size == (2240, 1080)
    assert det.landlord_seat == "unknown"
