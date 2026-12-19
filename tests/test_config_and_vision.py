import numpy as np
import pytest

from device.adb_client import detect_game_canvas
from utils.config_loader import MissingCalibrationError, load_config
from vision.detector_opencv import OpenCVDetector


def test_config_enforces_classic_and_tbd_null():
    cfg = load_config("config")
    assert cfg.strategy["mode"] == "classic"
    # 2026-12-19 实机标定补齐了 my_played / opp_landlord_badge / btn_continue /
    # btn_doubling, 阶段一 TBD 清单已全部转正, 不应再有 null。
    tbd = set(cfg.regions.list_tbd())
    assert tbd == set()
    for key in ("my_played", "opp_landlord_badge", "btn_continue", "btn_doubling",
                "btn_unhost", "card_selected_offset_y"):
        assert cfg.regions.require(key) is not None


def test_canvas_notch_cropping_and_opencv_detector_smoke():
    # 构造 2400x1080 模拟帧，左右各 80px 黑边 (刘海/挖孔)
    frame = np.full((1080, 2400, 3), 120, dtype=np.uint8)
    frame[:, :80] = 0
    frame[:, -80:] = 0
    bounds = detect_game_canvas(frame)
    assert bounds.x1 == 80 and bounds.x2 == 2320

    # 真机标定已裁剪手牌/出牌模板, 检测器应能正常构造且处于就绪状态;
    # 模板库为空时仍应 fail-fast (用空目录单独验证该防护)。
    import tempfile
    from pathlib import Path
    cfg = load_config("config")
    det = OpenCVDetector(cfg.regions, cfg.strategy["vision"])
    assert det.ready and det.hand_templates and det.played_templates
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(RuntimeError):
            OpenCVDetector(cfg.regions, cfg.strategy["vision"], templates_dir=Path(d))
