"""上游 DouZero_For_HLDDZ_FullAuto ResNet 权重的接入回归测试。

权重文件约 59MB, 不随仓库分发: 存在时做真实加载 + 出牌验证, 缺失时跳过,
只保留与权重无关的编码/结构判定检查。
"""
from pathlib import Path

import numpy as np
import pytest

from strategy.douzero_models import HAS_TORCH, encode_douzero_resnet_obs
from strategy.engine_adapter import DouZeroAdapter


INFOSET = {
    "player_position": "landlord",
    "player_hand_cards": [3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 20, 30],
    "other_hand_cards": [3, 4],
    "three_landlord_cards": [7, 8, 9],
    "played_cards": {"landlord": [3], "landlord_up": [4], "landlord_down": []},
    "num_cards_left_dict": {"landlord": 20, "landlord_up": 17, "landlord_down": 17},
    "card_play_action_seq": [[3], [4], [5]],
    "last_move": [],
    "last_move_dict": {},
    "bomb_num": 0,
}
ACTIONS = [[3], [4], [20], [3, 3]]


def test_resnet_obs_encoding_shapes():
    z, x = encode_douzero_resnet_obs(INFOSET, ACTIONS)
    assert z.shape == (len(ACTIONS), 40, 54)
    assert x.shape == (len(ACTIONS), 15)
    assert z.dtype == np.float32 and x.dtype == np.float32
    # 第 0 行是候选动作, 后 39 行是同一局面 (与动作无关)
    assert np.array_equal(z[0, 0], z[1, 0]) is False
    assert np.array_equal(z[0, 1:], z[1, 1:])
    assert -1.0 <= float(z.min()) and float(z.max()) <= 1.0


def test_infer_architecture_from_real_key_names():
    adapter = DouZeroAdapter.__new__(DouZeroAdapter)
    adapter.architectures = {}
    keys = ["conv1.weight", "bn1.weight", "layer1.0.conv1.weight", "linear1.weight"]
    assert adapter._infer_architecture("landlord", dict.fromkeys(keys), "any_name.ckpt") == "resnet_hlddz"
    assert adapter._infer_architecture("landlord", {"dense1.weight": 1}, "x.ckpt") == "lstm"
    with pytest.raises(RuntimeError):
        adapter._infer_architecture("landlord", {"unknown.weight": 1}, "x.ckpt")


@pytest.mark.skipif(not HAS_TORCH, reason="未安装 torch")
def test_real_weights_load_and_act():
    from utils.config_loader import load_config
    from strategy.engine_adapter import create_engine_adapter

    cfg = load_config("config").strategy["engine"]
    paths = cfg["douzero"]["model_paths"]
    if not all(Path(path).is_file() for path in paths.values()):
        pytest.skip("Run python -m scripts.prepare_assets to test the active checkpoints")
    eng = create_engine_adapter(cfg)
    assert eng.load_errors == {}
    assert all(eng.is_ready(p) for p in ("landlord", "landlord_up", "landlord_down"))
    # The active configuration may use either the ResNet baseline or an
    # official DouZero LSTM checkpoint. Architecture is inferred from keys.
    assert eng.model_archs["landlord"] in {"resnet_hlddz", "lstm"}
    assert eng.model_archs["landlord_up"] in {"resnet_hlddz", "lstm"}
    assert eng.model_archs["landlord_down"] in {"resnet_hlddz", "lstm"}
    action, score = eng.act(INFOSET, ACTIONS)
    assert action in ACTIONS and np.isfinite(score)


def test_resnet_bid_multiply_defaults_match_upstream_infoset():
    from strategy.douzero_models import encode_douzero_resnet_obs
    base = {"player_hand_cards": [3], "other_hand_cards": [4],
            "three_landlord_cards": [], "played_cards": {},
            "num_cards_left_dict": {"landlord": 20, "landlord_up": 17, "landlord_down": 17},
            "card_play_action_seq": []}
    _, x = encode_douzero_resnet_obs({**base, "player_position": "landlord"}, [[3]])
    assert x[0].tolist() == pytest.approx([1, 0.5, 1, 1, 1, 1, 1, 5, -4, 1, 1, 1, 1, 0.8, 1.3])
    _, x = encode_douzero_resnet_obs({**base, "player_position": "landlord_up"}, [[3]])
    assert x[0].tolist() == pytest.approx([1, 0.2, 1, 1, 3.5, 1, 1, 5, 4, 1.035, 1, 0.15, 1, 2.5, 1.3])
