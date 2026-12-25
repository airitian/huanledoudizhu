"""与 kwai/DouZero & DouZero_For_HLDDZ_FullAuto 对齐的 PyTorch 神经网络与特征编码器。

支持加载:
1. kwai/DouZero 官方 LSTM 权重 (baselines/douzero_ADP/*.ckpt, baselines/douzero_WP/*.ckpt)
   - LandlordLstmModel: LSTM(162 -> 128) + MLP(373 + 128 -> 512*5 -> 1)
   - FarmerLstmModel:   LSTM(162 -> 128) + MLP(484 + 128 -> 512*5 -> 1)
2. 社区 DouZero_Resnet 权重 (Vincentzyx/Douzero_Resnet, 见 DouZeroResnetModel 文档)。
   结构判定以 checkpoint 的 state_dict 键名为准 (见 engine_adapter._infer_architecture),
   文件名含 "resnet" 不再作为唯一判定依据。
3. 特征编码严格遵循 kwai/DouZero/douzero/env/env.py (_cards2array 54 维 + 15 手历史 3*54=162 维)。

未验证声明: 本文件所有模型结构均未用真实 .ckpt 逐键核对过 (仓库内无权重文件)。
LSTM 两模型的参数名与 kwai/DouZero 官方 dmc/models.py 一致 (已通过公开资料核对);
ResNet 骨架按 DouRN 论文 "以残差块替换 MLP、保留 LSTM" 的第二种结构编写, 参数名
(input_layer/block1/block2/head) 是本项目自定, 未经真实 ResNet .ckpt 校验。
engine_adapter 加载时用 strict=False + 缺失/多余键报告 + 探针前向做校验, 缺键即拒载,
不让随机初始化的参数静默进入对局。
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np

try:
    import torch
    from torch import nn
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    nn = None     # type: ignore
    HAS_TORCH = False

Card2Column: Dict[int, int] = {
    3: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7,
    11: 8, 12: 9, 13: 10, 14: 11, 17: 12,
}

NumOnes2Array: Dict[int, np.ndarray] = {
    0: np.array([0, 0, 0, 0], dtype=np.float32),
    1: np.array([1, 0, 0, 0], dtype=np.float32),
    2: np.array([1, 1, 0, 0], dtype=np.float32),
    3: np.array([1, 1, 1, 0], dtype=np.float32),
    4: np.array([1, 1, 1, 1], dtype=np.float32),
}


def cards2array(list_cards: Sequence[int]) -> np.ndarray:
    """将牌列表编码为 DouZero 标准 54 维二值向量 (4x13 + 2 王)。"""
    if not list_cards:
        return np.zeros(54, dtype=np.float32)
    matrix = np.zeros((4, 13), dtype=np.float32)
    jokers = np.zeros(2, dtype=np.float32)
    counter = Counter(list_cards)
    for card, num_times in counter.items():
        if card == 20:
            jokers[0] = 1.0
        elif card == 30:
            jokers[1] = 1.0
        elif card in Card2Column:
            matrix[:, Card2Column[card]] = NumOnes2Array[min(4, num_times)]
    return np.concatenate((matrix.flatten("F"), jokers))


def get_one_hot_array(num_left_cards: int, max_num_cards: int) -> np.ndarray:
    one_hot = np.zeros(max_num_cards, dtype=np.float32)
    if num_left_cards > 0:
        one_hot[min(num_left_cards, max_num_cards) - 1] = 1.0
    return one_hot


def get_one_hot_bomb(bomb_num: int) -> np.ndarray:
    one_hot = np.zeros(15, dtype=np.float32)
    one_hot[min(max(0, bomb_num), 14)] = 1.0
    return one_hot


def action_seq_list2array(action_seq_list: Sequence[Sequence[int]]) -> np.ndarray:
    """将最近 15 手动作编码为 (5, 162) 的 LSTM 输入序列。"""
    arr = np.zeros((len(action_seq_list), 54), dtype=np.float32)
    for row, list_cards in enumerate(action_seq_list):
        arr[row, :] = cards2array(list_cards)
    return arr.reshape(5, 162)


def process_action_seq(sequence: Sequence[Sequence[int]], length: int = 15) -> List[List[int]]:
    seq = [list(s) for s in sequence[-length:]]
    if len(seq) < length:
        seq = [[] for _ in range(length - len(seq))] + seq
    return seq


def encode_douzero_obs(infoset: Dict[str, object], legal_actions: Sequence[Sequence[int]],
                       *, shared_history: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """生成 DouZero 推理所需的 (z_batch, x_batch)。

    z_batch: (num_legal, 5, 162)，共享同一手的牌史时为 (1, 5, 162)
    x_batch: (num_legal, 373) for landlord, (num_legal, 484) for farmer
    """
    position = str(infoset["player_position"])
    num_legal = len(legal_actions)

    my_hand_x = cards2array(infoset["player_hand_cards"])  # type: ignore[arg-type]
    other_hand_x = cards2array(infoset["other_hand_cards"])  # type: ignore[arg-type]
    last_action_x = cards2array(infoset["last_move"])  # type: ignore[arg-type]

    played_dict: Dict[str, List[int]] = infoset["played_cards"]  # type: ignore[assignment]
    num_left_dict: Dict[str, int] = infoset["num_cards_left_dict"]  # type: ignore[assignment]
    last_move_dict: Dict[str, List[int]] = infoset["last_move_dict"]  # type: ignore[assignment]
    bomb_x = get_one_hot_bomb(int(infoset.get("bomb_num", 0)))  # type: ignore[arg-type]

    my_action_batch = np.zeros((num_legal, 54), dtype=np.float32)
    for i, action in enumerate(legal_actions):
        my_action_batch[i, :] = cards2array(action)

    if position == "landlord":
        ld_up_played = cards2array(played_dict.get("landlord_up", []))
        ld_down_played = cards2array(played_dict.get("landlord_down", []))
        ld_up_left = get_one_hot_array(num_left_dict.get("landlord_up", 17), 17)
        ld_down_left = get_one_hot_array(num_left_dict.get("landlord_down", 17), 17)
        x_no_action = np.hstack((
            my_hand_x, other_hand_x, last_action_x,
            ld_up_played, ld_down_played,
            ld_up_left, ld_down_left, bomb_x,
        ))  # 54*5 + 17 + 17 + 15 = 319 -> +54 = 373
    elif position == "landlord_up":
        landlord_played = cards2array(played_dict.get("landlord", []))
        teammate_played = cards2array(played_dict.get("landlord_down", []))
        landlord_last = cards2array(last_move_dict.get("landlord", []))
        teammate_last = cards2array(last_move_dict.get("landlord_down", []))
        landlord_left = get_one_hot_array(num_left_dict.get("landlord", 20), 20)
        teammate_left = get_one_hot_array(num_left_dict.get("landlord_down", 17), 17)
        x_no_action = np.hstack((
            my_hand_x, other_hand_x, landlord_played, teammate_played,
            last_action_x, landlord_last, teammate_last,
            landlord_left, teammate_left, bomb_x,
        ))  # 54*7 + 20 + 17 + 15 = 430 -> +54 = 484
    elif position == "landlord_down":
        landlord_played = cards2array(played_dict.get("landlord", []))
        teammate_played = cards2array(played_dict.get("landlord_up", []))
        landlord_last = cards2array(last_move_dict.get("landlord", []))
        teammate_last = cards2array(last_move_dict.get("landlord_up", []))
        landlord_left = get_one_hot_array(num_left_dict.get("landlord", 20), 20)
        teammate_left = get_one_hot_array(num_left_dict.get("landlord_up", 17), 17)
        x_no_action = np.hstack((
            my_hand_x, other_hand_x, landlord_played, teammate_played,
            last_action_x, landlord_last, teammate_last,
            landlord_left, teammate_left, bomb_x,
        ))
    else:
        raise ValueError(
            f"未知的 player_position: {position!r} (应为 landlord / landlord_up / landlord_down), "
            "拒绝静默按 landlord_down 编码"
        )

    x_batch = np.hstack((np.repeat(x_no_action[np.newaxis, :], num_legal, axis=0), my_action_batch))

    z = action_seq_list2array(process_action_seq(infoset["card_play_action_seq"]))  # type: ignore[arg-type]
    z_batch = z[np.newaxis] if shared_history else np.repeat(z[np.newaxis], num_legal, axis=0)
    return z_batch, x_batch


def _resnet_action_seq(sequence: Sequence[Sequence[int]], length: int = 32) -> np.ndarray:
    """上游 _get_obs_resnet 的历史动作编码: 最近 32 手倒序、前补 -1 占位。"""
    seq = [list(s) for s in sequence[-length:]][::-1]
    if len(seq) < length:
        seq = [[] for _ in range(length - len(seq))] + seq
    arr = np.ones((length, 54), dtype=np.float32) * -1.0
    for row, cards in enumerate(seq):
        if cards:
            arr[row, :] = cards2array(cards)
    return arr


def encode_douzero_resnet_obs(
    infoset: Dict[str, object], legal_actions: Sequence[Sequence[int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """生成 DouZero_For_HLDDZ_FullAuto ResNet 权重所需的 (z_batch, x_batch)。

    对齐上游 douzero/env/env.py::_get_obs_resnet + dmc/models.py::ResnetModel:
    z_batch: (num_legal, 40, 54) —— 第 0 行是当前候选动作, 后 39 行是局面
             (剩余牌数 one-hot 1 行 + 6 组牌面 54 维 6 行 + 32 手历史)
    x_batch: (num_legal, 15) —— bid_info(12) + multiply_info(3), 与动作无关。

    bid_info / multiply_info 缺失时使用上游 InfoSet 的位置相关默认值
    (douzero/env/game.py), 不再置零: 置零是训练分布外输入。
    若 infoset 提供真实值, 自动改用真实值并做维度校验。
    """
    num_legal = len(legal_actions)
    played_dict: Dict[str, List[int]] = infoset.get("played_cards", {})  # type: ignore[assignment]
    num_left_dict: Dict[str, int] = infoset.get("num_cards_left_dict", {})  # type: ignore[assignment]

    num_cards_left = np.hstack((
        get_one_hot_array(int(num_left_dict.get("landlord", 20)), 20),
        get_one_hot_array(int(num_left_dict.get("landlord_up", 17)), 17),
        get_one_hot_array(int(num_left_dict.get("landlord_down", 17)), 17),
    ))
    card_rows = [
        cards2array(infoset.get("player_hand_cards", [])),   # type: ignore[arg-type]
        cards2array(infoset.get("other_hand_cards", [])),    # type: ignore[arg-type]
        cards2array(infoset.get("three_landlord_cards", [])),  # type: ignore[arg-type]
        cards2array(played_dict.get("landlord", [])),
        cards2array(played_dict.get("landlord_up", [])),
        cards2array(played_dict.get("landlord_down", [])),
    ]
    z_base = np.vstack([num_cards_left[np.newaxis, :]] + [r[np.newaxis, :] for r in card_rows] + [_resnet_action_seq(infoset.get("card_play_action_seq", []))])  # type: ignore[arg-type]
    if z_base.shape != (39, 54):
        raise ValueError(f"ResNet 局面编码形状异常: {z_base.shape}, 期望 (39, 54)")

    z_batch = np.zeros((num_legal, 40, 54), dtype=np.float32)
    for i, action in enumerate(legal_actions):
        z_batch[i, 0, :] = cards2array(action)
        z_batch[i, 1:, :] = z_base

    position = infoset.get("player_position", "landlord")
    if position in ("landlord_up", "landlord_down"):
        default_bid = [1, 0.2, 1, 1, 3.5, 1, 1, 5, 4, 1.035, 1, 0.15]
        default_mul = [1, 2.5, 1.3]
    else:
        default_bid = [1, 0.5, 1, 1, 1, 1, 1, 5, -4, 1, 1, 1]
        default_mul = [1, 0.8, 1.3]
    bid_info = np.asarray(infoset.get("bid_info", default_bid), dtype=np.float32).flatten()
    mul_info = np.asarray(infoset.get("multiply_info", default_mul), dtype=np.float32).flatten()
    if bid_info.size != 12 or mul_info.size != 3:
        raise ValueError(f"ResNet x 特征维度异常: bid_info={bid_info.size}(期望12), multiply_info={mul_info.size}(期望3)")
    x_no_action = np.hstack((bid_info, mul_info))
    x_batch = np.repeat(x_no_action[np.newaxis, :], num_legal, axis=0).astype(np.float32)
    return z_batch, x_batch


if HAS_TORCH:
    def _best_action_index(values: "torch.Tensor") -> "torch.Tensor":
        """对 forward(return_value=False) 的动作下标做形状鲁棒处理。

        values 可能是 (N, 1) 或 (N,) 两种形状 (取决于调用方是否 squeeze)。
        旧写法 torch.argmax(x, dim=0)[0] 在 (N,) 上会因 0 维张量不可下标而崩溃。
        这里先展平成一维再 argmax, 两种形状都返回标量下标张量。
        """
        return torch.argmax(values.reshape(-1), dim=0)

    class LandlordLstmModel(nn.Module):
        """kwai/DouZero 官方地主 LSTM 模型 (参数名与 state_dict 完全一致)。"""

        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(162, 128, batch_first=True)
            self.dense1 = nn.Linear(373 + 128, 512)
            self.dense2 = nn.Linear(512, 512)
            self.dense3 = nn.Linear(512, 512)
            self.dense4 = nn.Linear(512, 512)
            self.dense5 = nn.Linear(512, 512)
            self.dense6 = nn.Linear(512, 1)

        def forward(self, z: "torch.Tensor", x: "torch.Tensor", return_value: bool = False) -> Dict[str, "torch.Tensor"]:
            lstm_out, _ = self.lstm(z)
            lstm_out = lstm_out[:, -1, :].expand(x.size(0), -1)
            x = torch.cat([lstm_out, x], dim=-1)
            x = torch.relu(self.dense1(x))
            x = torch.relu(self.dense2(x))
            x = torch.relu(self.dense3(x))
            x = torch.relu(self.dense4(x))
            x = torch.relu(self.dense5(x))
            x = self.dense6(x)
            if return_value:
                return {"values": x}
            return {"action": _best_action_index(x), "values": x}

    class FarmerLstmModel(nn.Module):
        """kwai/DouZero 官方农民 LSTM 模型 (参数名与 state_dict 完全一致)。"""

        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(162, 128, batch_first=True)
            self.dense1 = nn.Linear(484 + 128, 512)
            self.dense2 = nn.Linear(512, 512)
            self.dense3 = nn.Linear(512, 512)
            self.dense4 = nn.Linear(512, 512)
            self.dense5 = nn.Linear(512, 512)
            self.dense6 = nn.Linear(512, 1)

        def forward(self, z: "torch.Tensor", x: "torch.Tensor", return_value: bool = False) -> Dict[str, "torch.Tensor"]:
            lstm_out, _ = self.lstm(z)
            lstm_out = lstm_out[:, -1, :].expand(x.size(0), -1)
            x = torch.cat([lstm_out, x], dim=-1)
            x = torch.relu(self.dense1(x))
            x = torch.relu(self.dense2(x))
            x = torch.relu(self.dense3(x))
            x = torch.relu(self.dense4(x))
            x = torch.relu(self.dense5(x))
            x = self.dense6(x)
            if return_value:
                return {"values": x}
            return {"action": _best_action_index(x), "values": x}

    class _ResBlock(nn.Module):
        def __init__(self, dim: int = 512) -> None:
            super().__init__()
            self.fc1 = nn.Linear(dim, dim)
            self.fc2 = nn.Linear(dim, dim)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            out = torch.relu(self.fc1(x))
            out = self.fc2(out)
            return torch.relu(out + x)

    class DouZeroResnetModel(nn.Module):
        """DouZero ResNet 变体骨架 (Vincentzyx/Douzero_Resnet 方向, 未经真实 .ckpt 校验)。

        结构依据: DouRN 论文 (arXiv:2403.14102) 的第二种设计 — 保留 LSTM(162 -> 128)
        处理 15 手历史, 把原 6 层 MLP 替换为"输入投影 + 2 个残差块 + 标量头",
        总层数与原 MLP 相当。输入维 x_dim 与 LSTM 模型一致 (地主 373 / 农民 484)。

        未验证声明 (M9): 参数名 (input_layer/block1/block2/head, 块内 fc1/fc2)
        是本项目自定命名, 没有真实 ResNet .ckpt 可逐键核对, 上游仓库的实际键名
        可能不同。engine_adapter 加载时用 strict=False + 缺失/多余键报告,
        任何缺键都会拒载并记 E_ENGINE_LOAD, 探针前向也会校验输出形状;
        在首个真实 .ckpt 成功加载前, 本骨架视为"未验证", 见 RESNET_SKELETON_UNVERIFIED。
        """

        def __init__(self, x_dim: int) -> None:
            super().__init__()
            self.lstm = nn.LSTM(162, 128, batch_first=True)
            self.input_layer = nn.Linear(x_dim + 128, 512)
            self.block1 = _ResBlock(512)
            self.block2 = _ResBlock(512)
            self.head = nn.Linear(512, 1)

        def forward(self, z: "torch.Tensor", x: "torch.Tensor", return_value: bool = False) -> Dict[str, "torch.Tensor"]:
            lstm_out, _ = self.lstm(z)
            h = torch.relu(self.input_layer(torch.cat([lstm_out[:, -1, :], x], dim=-1)))
            h = self.block2(self.block1(h))
            v = self.head(h)
            if return_value:
                return {"values": v}
            return {"action": _best_action_index(v), "values": v}

    class _HlddzBasicBlock(nn.Module):
        """上游 dmc/models.py::BasicBlock (Conv1d 残差块), 键名须逐字一致。"""
        expansion = 1

        def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
            super().__init__()
            self.conv1 = nn.Conv1d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm1d(planes)
            self.conv2 = nn.Conv1d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm1d(planes)
            self.shortcut = nn.Sequential()
            if stride != 1 or in_planes != self.expansion * planes:
                self.shortcut = nn.Sequential(
                    nn.Conv1d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm1d(self.expansion * planes),
                )

        def forward(self, x):
            out = torch.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            out += self.shortcut(x)
            return torch.relu(out)

    class HlddzResnetModel(nn.Module):
        """上游 DouZero_For_HLDDZ_FullAuto 的真实 ResNet 出牌网 (已用真实 .ckpt 逐键校验)。

        与本项目自定的 DouZeroResnetModel 不同: 上游把 z(40x54) 当作一维
        "图像" 走 Conv1d 残差主干, 再把 15 维 bid/multiply 特征重复 4 次拼到
        展平特征后接 4 层 MLP。参数名 conv1/bn1/layer1-3/linear1-4 与
        baselines/resnet/resnet_*.ckpt 完全一致。
        """

        def __init__(self) -> None:
            super().__init__()
            self.in_planes = 80
            self.conv1 = nn.Conv1d(40, 80, kernel_size=3, stride=2, padding=1, bias=False)
            self.bn1 = nn.BatchNorm1d(80)
            self.layer1 = self._make_layer(_HlddzBasicBlock, 80, 2, stride=2)
            self.layer2 = self._make_layer(_HlddzBasicBlock, 160, 2, stride=2)
            self.layer3 = self._make_layer(_HlddzBasicBlock, 320, 2, stride=2)
            self.linear1 = nn.Linear(320 * _HlddzBasicBlock.expansion * 4 + 15 * 4, 1024)
            self.linear2 = nn.Linear(1024, 512)
            self.linear3 = nn.Linear(512, 256)
            self.linear4 = nn.Linear(256, 1)

        def _make_layer(self, block, planes: int, num_blocks: int, stride: int):
            strides = [stride] + [1] * (num_blocks - 1)
            layers = []
            for s in strides:
                layers.append(block(self.in_planes, planes, s))
                self.in_planes = planes * block.expansion
            return nn.Sequential(*layers)

        def forward(self, z, x, return_value: bool = False) -> Dict[str, "torch.Tensor"]:
            out = torch.relu(self.bn1(self.conv1(z)))
            out = self.layer3(self.layer2(self.layer1(out)))
            out = out.flatten(1, 2)
            out = torch.cat([x, x, x, x, out], dim=-1)
            out = torch.nn.functional.leaky_relu_(self.linear1(out))
            out = torch.nn.functional.leaky_relu_(self.linear2(out))
            out = torch.nn.functional.leaky_relu_(self.linear3(out))
            out = torch.nn.functional.leaky_relu_(self.linear4(out))
            if return_value:
                return {"values": out}
            return {"action": _best_action_index(out), "values": out}
else:
    # B1: 无 torch 时也必须定义这三个名字 (为 None), 否则 engine_adapter 在
    # import 期即 ImportError, 路由层与测试连收集都无法完成。调用方须先判
    # HAS_TORCH, 绝不能直接实例化 None。
    LandlordLstmModel = None  # type: ignore[assignment]
    FarmerLstmModel = None  # type: ignore[assignment]
    DouZeroResnetModel = None  # type: ignore[assignment]
    HlddzResnetModel = None   # type: ignore[assignment]


# M9: ResNet 骨架是否已用真实 .ckpt 校验过。当前为 True(未验证); 只有当某个
# 真实 ResNet .ckpt 在 engine_adapter 里成功加载 (缺键为 0 且探针前向通过)
# 后, 才可由人工把这里改为 False 并注明校验用的权重文件名。
RESNET_SKELETON_UNVERIFIED = True
