# 模型权重放置说明

本项目一期主力基线采用已核实的 **DouZero / DouZero_Resnet** (Apache-2.0)，不随 Git 仓库分发大体积权重文件。请按以下来源下载并放置到对应路径：

## 1. DouZero 出牌权重 (一期主力)
- 来源 A: [kwai/DouZero](https://github.com/kwai/DouZero) 官方 `baselines/douzero_ADP/` 或 `baselines/douzero_WP/` (推荐 `douzero_ADP`)
- 来源 B: [Liberations/DouZero_For_HLDDZ_FullAuto](https://github.com/Liberations/DouZero_For_HLDDZ_FullAuto) 中的 `baselines/` 目录 (含 ResNet 权重)

请将 3 个角色权重放置为 (或同步修改 `config/strategy.yaml` 中 `engine.douzero.model_paths`):
```
models/douzero/landlord.ckpt
models/douzero/landlord_up.ckpt
models/douzero/landlord_down.ckpt
```
> 若使用 ResNet 权重，请保留文件名中的 `resnet` 关键词 (如 `resnet_landlord.ckpt`)，适配层会自动切换网络结构。

## 2. 叫牌与局前加倍权重 (可选)
来自 `DouZero_For_HLDDZ_FullAuto`:
```
models/douzero/bid_weights.pkl
models/douzero/landlord_weights.pkl
models/douzero/farmer_weights.pkl
```
> 若暂未放置上述 `.pkl` 文件，系统将自动使用内置的经典场 EV 评分模型 (沿用 `0.2 / 0.4 / 0.5` 叫抢阈值与 `1.5` 明牌阈值)，不影响正常运行。

## 3. YOLO 28 类角标权重 (二期可选)
```
models/yolo_cards_28.pt
```
