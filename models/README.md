# 当前模型准备

使用 Python 3.11，在项目根目录执行 `python -m scripts.prepare_assets` 下载三套 WP 权重到 `models/douzero_official/douzero_WP/`。文件名为 `landlord.ckpt`、`landlord_down.ckpt`、`landlord_up.ckpt`。使用 `--check` 可离线检查。已有不同权重时脚本会停止，保留原文件。

模型结构来自 [kwai/DouZero](https://github.com/kwai/DouZero)。本次实验用到的三份文件与 [DouZero_API 固定版本](https://github.com/pineoncellar/DouZero_API/tree/ca8c841552e08d602ad326d2c7450b683bf41226/baselines/douzero_WP) 逐字节相同。下载地址与 SHA-256 摘要见 [prepare_assets.py](../scripts/prepare_assets.py)。无法直连时可从已验证的机器复制这三个文件到单独目录，再运行 `python -m scripts.prepare_assets --wp-dir 路径`。

加 `--vision` 会从仓库的 `runs/detect/runs/detect/cards15/weights/best.pt` 校验并复制 `models/yolo_cards_15.pt`。加 `--phone` 同时准备视觉模型并从 [scrcpy 官方发布页](https://github.com/Genymobile/scrcpy/releases/tag/v5.1) 获取视频服务端。执行 `python -m scripts.prepare_assets --phone --check` 可验证全部五个文件。额外资源各自沿用来源许可。手机环境详见[训练交接指南](../AI_HANDOFF.md)。

## 历史实验的可选权重

以下目录与推荐属于旧版基线。当前无需为叫牌和加倍下载未标定权重。不要将旧权重覆盖到 WP 目录。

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
