# 第八阶段离线回放素材

本分支只放脱敏后的回放素材和标注。代码请使用 `optimize/stage8-validation`。图片来自同一设备的历史牌局，保留原始相对路径、画面尺寸和识牌区域。昵称、余额等区域已遮挡，结算页主要保留操作按钮。请勿将这些帧用作独立实战胜率证据，也不要混入训练集后再拿来评估准确率。

## 如何使用

将数据分支检出到独立目录。进入代码仓库根目录，向回放工具的 `--private-root` 传入本分支根目录的路径。完整性校验可在数据根目录运行 `sha256sum -c SHA256SUMS`。清单覆盖 `logs` 下全部图片与标注。

```sh
git clone --depth 1 --single-branch --branch data/replay-redacted-v1 https://github.com/airitian/huanledoudizhu.git ../replay-data
python -m scripts.history_replay_eval --private-root ../replay-data --out-dir artifacts/replay
```

测试套件还会从代码根目录的 `logs` 直接读取文件。请在独立的临时测试副本中，将数据的 `logs/single_*`、`logs/accuracy_review`、`logs/strategy_review` 和 `logs/calib4` 按同名子目录映射过去。已存在的校准数据可保留。请勿将测试副本的临时改动提交回代码分支。

## 数据和标注

- 831 个 JPG 文件分布在 22 个历史目录中，按内容去重后有 800 张。另有 15 张 `logs/calib4` 校准 PNG 和 5 份标注与历史对照文件。保留重复文件名以便按路径回放。
- 两组标注共引用 120 个 JPG 路径。其他图片可供回归测试与人工复盘，未逐帧标注。对局截图经分区遮挡，场次选择、弹窗和结算画面另行处理。复盘拼图按子图脱敏，不能当成独立牌局。
- 如只需标注图和回归测试所需的图片，数据分支的首个提交 `4fbedb0916034e80bd7e270e35b2bb9cb80bf3a9` 包含 171 张 JPG、15 张 PNG 和全部 5 份标注文件。
- `logs/accuracy_review/labels.txt` 每行是相对路径、我方手牌、左家出牌、右家出牌。T 表示 10，s 为小王，b 为大王，短横线表示空区域。空区域不能直接判定为过牌。
- `logs/accuracy_review/frames.csv` 同一批 60 张图分别有 before 和 after 历史结果。只使用 expected 列作真值，actual 列是旧预测。
- `logs/strategy_review/count_labels.txt` 每行是路径、左余牌、右余牌。对应前述 60 张图片。
- `logs/strategy_review/heldout.txt` 列出 60 张额外余牌图。`counts_validation.txt` 先列路径和左右人工标注，最后两列是历史输出。0 张和没有数字显示应分开统计。
- 跨组按文件 SHA256 去重，额外余牌图保留 58 张，含 104 个正数、2 个零张、10 个无数字位置。两组共用部分牌局。测试时仍需保留两个重复路径。

## 本地复核记录

使用 b57ba76 和 WP、cards15 离线复查。历史原图测试 95 项通过，1 项失败，0 项跳过。原先缺图的 16 项在提供对局素材后有 15 项通过。校准 PNG 脱敏后也逐张复核了 15 项画面断言。`test_second_round_replay` 首手仍是合法过牌，实际来源为 `douzero`，旧测试要求已关闭的 `teammate_lead_protection`。不要为通过测试恢复有害策略。

b57ba76 的回放入口缺少构造参数，须通过 `load_config("config")` 读取配置后调用 `YOLODetector(cfg.regions, cfg.strategy["vision"])`。额外验证集必须排除与标定图相同的哈希。程序在脱敏图片上应重新计分。新版实战的座位、点击、托管率及胜率未采集。
