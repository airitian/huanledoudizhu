# AI 训练交接指南

更新于 2026-12-24（审计版 optimize/douzero-audit-v2）。目标是在经典洗牌模式下提高本方胜率，并控制出牌延迟和误操作。建议先读本页，再读[首叫与地主模型报告](experiments/wp_20261224/landlord_model_report.md)。本分支可以独立完成模型下载、模拟发牌、轨迹收集、训练和候选评估。离线工作无需手机、API 密钥或在线大模型。

## 1. 当前结论和下一步

| 项目 | 当前状态 | 下一步 |
|---|---|---|
| 三个角色 | `landlord`、`landlord_down`、`landlord_up` 均使用 WP LSTM | 先单独训练地主下家，保持地主和另一位农民不变 |
| 叫牌 | 首叫 > 0.00，抢 ≥ 0.40，再抢 > 0.50（20000组独立验证：仅降首叫+0.33~0.62pp） | 仅模拟胜率口径，未建模欢乐豆/倍数；真机复核豆子收益 |
| 农民配合 | partner_last/pressure/cover/bomb/two_turn 启用；teammate_protection、exit_guard、残局搜索已关闭（消融有害） | 新规则先单规则消融，再组合；队友为真人时队友保护收益另测 |
| 炸弹和残局 | 简单提前开炸表现更差，地主强制拦截未带来净收益 | 查阅反事实明细，避免重复试验。新规则先单独测，再与其他规则组合 |
| 手机 | 2400×1080 经典场，cards15 YOLO，状态同步后才使用模型 | 没有本轮真机验证。离线确认收益后再做单局验证 |

当前主要对照中，使用三项农民配合规则、关闭随机残局搜索，三个模拟对手风格各 2,400 组，降低首叫门槛使本方跨身份胜率从 38.99% 升到 41.06%。约 76% 的净收益来自少重发。实际对手可能更常抢地主。固定身份下 WP 地主在 1,100 副赢了 55.36%。旧报告中的 60.33% 来自固定 ResNet 地主时的一批农民胜率。三者的角色、发牌与对手不同，请分别报告。

## 2. 在独立目录启动

以下命令在仓库根目录执行。使用 64 位 Python 3.11。训练只需要源码和 `requirements-training.txt`。原仓库包含大批图片、训练输出和 Git LFS 文件，训练机可只取源码和模拟数据。

```bash
git clone --filter=blob:none --no-checkout --single-branch --branch optimize/ai-training-handoff https://github.com/airitian/huanledoudizhu.git
cd huanledoudizhu
git sparse-checkout init --no-cone
git sparse-checkout set --no-cone '/*' '!/dataset/' '!/wheels/' '!/runs/' '!/logs/' '!/*.pt' '!/*.whl'
git checkout
python -m venv .venv
```

PowerShell 用 `.\.venv\Scripts\Activate.ps1`，Linux 用 `source .venv/bin/activate`。也可直接使用该环境的 Python 绝对路径。建议先用 CPU 完成短流程。模型下载器使用 Python 3.11 标准库，若已在另一台电脑下载，请使用 `python -m scripts.prepare_assets --wp-dir 本地WP目录`。详见[权重来源和目录](models/README.md)。

```bash
python -m pip install -r requirements-training.txt
python -m scripts.prepare_assets
python -m scripts.prepare_assets --check
python -m pytest -q tests/test_wp_training.py tests/test_paired_opening.py tests/test_inference_worker.py tests/test_landlord_bombs.py
python -m scripts.run_offline_eval --num-states 500 --require-engine
```

严格验收会在模型未就绪、出现规则降级或局面决策超过时间限制时失败。先查看各角色的加载错误和 CPU 负载。`HLDDZ_TORCH_THREADS` 默认 1。离线推理延迟不包括截图、识别、点击和网络延迟。

## 3. 先复现一次训练

以下路径是新目录。重新运行时换一个输出名，以保留原始结果。示例压缩包内有合成的 120 局、3,941 条记录和一份说明统计。训练集发牌编号为 2100000 至 2100119，评估用 2200000 至 2200119。

```bash
python -m zipfile -e experiments/training_smoke/self_play_120.zip artifacts/example
python -m scripts.train_wp --data artifacts/example/train.jsonl --role landlord_down --out artifacts/down-demo
python -m scripts.evaluate_wp --run artifacts/down-demo --seed 2200000 --games 120
```

`train_wp` 从固定 WP 参数开始，对该角色实际选择的动作做单轮蒙特卡洛价值回归，最小化预测与阵营终局回报的均方误差。默认 Adam、学习率 `1e-5`、批量 `128`、梯度范数上限 `1`。通过 `--epochs`、`--lr`、`--batch-size` 和 `--device cuda:0` 调整。`training.json` 记录样本数、发牌范围、模型和输入摘要。输出是可加载的单角色 `state_dict`，不含优化器状态。每次新训练都从原始 WP 开始，尚不支持中断续训或自动循环更新对手。

`evaluate_wp` 使用 CPU，固定第 0 座为地主，两边用相同三份手牌和底牌，只替换一个角色的模型。按被测角色所属阵营计算胜负。两个农民共享胜利。评估不调用叫牌、手机端规则、残局搜索或视觉模块。若发牌编号与训练区间相交，程序拒绝评估。CSV 文件中每行是一对结果，JSON 中 `gain` 是翻胜数、`loss` 是翻负数、`delta_pp` 是净提升的百分点数。任一方向翻转不足 10 局时，近似区间留空。

[已跑通的小样本记录](experiments/training_smoke/)中，三次实验在同一批 120 副上逐个替换角色。下家 65→65 胜，上家 65→65 胜，地主 55→54 胜。样本只验证流程，未发现可上线的候选。不要把三次对照当成 360 副独立牌。历史结果受 PyTorch 版本和设备数值差异影响，重新保存权重时文件摘要也可能不同。

## 4. 扩大训练并保留独立测试集

```bash
python -m scripts.self_play_collect --games 10000 --seed 3000000 --out artifacts/v1/train.jsonl
python -m scripts.train_wp --data artifacts/v1/train.jsonl --role landlord_down --out artifacts/v1/down --epochs 1 --lr 0.00001
python -m scripts.evaluate_wp --run artifacts/v1/down --seed 4000000 --games 2400
```

建议把 4000000 起的一批当开发集，筛选学习率和策略后，使用 5000000 起的独立 5,000 局确认。冻结测试集后不要反复据此调参。其他角色可将 `--role` 改为 `landlord_up` 或 `landlord` 并使用新输出目录。按当前样本密度，1 万局 JSONL 约 400 MB，实际大小取决于牌局长度。采集使用配置内三个模型贪心自对战，地主按种子轮换，无叫牌和探索。单靠贪心轨迹可能重复原有偏好，建议后续单独研究候选动作分支、不同对手和可控探索。

### 数据约定

- `seed` 标识一副发牌，`game` 是本次采集的局号，`turn` 从 0 开始。按整副牌划分训练和评估，不能打散同局的各手后再切分。
- `role` 顺序是地主、地主下家、地主上家。`infoset` 只使用当前角色可见信息，`other_hand_cards` 是两家剩余牌的合计。禁止用隐藏的对手手牌分配、未来出牌、终局结果或事后最优分支作为模型输入。
- `chosen_action`、`legal_actions` 使用点数字符串列表，过牌是 `[]`。`game/card_rules.py` 的 `ranks_to_env` 转成模型整数。`encode_douzero_obs` 输出牌史 `[B,5,162]` 和含候选动作的特征 `[B,373]` 或 `[B,484]`，后者用于农民。
- `winner_role` 取 `landlord` 或 `farmer`。`role_return` 为当前出牌者阵营胜 `+1`、负 `-1`。`game_result` 与采集汇总中的 `win_rate` 只统计固定座位 0。`chosen_score` 和 `top_actions` 是模型估值，不能直接当胜率。旧版缺少 `seed` 和 `role_return` 的记录需重新生成。
- 每个新模型都先检查合法率、翻胜、翻负、置信区间、不同对手和独立新牌。若收益无法复现，保留原权重。组合规则还需单独对照，训练损失下降无法证明实战胜率提升。手机测试前先完成离线验证。

## 5. 复现历史结果

- [叫牌、炸弹、地主对照与明细](experiments/wp_20261224/landlord_model_report.md)含 12,000 组竞叫、1,100 局地主回放、1,200 局强制拦截。旧 `landlord_variants_*.csv` 的炸弹列曾误计对子，使用 `wp_landlord_bombs_1100.jsonl` 复算。
- [早期农民试验](experiments/farmer_history/wp_farmer_report.md)与[队友收尾复测](experiments/farmer_history/partner_finish_report.md)使用旧地主基线。`scripts.summarize_farmer_trials` 和 `scripts.summarize_partner_finish` 可直接读取归档数据。旧实验脚本中的 `current` 多指原 ResNet，请先检查各脚本的权重映射。重跑旧模型需要额外权重。
- [训练目录验收](experiments/training_smoke/engine-test.txt)和[回归明细](experiments/training_smoke/publish-tests.txt)。本次使用已有 Windows Python 3.11 环境在新检出目录验证，CPU 模型使用 500/500，合法率 100%。62 项测试通过，15 项依赖未公开的真机截图而跳过。旧本机的 75 项结果属于另一轮，不能合并。

## 6. 模块与手机边界

| 任务 | 入口 |
|---|---|
| 发牌、牌型、记牌与同步 | `game/card_rules.py`、`game/state.py`、`game/turn_tracker.py` |
| 模型、推理和超时 | `strategy/douzero_models.py`、`strategy/engine_adapter.py`、`strategy/router.py` |
| 决策与规则 | `strategy/bid_double.py`、`strategy/control.py`、`strategy/pressure.py`、`strategy/endgame_solver.py` |
| 图像和手机 | `vision/detector_yolo.py`、`vision/detector_opencv.py`、`device/scrcpy_video.py`、`single_game.py` |
| 参数 | `config/strategy.yaml`、`config/regions.yaml`、`config/device.yaml` |

手机或视觉开发需要完整工作区。若使用上方稀疏检出，先执行 `git sparse-checkout disable`，留意仓库历史图片和 LFS 占用。安装 `python -m pip install -r requirements.txt`，执行 `python -m scripts.prepare_assets --phone`，然后 `python -m pytest -q -rs`。`requirements-win311.lock` 是原电脑环境快照。`check-offline.cmd` 和 `verify-phone.cmd` 预期 Windows 仓库根目录有 `.venv`。先用 `verify-phone.cmd` 无点击检查，确认设备、分辨率和大厅匹配。`config/device.yaml` 默认留空序列号。勿提交本机序列号、手机录像、截图、凭据、虚拟环境或训练生成物。

训练环境无需启动手机入口。`python single_game.py --one-game` 会实际点击并进入一局，可能消耗欢乐豆。`main.py` 可能连续开局。向其他 AI 交接时默认先离线验证，不把小样本候选自动写进正式配置。真机验证记录需分开统计截图识别、模型调用、点击、托管、胜负和欢乐豆变化。


## 7. 2026-12-24 审计版结论（optimize/douzero-audit-v2）
- 本地推理与 kwai/DouZero 原版等价（1500局面特征/选牌一致，5000副A/B逐局相同）。
- 修复农民 last_move_dict 过牌语义（+2.68~4.24pp）与飞机带单翼对子翼合法性。
- 全策略较纯WP pooled -3.63pp（开发5000副）/-3.66pp（独立5000副），聚类CI见 artifacts/audit_v2/cluster_ci_*.json。
- 农民胜率异常主因竞叫强牌筛选，不是角色映射。
- 汇总见 FINAL_REPORT_20261224.md，审计明细见 AUDIT_V2_20261224.md，原始数据在 artifacts/。
- 回滚：切回 optimize/ai-training-handoff 分支即可，原始WP权重未修改。
- 暂停新增策略与重训出牌模型；真机验证待技术负责人审查后进行。
