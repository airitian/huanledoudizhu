# huanledoudizhu — 欢乐斗地主手机安卓版 AI 自动打牌系统

## 从这里接手训练

先读 [AI 训练交接指南](AI_HANDOFF.md)。内含环境安装、可直接解压的 120 局训练样本、三个角色的微调方法、同牌评估、历史实验和下一轮建议。离线训练无需手机。最新基线使用三套 DouZero WP 权重、15 类 YOLO 和 0.10 的首叫门槛。

- [获取并校验权重](models/README.md) · [训练样本与实测记录](experiments/training_smoke/) · [12,000 组竞叫对照](experiments/wp_20261224/landlord_model_report.md)
- 已有 Python 3.11 环境时，在仓库根目录执行以下命令可完成一次地主下家训练和独立评估。输出保存在 `artifacts/`，不会自动修改手机配置。

```bash
python -m pip install -r requirements-training.txt
python -m scripts.prepare_assets
python -m zipfile -e experiments/training_smoke/self_play_120.zip artifacts/example
python -m scripts.train_wp --data artifacts/example/train.jsonl --role landlord_down --out artifacts/down-demo
python -m scripts.evaluate_wp --run artifacts/down-demo --seed 2200000 --games 120
```

## 原项目说明

以下保留原始架构与开发历史。涉及权重、启动方式和视觉参数时，优先采用本分支的交接指南和 `config/` 配置。


基于《欢乐斗地主手机版 AI 自动打牌完整方案 (修订版 v2.2)》，参考 [kwai/DouZero](https://github.com/kwai/DouZero) 与 [Liberations/DouZero_For_HLDDZ_FullAuto](https://github.com/Liberations/DouZero_For_HLDDZ_FullAuto) 设计的**五层解耦 + 独立日志评估层**安卓自动化项目。

> **核心定位**: 电脑做大脑，手机做手。通过 USB/ADB 连接安卓手机，低延迟流式取帧识牌，本地执行 **EV 叫牌/加倍 + DouZero 强基座 + 残局 Alpha-Beta/PIMC 算杀 + 纯规则兜底**，再用 `uiautomator2` 带随机抖动点击回传手机。不读内存、不抓包、不修改游戏数据。

---

## 架构总览

```text
第 1 层 设备与采集层   device/adb_client.py, screen_capture.py   (scrcpy/minicap 流式 <50ms + u2 Jitter 点击)
第 2 层 视觉识别层     vision/detector_opencv.py, detector_yolo.py (28类红黑角标 + 0-20数字 + 15列记牌器)
第 3 层 游戏状态层     game/card_rules.py, state.py, state_machine.py (54张守恒 + 记牌器差分 + 10态状态机)
第 4 层 策略决策层     strategy/bid_double.py, engine_adapter.py, endgame_solver.py, rule_fallback.py, router.py
第 5 层 执行与恢复层   controller/executor.py, recovery.py       (从右往左整组点选 + 3秒解托管 + 15秒看门狗)
独立层  日志与复盘层   utils/ledger.py, review.py                (只记账 JSONL + 异常快照 + 可选局后异步复盘)
```

### 方案红线 (代码级强制约束)
1. **模式锁定经典场**: `config/strategy.yaml` 写死 `mode: classic`，不保留不洗牌选项；`config_loader.py` 启动即校验。
2. **TBD 区域不盲猜**: `config/regions.yaml` 已合入 20:9 (2400×1080) 四图实测坐标，6 项未实测 TBD 保持 `null`，启动未标定直接报错。其中 `btn_unhost` 为无人值守启动拦截项：未标定时只允许显式 `--allow-partial-tbd` 启动（此时 HOSTED 恢复禁用，一旦托管即停机）。
3. **取帧 300ms 红线**: 单帧截屏 > 300ms 自动切流式取帧，永远取最新帧丢弃积压。
4. **状态不同步禁调深度模型**: 54 张守恒失败或漏看无法唯一反推时，置 `state_synced=False`，本局自动降级纯规则策略，绝不硬凑历史。
5. **大模型退出在线路径**: 仅 `review.py` 可在结算后异步复盘，密钥只从环境变量 `OPENAI_API_KEY` 读取。
6. **禁止裸固定坐标点击**: 业务层所有点击强制经 `AdbDeviceClient.jitter_click` 施加 `±5-12px` 抖动与 `80-180ms` 随机间隔。

---

## 快速开始

### 1. 环境准备
- Python `>= 3.9` (Windows / macOS 均可)
- 安卓手机开启 **开发者选项 -> USB 调试**；小米 / OPPO / vivo (Android 14+) 须额外开启 **USB 调试 (安全设置)** 或关闭权限监控，避免模拟点击被静默拦截。

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
# 检查 ADB 连接并初始化手机端 uiautomator2 服务:
adb devices
python -m uiautomator2 init
```
> 若进入第二阶段训练/部署 YOLO 28 类检测器，再安装: `pip install -r requirements-yolo.txt`

### 2. 下载并放置模型权重
请查看 [`models/README.md`](models/README.md)，从 `kwai/DouZero` 或 `DouZero_For_HLDDZ_FullAuto` 下载预训练权重放到 `models/douzero/` 目录。  
（未放权重时，系统仍可通过内置经典 EV 模型 + 残局算杀 + 零依赖纯规则完整跑通阶段三闭环。）

### 3. 运行单元测试与离线验收
```bash
pytest -v
python -m scripts.run_offline_eval --num-states 500
python main.py --dry-run --max-loops 5
# 用真实截图目录做脚本帧干跑 (detect->decide->execute, 点击被 stub):
python main.py --dry-run --dry-run-frames fixtures/frames
```
> 注意：不带 `--dry-run-frames` 的 `--dry-run` 只验证装配与启动，BIDDING / DOUBLING / PLAYING / SETTLEMENT 等阶段均未演练，不得当作全链路通过；离线验收在未放 DouZero 权重时只验收纯规则兜底，不代表 DouZero 出牌质量。

### 3.1 日志: 出问题先查这里
运行时日志与对局账本分工不同, 详见 [`logs/README.md`](logs/README.md):
- `logs/app.log` — 运行时文本日志 (控制台同款, 带错误码与查法提示), 5 MB × 5 轮转
- `logs/app.jsonl` — 结构化日志 (每行一个 JSON, 方便 grep/jq)
- `logs/games.jsonl` — 对局账本 (每局一行, 只记账不自动学习; 超 50MB 或 1000 局自动轮转)
- `logs/snapshots/` — 异常快照 (出问题那一刻的截图 + 上下文 JSON)

> **结算结果尚未实现**：当前 detector 不输出结算胜负 / 倍数 / 欢乐豆变化字段，`logs/games.jsonl` 里的 `win` / `net_beans` 为 `null` 表示“结果未知”，不是打平或未输；复盘不得据此做胜负分析。弹窗第 1 层在模板缺失时用 OpenCV 轮廓启发式扫描通用 ×（best-effort，找不到是正常结果，不保证命中）。

```bash
# 最近 50 条 WARNING 及以上, 每条带错误码与查法提示
python -m utils.logging_setup --tail 50
python scripts/tail_logs.py --tail 20 --level ERROR

# 按错误码过滤, 再对照账本与快照定位到那一局/那一帧
grep E_STATE_DESYNC logs/app.log
grep <game_id> logs/games.jsonl
ls -lt logs/snapshots/ | head
```
日志级别在 `config/strategy.yaml` 的 `logging` 节调 (`level`/`console_level`, 默认 INFO,
复现问题时可临时改 DEBUG). 日志已对 `api_key/token/password/secret` 类键值脱敏,
且 `logs/*.log` 已进 `.gitignore`, 不会进版本库.

### 4. 分阶段真机实施
- **阶段一 · 连通性、触控权限与 100 帧测速验收**:
  ```bash
  python -m scripts.verify_env --frames 100
  ```
  默认做无点击的 u2 触控通道检查（不再点屏幕中心）；另含 5 秒窗口 distinct 新帧验收（窗口内无新帧即失败）。如需一次真实点击测试，加 `--click-test`（只点画布左上角非交互安全点）。
- **阶段一 · 清零 regions.yaml 的 TBD 标定项并裁剪模板**:
  ```bash
  python -m vision.calibrate --tbd my_played
  python -m vision.calibrate --opp-hat left
  python -m vision.calibrate --opp-hat right
  python -m vision.calibrate --measure-offset-y
  python -m vision.calibrate --tbd btn_doubling
  python -m vision.calibrate --tbd btn_unhost
  python -m vision.calibrate --tbd btn_continue
  ```
- **阶段三 / 四 / 五 · 启动主程序**:
  ```bash
  # 人工进房阶段三联调 (允许部分 TBD 尚未补齐):
  python main.py --allow-partial-tbd
  # 全标定完成后无人值守长跑:
  python main.py
  ```

### 5. 可选局后复盘 (离线)
```bash
cp .env.example .env
# 设置环境变量 OPENAI_API_KEY 后执行:
python review.py --ledger logs/games.jsonl --last 1
```

---

## 免责声明
本项目仅供计算机视觉、强化学习与自动化测试技术学习交流，请勿用于违反游戏服务条款的用途。测试阶段请务必使用小号与低倍经典场，并注意控制设备发热与连打节律。
