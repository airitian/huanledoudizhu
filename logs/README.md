# 日志在哪里, 出问题怎么查

本目录是运行时日志 + 对局账本的唯一出口. 出问题先看这里, 不要只凭终端滚动输出猜.

## 文件一览

| 文件 | 是什么 | 谁写的 |
|---|---|---|
| `app.log` | 运行时文本日志 (控制台同款, 带时间/级别/模块/game_id/phase/错误码/提示), 5 MB 轮转, 保留 5 个旧文件 (`app.log.1` … `app.log.5`) | `utils/logging_setup.py` |
| `app.jsonl` | 结构化日志, 每行一个 JSON (`ts/level/logger/game_id/phase/error_code/hint/message`), 方便 `grep` / `jq` / 脚本解析, 同样 5 MB × 5 轮转 | `utils/logging_setup.py` |
| `games.jsonl` | 对局账本, 每局一行 (胜负/角色/倍数/每手来源与耗时/是否降级或托管), 只记账不自动学习 | `utils/ledger.py` |
| `snapshots/` | 异常快照: 出问题那一刻的截图 `.png` + 上下文 `.json` (同名), 仅在低置信度/守恒失败/选牌纠正失败/弹窗卡死/托管时保存 | `utils/ledger.py` |

> 注意: `app.log` / `app.jsonl` / `games.jsonl` / `snapshots/` 都在 `.gitignore` 里,
> 不会进版本库. 发问题截图给别人排查时, 只发脱敏后的日志片段, 不要发含密钥的内容
> (日志本身已对 `api_key/token/password/secret` 类键值脱敏为 `***`).

## 出问题三步查

```bash
# 1) 最近 50 条 WARNING 及以上, 每条带错误码与查法提示
python -m utils.logging_setup --tail 50
python scripts/tail_logs.py --tail 20 --level ERROR

# 2) 按错误码过滤 (把 E_XXX 换成日志里看到的码)
grep E_STATE_DESYNC logs/app.log
grep E_CAPTURE_TIMEOUT logs/app.jsonl

# 3) 对照账本与快照定位到那一局/那一帧
grep <game_id> logs/games.jsonl
ls -lt logs/snapshots/ | head
```

## 错误码速查

| 错误码 | 大概原因 | 先看哪里 |
|---|---|---|
| `E_ADB_DISCONNECT` | ADB 断连 / 手机没授权 | `adb devices`, 换线换口, 手机授权弹窗 |
| `E_CAPTURE_TIMEOUT` | 取帧 >300ms, 未切流式 | `logs/app.log` 里 `measured_u2_ms`, 切 scrcpy/minicap |
| `E_VISION_LOW_CONF` | 识别置信度低 / 模板缺失 | `logs/snapshots/` 同时间快照, `vision/templates/` |
| `E_STATE_DESYNC` | 54 张守恒失败 / 漏看一手 | `logs/app.log` 的 desync 原因, `games.jsonl` 本局 turns, 快照 |
| `E_ENGINE_TIMEOUT` | 引擎超时 / 推理异常 | `logs/app.log` 引擎耗时, `models/` 权重 |
| `E_EXEC_CORRECTION_FAIL` | 选牌纠正 2 次仍不一致 | `logs/snapshots/` 里 `exec_play_failed` 快照 |
| `E_HOSTED` | 被系统托管 | `logs/snapshots/` 里 `hosted_detected` 快照, 单回合是否超 4s |
| `E_POPUP_STUCK` | 未知弹窗卡死 15s | `logs/snapshots/` 里 `exception_stuck` 快照, 补 `vision/templates/popups/` 模板 |
| `E_TBD_MISSING` | 标定 TBD 项为空 | `config/regions.yaml`, `python -m vision.calibrate --tbd <name>` |
| `E_CONFIG_INVALID` | 配置错误 / 权重缺失 | `config/strategy.yaml`, `config/regions.yaml`, `models/` |

完整目录与提示见 `utils/logging_setup.py` 里的 `ERROR_CODES`.

## 日志级别怎么调

`config/strategy.yaml` 的 `logging` 节:

```yaml
logging:
  level: "INFO"          # 文件与 JSONL 级别, 想看更细改成 DEBUG
  console_level: "INFO"  # 终端级别
  file: "logs/app.log"
  jsonl: "logs/app.jsonl"
  max_bytes: 5242880     # 单个文件 5 MB
  backup_count: 5        # 保留 5 个旧文件
```

改完重启 `main.py` 生效. 日志量大的长跑建议保持 INFO, 只在复现某个问题时临时开 DEBUG.
