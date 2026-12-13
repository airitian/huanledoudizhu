"""运行时日志: 控制台 + 轮转文件 + 结构化 JSONL, 带错误码与查问题提示.

与 utils/ledger.py 的分工:
- 本模块 = 运行时日志 (程序在干什么、哪里出问题了), 写 logs/app.log / logs/app.jsonl,
  出问题先查这里.
- ledger.py = 对局账本 (每局胜负、每手来源), 写 logs/games.jsonl, 只记账不自动学习.

用法 (main.py 启动时调用一次):
    from utils.logging_setup import setup_logging
    setup_logging(cfg.strategy.get("logging", {}))

查问题:
    python -m utils.logging_setup --tail 50          # 最近 50 条 ERROR/WARNING
    python scripts/tail_logs.py --tail 50 --level ERROR
    grep E_STATE_DESYNC logs/app.log                 # 按错误码过滤

安全红线: 绝不记录任何密钥/Token/密码. 本模块会对消息做脱敏处理
(api_key/token/password/secret 等键值会被替换为 ***), 配置里也只允许
写环境变量名, 不允许写密钥值.
"""
from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import re
import sys
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, Optional

LOGGER_NAME = "huanledoudizhu"
DEFAULT_LEVEL = "INFO"
DEFAULT_LOG_FILE = "logs/app.log"
DEFAULT_JSONL_FILE = "logs/app.jsonl"
DEFAULT_MAX_BYTES = 5 * 1024 * 1024  # 5 MB
DEFAULT_BACKUP_COUNT = 5

# ---------------------------------------------------------------------------
# 错误码目录: code -> 查问题提示 (hint). 每个 ERROR/WARNING 都必须带 error_code,
# 日志里能直接看到去哪里查 (日志文件 / 账本 / 快照图).
# ---------------------------------------------------------------------------
ERROR_CODES: Dict[str, str] = {
    "E_ADB_DISCONNECT": "查 ADB 连接: adb devices 是否能看到手机; 换数据线/USB 口; 手机确认授权弹窗; 再看 logs/app.log 同一时间段的连接日志.",
    "E_CAPTURE_TIMEOUT": "查取帧: logs/app.log 看 measured_u2_ms 是否 >300ms, 应切 scrcpy/minicap 流式取帧; 检查手机是否亮屏、前台、未锁屏.",
    "E_VISION_LOW_CONF": "查识别: logs/snapshots/ 里同时间的快照图 + 对应 .json 上下文; 检查模板是否齐全 (vision/templates/), 光线/皮肤是否变化.",
    "E_STATE_DESYNC": "查状态: logs/app.log 搜 desync 原因; 对照 logs/games.jsonl 本局 turns 与 logs/snapshots/ 快照; 本局已降级纯规则, 下局重新初始化.",
    "E_ENGINE_TIMEOUT": "查引擎: logs/app.log 看引擎耗时/超时; 检查 models/ 权重是否存在、GPU/CPU 是否正常; 超时会自动降级纯规则.",
    "E_EXEC_CORRECTION_FAIL": "查执行: logs/snapshots/ 里 exec_play_failed 快照; 检查手牌坐标是否漂移、智能选牌是否多带/少带; 本手已放弃并重同步.",
    "E_HOSTED": "查托管: logs/snapshots/ 里 hosted_detected 快照; 检查是否单回合超时 (>4s 硬上限) 或网络波动; 已自动点取消托管, 3 秒内未解除会继续重试.",
    "E_POPUP_STUCK": "查弹窗: logs/snapshots/ 里 exception_stuck 快照; 看是哪种弹窗 (破产补助/领豆/礼包); 通用叉号未命中时需补模板到 vision/templates/popups/.",
    "E_TBD_MISSING": "查标定: config/regions.yaml 里 null 的 TBD 项; 用 python -m vision.calibrate --tbd <name> 补采, 或仅调试时加 --allow-partial-tbd.",
    "E_CONFIG_INVALID": "查配置: config/strategy.yaml 与 config/regions.yaml 格式与取值; 对照 README 快速开始与 logs/app.log 启动时的报错.",
    # 以下为目录扩展码 (同样带 hint, 供加载类失败使用):
    "E_ENGINE_LOAD": "查权重: models/ 下对应权重文件是否存在、文件名是否含 resnet 与模型结构匹配; 缺权重时自动走纯规则, 不阻塞启动.",
    "E_VISION_TEMPLATES_MISSING": "查模板: vision/templates/ 下对应目录是否为空; 用 vision/calibrate.py 裁剪模板, 或先跑 binary_15 备选模式对比.",
}

# 脱敏: 绝不把密钥写进日志. 匹配 api_key/token/password/secret 等键值形式.
_SECRET_RE = re.compile(
    # 长形式优先 (access_token/auth_token 在裸 token 之前), 否则 "token:" 本身漏脱敏.
    r"(?i)(api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password|passwd)\s*[:=]\s*"
    r"([\"']?)([^\s\"',;}]+)\2"
)


def redact(text: str) -> str:
    """把消息里的密钥类键值替换为 ***. 只处理文本, 不改业务逻辑."""
    if not isinstance(text, str):
        return text
    return _SECRET_RE.sub(lambda m: f"{m.group(1)}=***", text)


def get_hint(error_code: Optional[str]) -> str:
    if not error_code:
        return "-"
    return ERROR_CODES.get(error_code, "未知错误码, 查 logs/app.log 上下文与 logs/snapshots/ 快照.")


# ---------------------------------------------------------------------------
# 上下文: game_id / phase, 用 ContextVar 携带, 日志格式里自动带上.
# ---------------------------------------------------------------------------
_game_id_var: ContextVar[str] = ContextVar("hlddz_game_id", default="-")
_phase_var: ContextVar[str] = ContextVar("hlddz_phase", default="-")


def set_log_context(game_id: Optional[str] = None, phase: Optional[str] = None) -> None:
    """设置当前日志上下文 (main.py 在开局/状态切换时调用)."""
    if game_id is not None:
        _game_id_var.set(str(game_id))
    if phase is not None:
        _phase_var.set(str(phase))


def get_log_context() -> Dict[str, str]:
    return {"game_id": _game_id_var.get(), "phase": _phase_var.get()}


class _ContextFilter(logging.Filter):
    """给每条记录补 game_id/phase/error_code/hint, 并对消息脱敏."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.game_id = _game_id_var.get()  # type: ignore[attr-defined]
        record.phase = _phase_var.get()  # type: ignore[attr-defined]
        record.error_code = getattr(record, "error_code", "-")  # type: ignore[attr-defined]
        record.hint = get_hint(record.error_code if record.error_code != "-" else None)  # type: ignore[attr-defined]
        # 脱敏: 只处理字符串消息与字符串参数, 不改动其它字段
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(redact(a) if isinstance(a, str) else a for a in record.args)
        elif isinstance(record.args, dict):
            record.args = {k: (redact(v) if isinstance(v, str) else v) for k, v in record.args.items()}
        return True


class _JsonFormatter(logging.Formatter):
    """结构化 JSON 行: 每行一个 JSON 对象, 方便 grep / jq / tail_logs 解析."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "game_id": getattr(record, "game_id", "-"),
            "phase": getattr(record, "phase", "-"),
            "error_code": getattr(record, "error_code", "-"),
            "hint": getattr(record, "hint", "-"),
            "message": redact(record.getMessage()),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


TEXT_FORMAT = "%(asctime)s [%(levelname)s] %(name)s game=%(game_id)s phase=%(phase)s code=%(error_code)s: %(message)s | hint=%(hint)s"


def _level(name: Any, default: str = DEFAULT_LEVEL) -> int:
    try:
        return getattr(logging, str(name or default).upper())
    except AttributeError:
        return logging.INFO


def setup_logging(logging_cfg: Optional[Dict[str, Any]] = None) -> logging.Logger:
    """配置一次全局日志, 返回项目根 logger ("huanledoudizhu").

    logging_cfg 来自 config/strategy.yaml 的 logging 节:
        level: INFO | DEBUG | WARNING ...
        console_level: INFO
        file: logs/app.log
        jsonl: logs/app.jsonl
        max_bytes: 5242880 (5 MB)
        backup_count: 5
    未传配置时用默认值. 重复调用不会重复加 handler.
    """
    cfg = dict(logging_cfg or {})
    level = _level(cfg.get("level", DEFAULT_LEVEL))
    console_level = _level(cfg.get("console_level", cfg.get("level", DEFAULT_LEVEL)))
    log_file = Path(str(cfg.get("file", DEFAULT_LOG_FILE)))
    jsonl_file = Path(str(cfg.get("jsonl", DEFAULT_JSONL_FILE)))
    max_bytes = int(cfg.get("max_bytes", DEFAULT_MAX_BYTES))
    backup_count = int(cfg.get("backup_count", DEFAULT_BACKUP_COUNT))

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(min(level, console_level))
    logger.propagate = False
    ctx_filter = _ContextFilter()

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.handlers.RotatingFileHandler)
               for h in logger.handlers):
        console = logging.StreamHandler(sys.stdout)
        console.setLevel(console_level)
        console.setFormatter(logging.Formatter(TEXT_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
        console.addFilter(ctx_filter)
        logger.addHandler(console)

    def _rotating(path: Path, formatter: logging.Formatter) -> logging.Handler:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(
            str(path), maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
        )
        handler.setLevel(level)
        handler.setFormatter(formatter)
        handler.addFilter(ctx_filter)
        return handler

    if not any(isinstance(h, logging.handlers.RotatingFileHandler)
               and getattr(h, "baseFilename", "") == str(log_file.resolve())
               for h in logger.handlers):
        logger.addHandler(_rotating(log_file, logging.Formatter(TEXT_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")))
    if not any(isinstance(h, logging.handlers.RotatingFileHandler)
               and getattr(h, "baseFilename", "") == str(jsonl_file.resolve())
               for h in logger.handlers):
        logger.addHandler(_rotating(jsonl_file, _JsonFormatter()))

    return logger


def get_logger(name: str) -> logging.Logger:
    """模块 logger: 统一挂在 huanledoudizhu 之下, 共享 handler 与上下文."""
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


# ---------------------------------------------------------------------------
# 带错误码的日志快捷方式: 保证每条 ERROR/WARNING 都有 code + hint.
# 用法: log_error(logger, "E_STATE_DESYNC", "守恒失败: %s", reason)
# ---------------------------------------------------------------------------
def log_with_code(logger: logging.Logger, level: int, error_code: str, msg: str, *args: Any) -> None:
    logger.log(level, msg, *args, extra={"error_code": error_code})


def log_error(logger: logging.Logger, error_code: str, msg: str, *args: Any) -> None:
    log_with_code(logger, logging.ERROR, error_code, msg, *args)


def log_warning(logger: logging.Logger, error_code: str, msg: str, *args: Any) -> None:
    log_with_code(logger, logging.WARNING, error_code, msg, *args)


# ---------------------------------------------------------------------------
# 日志查看器: python -m utils.logging_setup --tail 50 [--level ERROR] [--log-dir logs]
# 优先读结构化 logs/app.jsonl, 没有则回退读 logs/app.log 文本.
# ---------------------------------------------------------------------------
def tail_logs(log_dir: str = "logs", limit: int = 50, level: str = "WARNING") -> list[Dict[str, Any]]:
    """返回最近 limit 条 >= level 的日志 (每条含 level/error_code/message/snapshot 提示)."""
    min_level = _level(level, "WARNING")
    rows: list[Dict[str, Any]] = []
    jsonl_path = Path(log_dir) / "app.jsonl"
    log_path = Path(log_dir) / "app.log"
    if jsonl_path.exists():
        lines = jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in reversed(lines):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if _level(obj.get("level", "INFO")) < min_level:
                continue
            rows.append(obj)
            if len(rows) >= limit:
                break
        rows.reverse()
        return rows
    if log_path.exists():
        for line in reversed(log_path.read_text(encoding="utf-8", errors="replace").splitlines()):
            lvl = "INFO"
            for cand in ("ERROR", "WARNING", "CRITICAL"):
                if f"[{cand}]" in line:
                    lvl = cand
                    break
            if _level(lvl) < min_level:
                continue
            rows.append({"ts": line[:19], "level": lvl, "message": line, "error_code": "-", "hint": "-"})
            if len(rows) >= limit:
                break
        rows.reverse()
    return rows


def _main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="查看 huanledoudizhu 运行日志 (最近的 ERROR/WARNING)")
    parser.add_argument("--tail", type=int, default=50, help="显示最近 N 条 (默认 50)")
    parser.add_argument("--level", default="WARNING", help="最低级别: ERROR / WARNING / INFO (默认 WARNING)")
    parser.add_argument("--log-dir", default="logs", help="日志目录 (默认 logs)")
    args = parser.parse_args(argv)
    rows = tail_logs(args.log_dir, limit=args.tail, level=args.level)
    if not rows:
        print(f"在 {args.log_dir}/ 下没有 >= {args.level} 的日志. 先跑一次 main.py, 日志会写到 logs/app.log 与 logs/app.jsonl.")
        print("查问题三步: 1) python -m utils.logging_setup --tail 50  2) grep <错误码> logs/app.log  3) 对照 logs/games.jsonl + logs/snapshots/ 快照.")
        return 0
    for r in rows:
        code = r.get("error_code", "-")
        print(f"{r.get('ts', '')} [{r.get('level', '')}] code={code} game={r.get('game_id', '-')} phase={r.get('phase', '-')}: {r.get('message', '')}")
        hint = r.get("hint", "-")
        if hint and hint != "-":
            print(f"    -> {hint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
