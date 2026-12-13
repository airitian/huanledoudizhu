"""运行时日志的回归测试: 文件落盘、错误码、脱敏、查看器."""
import json
import logging

from utils.logging_setup import (
    ERROR_CODES,
    get_logger,
    log_error,
    redact,
    set_log_context,
    setup_logging,
    tail_logs,
)


def test_error_codes_have_hints():
    for code in ("E_ADB_DISCONNECT", "E_CAPTURE_TIMEOUT", "E_VISION_LOW_CONF",
                 "E_STATE_DESYNC", "E_ENGINE_TIMEOUT", "E_EXEC_CORRECTION_FAIL",
                 "E_HOSTED", "E_POPUP_STUCK", "E_TBD_MISSING", "E_CONFIG_INVALID"):
        assert code in ERROR_CODES
        assert len(ERROR_CODES[code]) > 10  # 每条码都有可执行的查法提示


def test_redact_never_logs_secrets():
    assert redact("api_key=abc123XYZ") == "api_key=***"
    assert redact("token: abc123XYZ") == "token=***"
    assert "abc123XYZ" not in redact("OPENAI_API_KEY=abc123XYZ")
    assert redact("手牌正常, 无密钥") == "手牌正常, 无密钥"


def test_setup_writes_text_and_jsonl(tmp_path):
    logger = setup_logging({
        "level": "INFO",
        "file": str(tmp_path / "app.log"),
        "jsonl": str(tmp_path / "app.jsonl"),
        "max_bytes": 1024 * 1024,
        "backup_count": 2,
    })
    mod_logger = get_logger("test.module")
    set_log_context(game_id="g_test123", phase="PLAYING")
    log_error(mod_logger, "E_STATE_DESYNC", "守恒失败测试: %s", "test-reason")
    mod_logger.info("普通信息不应带错误码")
    for h in logger.handlers:
        h.flush()

    text = (tmp_path / "app.log").read_text(encoding="utf-8")
    assert "E_STATE_DESYNC" in text and "g_test123" in text and "PLAYING" in text
    rows = [json.loads(line) for line in (tmp_path / "app.jsonl").read_text(encoding="utf-8").splitlines()]
    err = [r for r in rows if r["error_code"] == "E_STATE_DESYNC"]
    assert len(err) == 1
    assert err[0]["level"] == "ERROR" and err[0]["game_id"] == "g_test123"
    assert "hint" in err[0] and len(err[0]["hint"]) > 10


def test_tail_logs_returns_errors_with_code(tmp_path):
    logger = setup_logging({
        "level": "INFO",
        "file": str(tmp_path / "app.log"),
        "jsonl": str(tmp_path / "app.jsonl"),
        "max_bytes": 1024 * 1024,
        "backup_count": 2,
    })
    mod_logger = get_logger("test.tail")
    mod_logger.info("info only")
    log_error(mod_logger, "E_HOSTED", "托管测试")
    for h in logger.handlers:
        h.flush()
    rows = tail_logs(str(tmp_path), limit=10, level="ERROR")
    assert [r["error_code"] for r in rows] == ["E_HOSTED"]
    assert tail_logs(str(tmp_path), limit=10, level="CRITICAL") == []
