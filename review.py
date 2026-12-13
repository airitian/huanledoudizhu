"""可选局后异步复盘模块 (方案第 24、28 页)。

严格纪律:
1. 仅在局后离线/异步调用，严禁接入任何在线出牌决策路径。
2. OpenAI 兼容接口密钥只从环境变量 OPENAI_API_KEY 读取，严禁写进配置或仓库。
3. 失败只丢弃复盘报告，绝不影响正常打牌。

路径口径: 账本与复盘输出路径默认相对仓库根目录解析
(Path(__file__).resolve().parents[0], 本文件就在仓库根), 不依赖 CWD。

结算结果说明: 账本里 win / net_beans 为 null 表示"结果未知"
(结算分析尚未实现, 见 utils/ledger.py), 复盘不得把 null 当成胜负结论。
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from utils.config_loader import load_config

# 仓库根目录 (本文件位于仓库根); 相对路径一律以此为锚点, 不用 CWD。
REPO_ROOT = Path(__file__).resolve().parents[0]

logger = logging.getLogger("huanledoudizhu.review")

REVIEW_SYSTEM_PROMPT = (
    "你是经典洗牌模式斗地主复盘分析师。请严格基于提供的 JSONL 对局账本，"
    "找出关键转折手、疑似失误手及降级/托管影响，只输出合法 JSON："
    '{"summary": "...", "suspicious_turns": [{"turn_index": 0, "reason": "..."}], "tuning_suggestions": ["..."]}'
)


def _resolve_repo_relative(p: str | Path) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def review_game_record(game_record: Dict[str, Any], review_cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not review_cfg.get("enabled", False):
        return None
    api_key_env = str(review_cfg.get("api_key_env", "OPENAI_API_KEY"))
    base_url_env = str(review_cfg.get("base_url_env", "OPENAI_BASE_URL"))
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        return None

    try:
        from openai import OpenAI  # type: ignore
    except ImportError:
        return None

    base_url = os.environ.get(base_url_env, "").strip() or None
    client = OpenAI(api_key=api_key, base_url=base_url)

    try:
        resp = client.chat.completions.create(
            model=str(review_cfg.get("model", "gpt-4o-mini")),
            temperature=float(review_cfg.get("temperature", 0.2)),
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(game_record, ensure_ascii=False)},
            ],
            timeout=25.0,
        )
        content = resp.choices[0].message.content or "{}"
        parsed = json.loads(content)
        out_dir = _resolve_repo_relative("logs/reviews")
        out_dir.mkdir(parents=True, exist_ok=True)
        gid = game_record.get("game_id", "unknown")
        (out_dir / f"{gid}_review.json").write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
        return parsed
    except Exception:
        return None


def trigger_async_review(game_record: Dict[str, Any], review_cfg: Dict[str, Any]) -> None:
    if not review_cfg.get("enabled", False):
        return
    t = threading.Thread(
        target=review_game_record,
        args=(game_record, review_cfg),
        daemon=True,
        name="post-game-review",
    )
    t.start()


def iter_ledger_records(ledger_path: str | Path):
    """逐行读账本, 每行独立 try/except: 最后一行可能因崩溃/轮转截断,
    坏行只跳过并告警, 不让整本账本读不出来。"""
    p = _resolve_repo_relative(ledger_path)
    if not p.exists():
        print(f"账本文件不存在: {p}")
        return
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[review] 跳过截断/损坏行 {p}:{lineno}: {exc} (只跳过本行, 其余行继续复盘)")
                continue


def main() -> None:
    parser = argparse.ArgumentParser(description="离线对局 JSONL 复盘工具 (不影响实战)")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--ledger", default="logs/games.jsonl")
    parser.add_argument("--last", type=int, default=1, help="复盘最近 N 局")
    args = parser.parse_args()

    cfg = load_config(args.config_dir)
    review_cfg = dict(cfg.strategy.get("review", {}))
    # CLI 模式显式强制开启复盘: 即使 config review.enabled=false 也覆盖,
    # 仅本次 CLI 运行有效, 不改配置文件; 必须明确打出来, 不能静默。
    if not review_cfg.get("enabled", False):
        msg = ("[review] 注意: config review.enabled=false, 但 CLI 模式已显式强制开启复盘 "
               "(仅本次 review.py 运行有效, 配置文件未改动)")
        print(msg)
        logger.warning(msg)
    review_cfg["enabled"] = True

    records = list(iter_ledger_records(args.ledger))
    if not records:
        print(f"账本为空或无可复盘记录: {_resolve_repo_relative(args.ledger)}")
        return
    for rec in records[-args.last :]:
        res = review_game_record(rec, review_cfg)
        print(f"[{rec.get('game_id')}] ->", json.dumps(res, ensure_ascii=False, indent=2) if res else "跳过 (未配置 OPENAI_API_KEY 或调用失败)")


if __name__ == "__main__":
    main()
