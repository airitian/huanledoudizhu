"""可选局后异步复盘模块 (方案第 24、28 页)。

严格纪律:
1. 仅在局后离线/异步调用，严禁接入任何在线出牌决策路径。
2. OpenAI 兼容接口密钥只从环境变量 OPENAI_API_KEY 读取，严禁写进配置或仓库。
3. 失败只丢弃复盘报告，绝不影响正常打牌。
"""
from __future__ import annotations

import argparse
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from utils.config_loader import load_config

REVIEW_SYSTEM_PROMPT = (
    "你是经典洗牌模式斗地主复盘分析师。请严格基于提供的 JSONL 对局账本，"
    "找出关键转折手、疑似失误手及降级/托管影响，只输出合法 JSON："
    '{"summary": "...", "suspicious_turns": [{"turn_index": 0, "reason": "..."}], "tuning_suggestions": ["..."]}'
)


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
        out_dir = Path("logs/reviews")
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


def main() -> None:
    parser = argparse.ArgumentParser(description="离线对局 JSONL 复盘工具 (不影响实战)")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--ledger", default="logs/games.jsonl")
    parser.add_argument("--last", type=int, default=1, help="复盘最近 N 局")
    args = parser.parse_args()

    cfg = load_config(args.config_dir)
    review_cfg = dict(cfg.strategy.get("review", {}))
    review_cfg["enabled"] = True

    p = Path(args.ledger)
    if not p.exists():
        print(f"账本文件不存在: {p}")
        return
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for line in lines[-args.last :]:
        rec = json.loads(line)
        res = review_game_record(rec, review_cfg)
        print(f"[{rec.get('game_id')}] ->", json.dumps(res, ensure_ascii=False, indent=2) if res else "跳过 (未配置 OPENAI_API_KEY 或调用失败)")


if __name__ == "__main__":
    main()
