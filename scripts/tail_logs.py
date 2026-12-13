"""日志查看器 (薄封装, 逻辑在 utils/logging_setup.py).

用法:
    python scripts/tail_logs.py --tail 50              # 最近 50 条 WARNING 及以上
    python scripts/tail_logs.py --tail 20 --level ERROR
    python -m utils.logging_setup --tail 50             # 等价写法
"""
from __future__ import annotations

import sys
from pathlib import Path

# 允许从项目根目录直接运行: python scripts/tail_logs.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.logging_setup import _main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(_main())
