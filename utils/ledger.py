"""独立日志与评估层: 只记账、不自动学习。

功能:
1. 对局级 JSONL 账本 (每局一行): 对局ID、模式、角色、叫/加倍、倍数、胜负、降级/托管标记、每手来源与耗时。
2. 异常快照: 仅在低置信度、54 张守恒失败、选牌纠正失败、未知弹窗卡死时保存原图与上下文 JSON。
红线: 本模块为纯只写审计层，系统严禁反向读取账本自动修改任何策略参数或权重。

结算结果说明 (M22, 未实现请勿误读):
- 结算胜负/倍数/欢乐豆变化目前**尚未实现结果分析**: 现有 detector
  (vision/types.py DetectionResult) 不输出 settlement_win /
  settlement_net_beans / settlement_final_multiplier 等字段, main.py
  只能在 detector 未来提供时才把已知值传给 finish_game()。
- 在此之前 finish_game() 的 win / net_beans / final_multiplier 参数
  均为 None, 账本里对应字段保持 null, 表示"结果未知", 不是"打平/未输"。
  不要把 null 解读为胜负结论, 复盘也不得据此做胜负分析。

写入保证:
- games.jsonl 追加用 O_APPEND 单次 os.write + fsync (同目录内追加原子性),
  快照 meta 用临时文件 + fsync + os.replace 原子替换。
- 轮转/上限: 账本超过 max_bytes (默认 50MB) 或 max_games (默认 1000 局)
  时轮转到同目录带时间戳的旧文件后重开新账本, 防止无限增长。
- 所有路径默认相对仓库根目录解析 (Path(__file__).resolve().parents[1]),
  不依赖当前工作目录; 传入绝对路径时按绝对路径处理。
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils.logging_setup import get_logger

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

logger = get_logger("utils.ledger")

# 仓库根目录 (utils/ledger.py -> parents[1]); 相对路径一律以此为锚点, 不用 CWD。
REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MAX_BYTES = 50 * 1024 * 1024  # 50MB
DEFAULT_MAX_GAMES = 1000


def _resolve_repo_relative(p: str | Path) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


@dataclass
class TurnRecord:
    turn_index: int
    seat: str
    action_cards: List[str]
    source: str            # douzero | perfectdou | alphadou | endgame | rule_fallback | pass
    state_synced: bool
    latency_ms: float
    countdown_s: Optional[int] = None
    note: str = ""


@dataclass
class GameRecord:
    game_id: str = field(default_factory=lambda: f"g_{int(time.time())}_{uuid.uuid4().hex[:6]}")
    started_at: float = field(default_factory=time.time)
    ended_at: Optional[float] = None
    mode: str = "classic"
    my_role: str = "unknown"       # landlord | landlord_up | landlord_down
    bid_action: str = "none"       # call | rob | pass | none
    double_action: str = "none"    # no_double | double | super_double | none
    final_multiplier: int = 1
    win: Optional[bool] = None     # None = 结果未知 (结算分析未实现, 见模块 docstring)
    net_beans: Optional[int] = None  # None = 结果未知
    degraded: bool = False
    hosted_triggered: bool = False
    popup_events: List[Dict[str, Any]] = field(default_factory=list)
    turns: List[TurnRecord] = field(default_factory=list)


class GameLedger:
    def __init__(
        self,
        ledger_path: str | Path = "logs/games.jsonl",
        snapshots_dir: str | Path = "logs/snapshots",
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_games: int = DEFAULT_MAX_GAMES,
    ):
        # 相对路径锚定仓库根, 不依赖 CWD (main.py 从任意目录启动都写到同一账本)
        self.ledger_path = _resolve_repo_relative(ledger_path)
        self.snapshots_dir = _resolve_repo_relative(snapshots_dir)
        self.max_bytes = int(max_bytes)
        self.max_games = int(max_games)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.current_game: Optional[GameRecord] = None

    def start_game(self) -> GameRecord:
        self.current_game = GameRecord()
        return self.current_game

    def record_turn(self, turn: TurnRecord) -> None:
        if self.current_game is None:
            self.start_game()
        assert self.current_game is not None
        self.current_game.turns.append(turn)
        if not turn.state_synced or turn.source == "rule_fallback":
            self.current_game.degraded = True

    def record_popup(self, layer: str, action: str, snapshot_file: Optional[str] = None) -> None:
        if self.current_game is None:
            self.start_game()
        assert self.current_game is not None
        self.current_game.popup_events.append({
            "ts": time.time(),
            "layer": layer,
            "action": action,
            "snapshot": snapshot_file,
        })

    def _count_games(self) -> int:
        """统计当前账本行数 (账本有上限, 逐行计数成本可接受)。"""
        try:
            with self.ledger_path.open("r", encoding="utf-8", errors="replace") as f:
                return sum(1 for _ in f)
        except OSError:
            return 0

    def _maybe_rotate(self) -> None:
        """超过 max_bytes 或 max_games 时轮转旧账本 (带时间戳, 不丢数据)。"""
        if not self.ledger_path.exists():
            return
        try:
            size = self.ledger_path.stat().st_size
        except OSError:
            return
        needs_rotate = size >= self.max_bytes
        if not needs_rotate and self.max_games > 0:
            needs_rotate = self._count_games() >= self.max_games
        if not needs_rotate:
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        rotated = self.ledger_path.with_name(f"{self.ledger_path.stem}-{stamp}{self.ledger_path.suffix}")
        try:
            os.replace(str(self.ledger_path), str(rotated))
            logger.info("对局账本已轮转: %s -> %s (上限 %d 字节 / %d 局)",
                        self.ledger_path.name, rotated.name, self.max_bytes, self.max_games)
        except OSError as exc:
            logger.warning("对局账本轮转失败, 继续追加旧账本: %s", exc)

    def _append_jsonl_atomic(self, line: str) -> None:
        """O_APPEND 单次写入 + fsync: 同一账本追加不产生半行。"""
        data = (line + "\n").encode("utf-8")
        fd = os.open(str(self.ledger_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            # 单次 write(<= 剩余) + fsync; 失败时调用方会看到异常, 不静默丢账
            view = memoryview(data)
            while view:
                n = os.write(fd, view)
                view = view[n:]
            os.fsync(fd)
        finally:
            os.close(fd)

    def finish_game(
        self,
        win: Optional[bool] = None,
        net_beans: Optional[int] = None,
        final_multiplier: Optional[int] = None,
    ) -> Optional[GameRecord]:
        """落账一局。win/net_beans/final_multiplier 仅在调用方传入*已知*值时
        才写入; 传入 None 表示结果未知 (当前 detector 不提供结算字段,
        见模块 docstring), 账本字段保持 null, 不得解读为胜负结论。"""
        if self.current_game is None:
            return None
        rec = self.current_game
        rec.ended_at = time.time()
        if win is not None:
            rec.win = win
        if net_beans is not None:
            rec.net_beans = net_beans
        if final_multiplier is not None:
            rec.final_multiplier = final_multiplier

        payload = asdict(rec)
        self._maybe_rotate()
        self._append_jsonl_atomic(json.dumps(payload, ensure_ascii=False))
        self.current_game = None
        return rec

    def save_exception_snapshot(self, reason: str, frame: Any = None, context: Optional[Dict[str, Any]] = None) -> str:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        uid = uuid.uuid4().hex[:5]
        safe_reason = "".join(c if c.isalnum() or c in "_-" else "_" for c in reason)[:40]
        base = f"{stamp}_{safe_reason}_{uid}"

        img_file = self.snapshots_dir / f"{base}.png"
        meta_file = self.snapshots_dir / f"{base}.json"

        image_saved = False
        if frame is not None and cv2 is not None:
            try:
                # 必须检查 imwrite 返回值: 磁盘满/路径非法时返回 False, 不能当成已保存
                image_saved = bool(cv2.imwrite(str(img_file), frame))
                if not image_saved:
                    logger.warning("异常快照图片保存失败 (cv2.imwrite 返回 False): %s", img_file.name)
            except Exception as exc:
                logger.warning("异常快照图片保存异常: %s", exc)
        elif frame is not None and cv2 is None:
            logger.warning("异常快照图片未保存: 本环境未安装 cv2, 仅保存上下文 JSON")

        meta = {
            "ts": time.time(),
            "reason": reason,
            "image_file": img_file.name if image_saved else None,
            "game_id": self.current_game.game_id if self.current_game else None,
            "context": context or {},
        }
        # meta 用临时文件 + fsync + os.replace 原子写入, 避免崩溃留下半个 JSON
        tmp_file = self.snapshots_dir / f"{base}.json.tmp"
        try:
            with tmp_file.open("w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(str(tmp_file), str(meta_file))
        except OSError as exc:
            logger.warning("异常快照 meta 保存失败: %s", exc)
            try:
                if tmp_file.exists():
                    tmp_file.unlink()
            except OSError:
                pass
        return meta_file.name
