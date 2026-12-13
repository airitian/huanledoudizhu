"""独立日志与评估层: 只记账、不自动学习。

功能:
1. 对局级 JSONL 账本 (每局一行): 对局ID、模式、角色、叫/加倍、倍数、胜负、降级/托管标记、每手来源与耗时。
2. 异常快照: 仅在低置信度、54 张守恒失败、选牌纠正失败、未知弹窗卡死时保存原图与上下文 JSON。
红线: 本模块为纯只写审计层，系统严禁反向读取账本自动修改任何策略参数或权重。
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None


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
    win: Optional[bool] = None
    net_beans: Optional[int] = None
    degraded: bool = False
    hosted_triggered: bool = False
    popup_events: List[Dict[str, Any]] = field(default_factory=list)
    turns: List[TurnRecord] = field(default_factory=list)


class GameLedger:
    def __init__(self, ledger_path: str | Path = "logs/games.jsonl", snapshots_dir: str | Path = "logs/snapshots"):
        self.ledger_path = Path(ledger_path)
        self.snapshots_dir = Path(snapshots_dir)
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

    def finish_game(
        self,
        win: Optional[bool] = None,
        net_beans: Optional[int] = None,
        final_multiplier: Optional[int] = None,
    ) -> Optional[GameRecord]:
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
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.current_game = None
        return rec

    def save_exception_snapshot(self, reason: str, frame: Any = None, context: Optional[Dict[str, Any]] = None) -> str:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        uid = uuid.uuid4().hex[:5]
        safe_reason = "".join(c if c.isalnum() or c in "_-" else "_" for c in reason)[:40]
        base = f"{stamp}_{safe_reason}_{uid}"

        img_file = self.snapshots_dir / f"{base}.png"
        meta_file = self.snapshots_dir / f"{base}.json"

        if frame is not None and cv2 is not None:
            try:
                cv2.imwrite(str(img_file), frame)
            except Exception:
                pass

        meta = {
            "ts": time.time(),
            "reason": reason,
            "image_file": img_file.name if img_file.exists() else None,
            "game_id": self.current_game.game_id if self.current_game else None,
            "context": context or {},
        }
        with meta_file.open("w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return meta_file.name
