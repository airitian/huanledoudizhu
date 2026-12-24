"""视觉识别层统一输出数据结构 (方案第 16 页口径)。

OpenCV 与 YOLO 识别器必须统一输出 DetectionResult，下游状态层与策略层完全解耦。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class CardInstance:
    rank: str              # "3".."10", "J", "Q", "K", "A", "2", "SJ"(小王), "BJ"(大王)
    color: str             # "red" | "black" | "joker_red" | "joker_black" | "unknown"
    cx: float              # 像素坐标 X (基于游戏画布)
    cy: float              # 像素坐标 Y (基于游戏画布)
    confidence: float = 1.0
    bbox: Optional[Tuple[int, int, int, int]] = None  # (x1, y1, x2, y2)


@dataclass
class ButtonInstance:
    name: str              # call | no_call | rob | no_rob | double | super_double | no_double | play | pass | hint | mingpai | start | continue | unhost | close_x
    cx: float
    cy: float
    confidence: float
    bbox: Tuple[int, int, int, int]


@dataclass
class DetectionResult:
    """单帧识别结果 (OpenCV / YOLO 统一输出契约)。

    置信度公式 (显式口径, 两识别器一致):
        confidence = mean(所有检出牌的 confidence, 含 my_hand / left_played /
        right_played / my_played / left_mingpai / landlord_cards, 加上所有检出
        按钮的 confidence); 无任何检出时为 0.0, 表示"本帧无可信识别"而非
        上一帧的残留值。手牌为非法多重集时 confidence 会被压到 <= 0.4。

    场次模式三态 (B2):
        - mode_checked=False, mode_unknown=True, mode_is_classic=None:
          本帧根本没做场次校验 (无 mode_banner 模板, 无法校验)。
        - mode_checked=True, mode_unknown=True, mode_is_classic=None:
          已校验但横幅读不到/无模板命中, 场次未知 (不等于经典, 也不等于非经典)。
        - mode_checked=True, mode_unknown=False, mode_is_classic=True/False:
          已校验且有结论。下游只应在 mode_is_classic is False 时按非经典停机;
          mode_unknown 时不得把 None 当成"已确认经典"。
    """
    timestamp: float = 0.0
    frame_size: Tuple[int, int] = (2400, 1080)  # (width, height) of cropped game canvas
    my_hand: List[CardInstance] = field(default_factory=list)
    left_played: List[CardInstance] = field(default_factory=list)
    right_played: List[CardInstance] = field(default_factory=list)
    my_played: List[CardInstance] = field(default_factory=list)
    left_mingpai: List[CardInstance] = field(default_factory=list)
    landlord_cards: List[CardInstance] = field(default_factory=list)
    left_count: Optional[int] = None
    right_count: Optional[int] = None
    # 顶部记牌器 15 列未出张数 (键为 15 类标准点数，记牌器收起或不可读时为 None)
    tracker_counts: Optional[Dict[str, int]] = None
    landlord_seat: str = "unknown"       # me | left | right | unknown
    turn_seat: str = "unknown"           # me | left | right | unknown
    countdown_s: Optional[int] = None
    # 倒计时读数来源: "countdown_call" | "countdown_follow" | None (未读到)
    countdown_source: Optional[str] = None
    trustee: bool = False
    buttons: Dict[str, ButtonInstance] = field(default_factory=dict)
    mode_is_classic: Optional[bool] = None
    # 本帧是否实际执行过场次模式校验 (见上方三态说明)。
    mode_checked: bool = False
    # 场次是否未知: 无模板可校验, 或已校验但横幅无有效命中。
    mode_unknown: bool = True
    history_confident: bool = True
    confidence: float = 0.0
    joker_counts: Optional[Tuple[int, int]] = None  # 大王、小王，独立于完整记牌器

    def button_names(self) -> List[str]:
        return list(self.buttons.keys())

    def to_compact_dict(self) -> Dict[str, object]:
        return {
            "my_hand": [(c.rank, c.color, round(c.cx, 1), round(c.cy, 1)) for c in self.my_hand],
            "left_played": [c.rank for c in self.left_played],
            "right_played": [c.rank for c in self.right_played],
            "my_played": [c.rank for c in self.my_played],
            "left_mingpai": [c.rank for c in self.left_mingpai],
            "landlord_cards": [c.rank for c in self.landlord_cards],
            "left_count": self.left_count,
            "right_count": self.right_count,
            "tracker_counts": self.tracker_counts,
            "joker_counts": self.joker_counts,
            "landlord_seat": self.landlord_seat,
            "turn_seat": self.turn_seat,
            "countdown_s": self.countdown_s,
            "countdown_source": self.countdown_source,
            "trustee": self.trustee,
            "buttons": self.button_names(),
            "mode_is_classic": self.mode_is_classic,
            "mode_checked": self.mode_checked,
            "mode_unknown": self.mode_unknown,
            "history_confident": self.history_confident,
            "confidence": round(self.confidence, 4),
        }
