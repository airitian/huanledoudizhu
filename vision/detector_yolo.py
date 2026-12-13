"""第 2 层 (方案 B · 二期可选): 28 类 YOLO 角标目标检测器。

与 OpenCVDetector 共享完全相同的 DetectionResult 输出契约与区域分配逻辑。
安装依赖: pip install -r requirements-yolo.txt
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from game.card_rules import is_valid_card_multiset
from utils.config_loader import RegionConfig
from vision.detector_opencv import OpenCVDetector, _parse_card_label
from vision.types import CardInstance, DetectionResult

try:
    from ultralytics import YOLO  # type: ignore
except ImportError:
    YOLO = None


def _point_in_norm_box(cx: float, cy: float, w: int, h: int, box: Tuple[float, float, float, float]) -> bool:
    nx = cx / max(1, w)
    ny = cy / max(1, h)
    return box[0] <= nx <= box[2] and box[1] <= ny <= box[3]


class YOLODetector:
    """28 类角标 YOLO 识别器，数字/按钮/地主标识复用 OpenCVDetector 轻量模板分支。"""

    def __init__(
        self,
        regions: RegionConfig,
        vision_cfg: Dict[str, object],
        templates_dir: str | Path = "vision/templates",
    ) -> None:
        if YOLO is None:
            raise RuntimeError("未安装 ultralytics，请先执行: pip install -r requirements-yolo.txt")
        yolo_cfg = vision_cfg.get("yolo", {}) if isinstance(vision_cfg.get("yolo"), dict) else {}
        weights = Path(str(yolo_cfg.get("weights_path", "models/yolo_cards_28.pt")))
        if not weights.exists():
            raise FileNotFoundError(f"找不到 YOLO 28 类权重文件: {weights}")

        self.regions = regions
        self.conf_th = float(yolo_cfg.get("conf_threshold", 0.55))
        self.iou_th = float(yolo_cfg.get("iou_threshold", 0.45))
        self.device = str(yolo_cfg.get("device", "auto"))

        self.model = YOLO(str(weights))
        self._aux_cv = OpenCVDetector(regions, vision_cfg, templates_dir=templates_dir)

    def detect(self, frame: np.ndarray) -> DetectionResult:
        h, w = frame.shape[:2]
        # 复用按钮、数字、记牌器、地主标识识别
        det = self._aux_cv.detect(frame)
        det.timestamp = time.time()

        # 用 YOLO 整帧一次检出 28 类牌角标，替代手牌/出牌区/明牌区/底牌的模板匹配
        det.my_hand = []
        det.left_played = []
        det.right_played = []
        det.my_played = []
        det.left_mingpai = []
        det.landlord_cards = []

        kwargs = {"conf": self.conf_th, "iou": self.iou_th, "verbose": False}
        if self.device != "auto":
            kwargs["device"] = self.device
        results = self.model.predict(frame, **kwargs)
        if not results:
            return det

        boxes = results[0].boxes
        names = results[0].names
        all_cards: List[CardInstance] = []
        for b in boxes:
            cls_id = int(b.cls[0].item())
            conf = float(b.conf[0].item())
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            label = str(names[cls_id])
            try:
                rank, color = _parse_card_label(label)
            except ValueError:
                continue
            all_cards.append(
                CardInstance(
                    rank=rank,
                    color=color,
                    cx=(x1 + x2) / 2.0,
                    cy=(y1 + y2) / 2.0,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                )
            )

        # 按归一化区域归类并按 x 排序
        hand_box = self.regions.require_box("my_hand")
        left_box = self.regions.require_box("left_played")
        right_box = self.regions.require_box("right_played")
        my_played_box = self.regions.get_optional("my_played")
        mingpai_box = self.regions.get_optional("left_mingpai")
        bottom_box = self.regions.get_optional("bottom_cards_opened")

        for card in all_cards:
            if _point_in_norm_box(card.cx, card.cy, w, h, hand_box):
                det.my_hand.append(card)
            elif bottom_box and _point_in_norm_box(card.cx, card.cy, w, h, tuple(bottom_box)):
                det.landlord_cards.append(card)
            elif mingpai_box and _point_in_norm_box(card.cx, card.cy, w, h, tuple(mingpai_box)):
                det.left_mingpai.append(card)
            elif my_played_box and _point_in_norm_box(card.cx, card.cy, w, h, tuple(my_played_box)):
                det.my_played.append(card)
            elif _point_in_norm_box(card.cx, card.cy, w, h, left_box):
                det.left_played.append(card)
            elif _point_in_norm_box(card.cx, card.cy, w, h, right_box):
                det.right_played.append(card)

        for bucket in (det.my_hand, det.left_played, det.right_played, det.my_played, det.left_mingpai, det.landlord_cards):
            bucket.sort(key=lambda c: c.cx)

        if det.my_hand:
            det.confidence = float(sum(c.confidence for c in det.my_hand) / len(det.my_hand))
            if not is_valid_card_multiset([c.rank for c in det.my_hand]):
                det.history_confident = False
                det.confidence = min(det.confidence, 0.4)
        return det
