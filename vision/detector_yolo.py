"""第 2 层 (方案 B · 二期可选): 28 类 YOLO 角标目标检测器。

与 OpenCVDetector 共享完全相同的 DetectionResult 输出契约与区域分配逻辑。
安装依赖: pip install -r requirements-yolo.txt

M18 说明: detect() 不再调用 OpenCVDetector.detect() 全量再丢弃牌结果。
牌角标全部由 YOLO 一次整帧检出; 数字/按钮/徽章/场次/倒计时等非牌类识别
才复用 OpenCVDetector.detect_aux_only() (该方法不做任何牌模板匹配)。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from game.card_rules import is_valid_card_multiset
from utils.config_loader import RegionConfig
from utils.logging_setup import get_logger, log_error, log_warning
from vision.detector_opencv import CARD_CLASSES_28, OpenCVDetector, _parse_card_label
from vision.types import CardInstance, DetectionResult

logger = get_logger("vision.detector_yolo")

try:
    from ultralytics import YOLO  # type: ignore
except ImportError:
    YOLO = None


def _norm_overlap_area(
    bbox: Tuple[int, int, int, int], w: int, h: int, box: Tuple[float, float, float, float]
) -> float:
    """牌框 (像素) 与归一化 ROI 的相交面积 (归一化坐标系下面积)。

    用相交面积而不用中心点: 出牌区在 x 0.480-0.520 交叠, 一张牌的中心点
    落在哪侧是偶然的, 而它与两侧 ROI 的实际重叠面积才是归属依据。
    """
    x1 = max(bbox[0] / max(1, w), box[0])
    y1 = max(bbox[1] / max(1, h), box[1])
    x2 = min(bbox[2] / max(1, w), box[2])
    y2 = min(bbox[3] / max(1, h), box[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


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
        # 类名格式校验: 权重里的每个类别名必须能被 _parse_card_label 解析为
        # 28 类 (rank, color) 之一, 否则该类检出会在 detect() 里被静默跳过。
        # 这里在加载时就报错列出, 不留"权重与代码口径不一致却悄悄丢牌"的坑。
        expected_pairs = {_parse_card_label(name) for name in CARD_CLASSES_28}
        mismatched: List[str] = []
        for cls_id, name in dict(getattr(self.model, "names", {}) or {}).items():
            try:
                pair = _parse_card_label(str(name))
            except ValueError:
                mismatched.append(f"{cls_id}:{name}(无法解析)")
                continue
            if pair not in expected_pairs:
                mismatched.append(f"{cls_id}:{name}(解析为 {pair}, 不在 28 类内)")
        if mismatched:
            log_error(logger, "E_VISION_TEMPLATES_MISSING",
                      "YOLO 权重类别名与 28 类口径不匹配, 不匹配的类将被跳过: %s", mismatched)
        self._class_name_mismatches = mismatched

        # 注意: 该辅助检测器在模板库为空时同样 fail-fast (见 OpenCVDetector)。
        self._aux_cv = OpenCVDetector(regions, vision_cfg, templates_dir=templates_dir)

    def detect(self, frame: np.ndarray) -> DetectionResult:
        h, w = frame.shape[:2]
        # 只做非牌类识别 (按钮/数字/记牌器/地主标识/场次/倒计时), 不跑 OpenCV
        # 牌模板匹配——牌全部由下面的 YOLO 一次检出, 不做重复功再丢弃 (M18)。
        det = self._aux_cv.detect_aux_only(frame)
        det.timestamp = time.time()

        kwargs = {"conf": self.conf_th, "iou": self.iou_th, "verbose": False}
        if self.device != "auto":
            kwargs["device"] = self.device
        results = self.model.predict(frame, **kwargs)
        # 无论 YOLO 有无检出, confidence 都由下面的 YOLO 结果重算, 绝不保留
        # detect_aux_only() 留下的占位值 (该方法不定最终 confidence, 见其文档)。
        det.confidence = 0.0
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

        # 按与各 ROI 的最大重叠面积归类 (M18), 不用中心点 elif 链。
        # 优先级顺序即并列时的胜负顺序: my_played 排最后, 在 x 0.480-0.520
        # 的 left/right 交叠带, 左右出牌区恒胜过 my_played; 左右之间按重叠
        # 面积定, 面积完全相等时 left 在先。
        hand_box = self.regions.require_box("my_hand")
        left_box = self.regions.require_box("left_played")
        right_box = self.regions.require_box("right_played")
        my_played_box = self.regions.get_optional("my_played")
        mingpai_box = self.regions.get_optional("left_mingpai")
        bottom_box = self.regions.get_optional("bottom_cards_opened")
        buckets: List[Tuple[str, Optional[Tuple[float, float, float, float]]]] = [
            ("my_hand", hand_box),
            ("landlord_cards", tuple(bottom_box) if bottom_box is not None else None),
            ("left_mingpai", tuple(mingpai_box) if mingpai_box is not None else None),
            ("left_played", left_box),
            ("right_played", right_box),
            ("my_played", tuple(my_played_box) if my_played_box is not None else None),  # 最后
        ]
        for card in all_cards:
            if card.bbox is None:
                continue
            best_name: Optional[str] = None
            best_overlap = 0.0
            for name, box in buckets:
                if box is None:
                    continue
                overlap = _norm_overlap_area(card.bbox, w, h, box)
                # 严格 >: 并列时排在前面的桶获胜 (my_played 最后, 故恒输并列)。
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_name = name
            if best_name is None or best_overlap <= 0.0:
                continue  # 不属于任何 ROI: 丢弃, 不猜归属
            getattr(det, best_name).append(card)

        for bucket in (det.my_hand, det.left_played, det.right_played, det.my_played, det.left_mingpai, det.landlord_cards):
            bucket.sort(key=lambda c: c.cx)

        # 置信度只从本帧 YOLO 牌 + OpenCV 按钮重算 (与 OpenCV 公式一致);
        # my_hand 为空时也不保留任何旧值: 无牌无按钮即 0.0。
        det.confidence = OpenCVDetector.compute_confidence(det)
        if det.my_hand and not is_valid_card_multiset([c.rank for c in det.my_hand]):
            det.history_confident = False
            det.confidence = min(det.confidence, 0.4)
        elif det.confidence < 0.75 and det.my_hand:
            log_warning(logger, "E_VISION_LOW_CONF", "本帧 YOLO 识别置信度低: %.2f (手牌 %d 张)",
                        det.confidence, len(det.my_hand))
        return det
