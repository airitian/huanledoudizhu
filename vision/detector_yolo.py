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

import cv2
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
            raise FileNotFoundError(f"找不到 YOLO 权重文件: {weights}")

        self.regions = regions
        self.conf_th = float(yolo_cfg.get("conf_threshold", 0.55))
        self.iou_th = float(yolo_cfg.get("iou_threshold", 0.45))
        self.device = str(yolo_cfg.get("device", "auto"))
        # 推理分辨率必须与训练时一致: 牌角标只有 52x152 像素, 按 640 推理会把
        # 数字压到十来个像素, 召回大幅下降。默认 1280(与当前权重配套)。
        self.imgsz = int(yolo_cfg.get("imgsz", 1280))
        # 手牌带裁剪 (x1,y1,x2,y2, 像素)。15 类权重是按手牌带裁剪后训练的,
        # 推理时必须同样裁剪, 否则牌角尺度与训练不一致。留空表示整帧推理。
        crop = str(yolo_cfg.get("hand_crop", "")).strip()
        self.hand_crop: Optional[Tuple[int, int, int, int]] = None
        if crop:
            parts = [int(v) for v in crop.split(",")]
            if len(parts) != 4:
                raise ValueError(f"vision.yolo.hand_crop 必须是 x1,y1,x2,y2, 实际: {crop!r}")
            self.hand_crop = (parts[0], parts[1], parts[2], parts[3])

        self.model = YOLO(str(weights))
        self._class_name_mismatches = self._check_class_names(self.model, "手牌")

        # 出牌带裁剪 (x1,y1,x2,y2, 像素)。15 类权重是按手牌带裁剪图训练的,
        # 直接整帧推理时出牌区的牌 (尺度/背景都不同) 只能检出约 1/3;
        # 同样裁剪出牌带后再推理, 实测检出率 82% (68/83)。
        played_crop = str(yolo_cfg.get("played_crop", "")).strip()
        self.played_crop: Optional[Tuple[int, int, int, int]] = None
        if played_crop:
            parts = [int(v) for v in played_crop.split(",")]
            if len(parts) != 4:
                raise ValueError(f"vision.yolo.played_crop 必须是 x1,y1,x2,y2, 实际: {played_crop!r}")
            self.played_crop = (parts[0], parts[1], parts[2], parts[3])

        # 整帧兜底推理 (底牌/明牌等不在这三条带里的牌) 用的阈值。
        # 整帧上背景误报多, 阈值给高一些; 设为 0 表示不做整帧兜底。
        self.full_frame_conf = float(yolo_cfg.get("full_frame_conf_threshold", 0.0))

        # 我方出牌带裁剪 (x1,y1,x2,y2, 像素)。实测自己打出的牌落在 y≈440-580 的
        # 中下带, 既不在手牌带 (y>=600) 也不在对手出牌带 (y<=460) 里; 不单独裁剪
        # 就会整帧兜底也检不到, 导致"我出了什么"永远为空。
        my_crop = str(yolo_cfg.get("my_played_crop", "")).strip()
        self.my_played_crop: Optional[Tuple[int, int, int, int]] = None
        if my_crop:
            parts = [int(v) for v in my_crop.split(",")]
            if len(parts) != 4:
                raise ValueError(f"vision.yolo.my_played_crop 必须是 x1,y1,x2,y2, 实际: {my_crop!r}")
            self.my_played_crop = (parts[0], parts[1], parts[2], parts[3])

        # 出牌区权重 (可选)。留空 = 出牌区与手牌共用一套权重 (15 类单权重即可)。
        played_weights = str(yolo_cfg.get("played_weights_path", "")).strip()
        self.played_model = None
        self.played_conf_th = self.conf_th
        self.played_imgsz = self.imgsz
        if played_weights:
            pw = Path(played_weights)
            if not pw.exists():
                raise FileNotFoundError(f"找不到出牌区 YOLO 权重文件: {pw}")
            self.played_model = YOLO(str(pw))
            self.played_conf_th = float(yolo_cfg.get("played_conf_threshold", 0.40))
            self.played_imgsz = int(yolo_cfg.get("played_imgsz", 1280))
            self._class_name_mismatches += self._check_class_names(self.played_model, "出牌区")

        # 注意: 该辅助检测器在模板库为空时同样 fail-fast (见 OpenCVDetector)。
        self._aux_cv = OpenCVDetector(regions, vision_cfg, templates_dir=templates_dir)

        joker = Path(templates_dir) / "hand_cards" / "SJ_2.png"
        self.small_joker = cv2.imread(str(joker)) if joker.exists() else None
        self.hand_digits = {}
        for rank in ("6", "7"):
            path = Path(templates_dir) / f"digit_{rank}.png"
            if path.exists():
                self.hand_digits[rank] = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        def optional_template(name, flag):
            path = Path(templates_dir) / name
            return cv2.imread(str(path), flag) if path.exists() else None

        self.played_nine = optional_template("played_nine.png", cv2.IMREAD_GRAYSCALE)
        self.played_joker = optional_template("played_small_joker.png", cv2.IMREAD_COLOR)

        self.hand_nine = optional_template("hand_nine.png", cv2.IMREAD_GRAYSCALE)
        self.hand_ten = optional_template("hand_ten.png", cv2.IMREAD_GRAYSCALE)
        three = optional_template("hand_cards/3_black.png", cv2.IMREAD_GRAYSCALE)
        self.hand_three = three[:76, :48] if three is not None else None
        queen = optional_template("hand_cards/Q_red.png", cv2.IMREAD_GRAYSCALE)
        self.hand_queen = queen[:77, :48] if queen is not None else None
        five = optional_template("hand_cards/5_black.png", cv2.IMREAD_GRAYSCALE)
        self.hand_five = five[:78, :48] if five is not None else None
        two = optional_template("played_cards/2_red.png", cv2.IMREAD_GRAYSCALE)
        self.played_two = (cv2.resize(two[:77, :48], None, fx=.79, fy=.79,
                                      interpolation=cv2.INTER_AREA) if two is not None else None)
        played_five = optional_template("played_cards/5_black.png", cv2.IMREAD_GRAYSCALE)
        five_glyph = (cv2.resize(played_five[:77, :48], None, fx=.76, fy=.76,
                                 interpolation=cv2.INTER_AREA) if played_five is not None else None)
        self.played_corrections = {
            "6": ("5", five_glyph),
            "10": ("9", self.played_nine),
            "K": ("10", optional_template("played_ten.png", cv2.IMREAD_GRAYSCALE)),
            "7": ("6", optional_template("played_six.png", cv2.IMREAD_GRAYSCALE)),
        }

    @staticmethod
    def _match_print(frame, card, rank, template, y1, y2, half_width):
        if template is None:
            return
        x = round(card.cx)
        roi = cv2.cvtColor(frame[y1:y2, x-half_width:x+half_width], cv2.COLOR_BGR2GRAY)
        if roi.shape[0] < template.shape[0] or roi.shape[1] < template.shape[1]:
            return
        _, score, _, (dx, _) = cv2.minMaxLoc(
            cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED))
        if score >= 0.95 and abs(dx + template.shape[1]/2 - half_width) <= 13:
            card.rank = rank
            card.confidence = min(card.confidence, score)

    def _check_opponent_ranks(self, frame, cards, region):
        """Cross-check the actual printed numeral, never infer a rank from legality."""
        if frame.shape[:2] != (1080, 2400):
            return
        for card in list(cards):
            if card.rank == "9" and self.played_joker is not None:
                # A played small joker can be read as 9 (qa10 game 6);
                # verify with the joker glyph template at the card position.
                x = round(card.cx)
                # The joker glyph sits at the card's left edge and the YOLO
                # box can be shifted right of it (qa10 before08: glyph at
                # x-67, box centre x), so search further left than right
                # and accept the glyph centre 25-75px left of the centre.
                roi = frame[235:460, max(0, x - 95):x + 65]
                if roi.shape[0] >= self.played_joker.shape[0] and \
                        roi.shape[1] >= self.played_joker.shape[1]:
                    _, score, _, (dx, _) = cv2.minMaxLoc(cv2.matchTemplate(
                        roi, self.played_joker, cv2.TM_CCOEFF_NORMED))
                    glyph_offset = dx + self.played_joker.shape[1] / 2 - 95
                    if score >= 0.97 and -75 <= glyph_offset <= -25:
                        glyph_cx = x + glyph_offset
                        if any(c is not card and c.rank == "SJ"
                               and abs(c.cx - glyph_cx) <= 35 for c in cards):
                            # YOLO already found this SJ's glyph; this wide
                            # box is the same card's figure, not a second SJ
                            # (one deck has exactly one of each joker).
                            cards.remove(card)
                        else:
                            card.rank = "SJ"
                            card.confidence = min(card.confidence, score)
                        continue
            if card.rank in self.played_corrections:
                rank, template = self.played_corrections[card.rank]
                self._match_print(frame, card, rank, template, 245, 375, 40)
        # Only recover a missed single 2 at the outer end of the opponent's
        # play area, never from the overlapping centre or the top tracker.
        if not cards and self.played_two is not None:
            anchor = "left_played_single_anchor" if region[0] < .4 else "right_played_single_anchor"
            box = self.regions.get_optional(anchor)
            if box:
                x1, x2 = int(box[0]*2400), int(box[2]*2400)
                roi = cv2.cvtColor(frame[265:348, x1:x2], cv2.COLOR_BGR2GRAY)
                th, tw = self.played_two.shape
                if roi.shape[1] >= tw and roi.shape[0] >= th:
                    _, score, _, (dx, dy) = cv2.minMaxLoc(
                        cv2.matchTemplate(roi, self.played_two, cv2.TM_CCOEFF_NORMED))
                    if score >= .96:
                        x, y = x1+dx, 265+dy
                        cards.append(CardInstance("2", "unknown", x+tw/2, y+th/2,
                                                  score, (x, y, x+tw, y+th)))
        self._recover_played_jokers(frame, cards, region)

    def _recover_played_jokers(self, frame, cards, region):
        """Distinguish a single joker from a rocket (BJ+SJ) in a played area.

        YOLO reliably finds the BJ of a rocket but can miss the SJ beside it
        entirely (no candidate even at conf 0.05), and can miss a partly
        occluded single BJ. The SJ glyph template separates the two jokers
        cleanly when combined with ink colour (measured on 2400x1080):
        a true SJ glyph matches at >=0.995 with black ink, a BJ glyph
        matches the same template at 0.83-0.91 with red ink, and non-joker
        played areas peak below 0.35. So:
        - score >=0.97 + dark ink  -> SJ
        - 0.75<=score<0.97 + red ink -> BJ
        A candidate is only added in a single/rocket context (bucket empty,
        or holding exactly the other joker one played pitch ~57px away),
        never duplicates a joker already present, and never overlaps an
        existing card. Anything weaker is left unread, not guessed.
        """
        if self.played_joker is None or frame.shape[:2] != (1080, 2400):
            return
        if cards and not (len(cards) == 1 and cards[0].rank in ("SJ", "BJ")):
            return
        x1, y1, x2, y2 = [int(c * n) for c, n in zip(region, (2400, 1080, 2400, 1080))]
        roi = frame[y1:y2, x1:x2]
        h, w = self.played_joker.shape[:2]
        if roi.shape[0] < h or roi.shape[1] < w:
            return
        match = cv2.matchTemplate(roi, self.played_joker, cv2.TM_CCOEFF_NORMED)
        peaks = []
        work = match.copy()
        for _ in range(4):
            _, score, _, (dx, dy) = cv2.minMaxLoc(work)
            if score < 0.75:
                break
            peaks.append((float(score), x1 + dx, y1 + dy))
            cv2.rectangle(work, (max(0, dx - 20), max(0, dy - 20)),
                          (dx + 20, dy + 20), -1.0, -1)
        anchor_name = ("left_played_single_anchor" if region[0] < .4
                       else "right_played_single_anchor")
        anchor = self.regions.get_optional(anchor_name)
        for score, gx, gy in peaks:
            glyph = frame[gy:gy + h, gx:gx + w].astype(int)
            blue, green, red = glyph[:, :, 0], glyph[:, :, 1], glyph[:, :, 2]
            red_frac = float(((red > 120) & (red - green > 50)
                              & (red - blue > 50)).mean())
            dark_frac = float(((red < 80) & (green < 80) & (blue < 80)).mean())
            if score >= 0.97 and dark_frac >= 0.05 and dark_frac > red_frac:
                rank, color = "SJ", "joker_black"
            elif score < 0.97 and red_frac >= 0.10 and red_frac > 3 * dark_frac:
                rank, color = "BJ", "joker_red"
            else:
                continue
            cx = gx + w / 2
            if any(c.rank == rank for c in cards):
                continue  # one deck, one of each joker
            if any(abs(c.cx - cx) <= 35 for c in cards):
                continue  # same physical card YOLO already reported
            if cards:
                # Rocket partner: one played pitch away, tops aligned.
                other = cards[0]
                if not 40 <= abs(cx - other.cx) <= 80:
                    continue
                if other.bbox and abs(gy - other.bbox[1]) > 20:
                    continue
            elif anchor:
                # Empty bucket: a single joker sits at the single anchor.
                if not anchor[0] * 2400 <= cx <= anchor[2] * 2400:
                    continue
            cards.append(CardInstance(rank, color, cx, gy + 42, score,
                                      (gx, gy, gx + w, gy + 85)))

    def _recover_small_joker(self, frame, cards):
        """Recover a hand SJ that YOLO missed, verified by its glyph template.

        Two structural cases only, at any hand size (the old len==16 gate
        missed the same layout in a 19-card hand):
        - BJ leads and the next card is a double pitch away (~168px vs the
          normal ~85px column pitch): exactly one column is missing between
          them, and in a sorted hand that column can only be the SJ.
        - No BJ and the first detected card starts well right of the left
          edge: the SJ may be the missed first column.
        The card is added only on a near-exact template match (>=0.96;
        measured true SJ 0.997, the BJ glyph itself only 0.891 against this
        template), so a merely plausible gap never invents a card.
        """
        if self.small_joker is None or frame.shape[:2] != (1080, 2400) or len(cards) < 2:
            return
        if any(c.rank == "SJ" for c in cards):
            return
        first, second = sorted(cards, key=lambda c: c.cx)[:2]
        if first.rank == "BJ":
            if not 155 <= second.cx - first.cx <= 185:
                return
            x = int(first.cx) + 45
        elif first.cx >= 600:
            # SJ missed at the left edge: search one column left of the
            # first detected card.
            x = int(first.cx) - 130
        else:
            return
        if x < 0 or x + 85 > frame.shape[1]:
            return
        roi = frame[630:905, x:x+85]
        if roi.shape[0] < self.small_joker.shape[0] or roi.shape[1] < self.small_joker.shape[1]:
            return
        _, score, _, (dx, dy) = cv2.minMaxLoc(
            cv2.matchTemplate(roi, self.small_joker, cv2.TM_CCOEFF_NORMED))
        if score >= 0.96:
            x1, y1 = x + dx, 630 + dy
            cards.append(CardInstance("SJ", "joker_black", x1+24, y1+70, score,
                                      (x1, y1, x1+49, y1+140)))

    def _check_hand_digits(self, frame, cards):
        # The supplied 15-class weights sometimes label a black six as a seven.
        # Only change a result when a single glyph matches at the calibrated scale.
        if frame.shape[:2] != (1080, 2400) or len(self.hand_digits) != 2:
            return
        for card in cards:
            if card.rank == "K":
                self._match_print(frame, card, "10", self.hand_ten, 635, 803, 46)
            if card.rank == "5":
                self._match_print(frame, card, "3", self.hand_three, 635, 803, 46)
            if card.rank == "6":
                self._match_print(frame, card, "5", self.hand_five, 635, 803, 46)
            if card.rank == "6":
                # A raised red Q can be read as 6; check the printed rank, not the planned play.
                self._match_print(frame, card, "Q", self.hand_queen, 635, 803, 46)
            if card.rank == "10":
                self._match_print(frame, card, "9", self.hand_nine, 635, 803, 46)
            if card.rank not in self.hand_digits or not card.bbox:
                continue
            x, y = int(card.cx), card.bbox[1]
            roi = frame[max(0, y-18):y+114, max(0, x-36):x+36]
            if roi.shape[0] < 81 or roi.shape[1] < 52:
                continue
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            scores = {r: cv2.minMaxLoc(cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED))[1]
                      for r, t in self.hand_digits.items() if t is not None}
            if len(scores) == 2 and abs(scores["6"] - scores["7"]) > 0.2:
                rank = max(scores, key=scores.get)
                if rank != card.rank and scores[rank] >= 0.92:
                    card.rank = rank
                    card.confidence = min(card.confidence, scores[rank])

    def _check_class_names(self, model, tag: str) -> List[str]:
        """类名格式校验: 权重里的每个类别名必须能被 _parse_card_label 解析。

        28 类权重是 '3_red' 这种带花色的名字; 15 类权重是 '3'/'SJ'/'BJ' 这种
        只有点数的名字(花色记为 unknown)。两种都允许, 解析不了的类会被静默跳过,
        这里在加载时就报出来, 不留"权重与代码口径不一致却悄悄丢牌"的坑。
        """
        expected_pairs = {_parse_card_label(name) for name in CARD_CLASSES_28}
        mismatched: List[str] = []
        for cls_id, name in dict(getattr(model, "names", {}) or {}).items():
            try:
                pair = _parse_card_label(str(name))
            except ValueError:
                mismatched.append(f"{tag} {cls_id}:{name}(无法解析)")
                continue
            if pair not in expected_pairs and pair[1] != "unknown":
                mismatched.append(f"{tag} {cls_id}:{name}(解析为 {pair}, 不在 28 类内)")
        if mismatched:
            log_error(logger, "E_VISION_TEMPLATES_MISSING",
                      "YOLO 权重类别名与 28 类口径不匹配, 不匹配的类将被跳过: %s", mismatched)
        return mismatched

    def _predict_cards(self, img: np.ndarray, dx: int = 0, dy: int = 0,
                       model=None, conf: Optional[float] = None,
                       imgsz: Optional[int] = None) -> List[CardInstance]:
        """对一张图跑 YOLO, 返回换算回整帧坐标的牌实例。"""
        kwargs = {"conf": self.conf_th if conf is None else conf,
                  "iou": self.iou_th,
                  "imgsz": self.imgsz if imgsz is None else imgsz,
                  "verbose": False}
        if self.device != "auto":
            kwargs["device"] = self.device
        results = (model or self.model).predict(img, **kwargs)
        if not results:
            return []
        names = results[0].names
        out: List[CardInstance] = []
        for b in results[0].boxes:
            cls_id = int(b.cls[0].item())
            conf = float(b.conf[0].item())
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            try:
                rank, color = _parse_card_label(str(names[cls_id]))
            except ValueError:
                continue
            x1, y1, x2, y2 = x1 + dx, y1 + dy, x2 + dx, y2 + dy
            out.append(CardInstance(rank=rank, color=color, cx=(x1 + x2) / 2.0,
                                    cy=(y1 + y2) / 2.0, confidence=conf,
                                    bbox=(x1, y1, x2, y2)))
        return self._nms_across_classes(out)

    @staticmethod
    def _nms_across_classes(cards: List[CardInstance], iou_th: float = 0.4) -> List[CardInstance]:
        """类无关 NMS: 同一位置只留置信度最高的那张。

        Ultralytics 自带的 NMS 是按类别做的, 同一张牌被两个类别各出一个几乎重合的
        框时不会互相抑制 (实测 hand_126 的 x=1555 处同时出了 3(0.87) 和 5(0.57))。
        牌与牌之间要么不重叠 (手牌间距 85 > 框宽 52, 出牌区间距 55 > 框宽 35),
        所以类无关抑制不会误删相邻的牌。
        """
        kept: List[CardInstance] = []
        for c in sorted(cards, key=lambda k: -k.confidence):
            if c.bbox is None:
                continue
            clash = False
            for k in kept:
                if k.bbox is None:
                    continue
                ix1, iy1 = max(c.bbox[0], k.bbox[0]), max(c.bbox[1], k.bbox[1])
                ix2, iy2 = min(c.bbox[2], k.bbox[2]), min(c.bbox[3], k.bbox[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter <= 0:
                    continue
                ua = ((c.bbox[2] - c.bbox[0]) * (c.bbox[3] - c.bbox[1])
                      + (k.bbox[2] - k.bbox[0]) * (k.bbox[3] - k.bbox[1]) - inter)
                if ua > 0 and inter / ua > iou_th:
                    clash = True
                    break
            if not clash:
                kept.append(c)
        return kept

    @staticmethod
    def _dedupe_unique_jokers(cards):
        """One deck holds exactly one SJ and one BJ: never report two of a kind.

        Keep the structurally sound box first (a narrow glyph box in the
        played row / a normal-width glyph box in hand), then the higher
        confidence; a wide figure box re-read as a second joker loses.
        """
        kept = list(cards)
        for rank in ("SJ", "BJ"):
            same = [c for c in kept if c.rank == rank]
            if len(same) <= 1:
                continue

            def quality(card):
                width = card.bbox[2] - card.bbox[0] if card.bbox else 999
                glyph_like = width <= 32 if card.cy < 500 else 40 <= width <= 60
                return (glyph_like, card.confidence)

            best = max(same, key=quality)
            kept = [c for c in kept if c.rank != rank or c is best]
        return kept

    @staticmethod
    def _filter_hand_duplicates(cards):
        """Drop low-confidence duplicate boxes violating hand column spacing.

        Real hand columns are evenly spaced (~85px at 2400x1080); duplicate
        detections of the edge card sit 28-54px from the true box with much
        lower confidence. A box is dropped only when all of these hold
        (audit 2026-12-26 item 6):

        - its gap to a neighbour is far below the median column spacing
          (stricter for hands of <=6 cards, where the median is unstable
          and a real tight pair must not be deleted);
        - it is much less confident than that neighbour (a real pair is
          two confident boxes, a duplicate is one weak extra box);
        - removing it restores an even column grid (remaining gaps are
          mutually uniform), i.e. the position structure says the extra
          box is the intruder, not a shifted real card.
        """
        kept = list(cards)
        if 2 <= len(kept) <= 5:
            # Small hands have too few gaps for a median pitch, so use the
            # box width as the scale: real hand columns sit ~1.63 box-widths
            # apart (85px pitch, 52px box) at every hand size, while a
            # duplicate box on the same card sits ~1.0 width away (measured
            # single 3: true box conf 0.97, duplicate 53px right at 0.57).
            # Drop the weak box only when the gap is far below a real pitch
            # AND it is much less confident; a tight pair of two confident
            # boxes is kept (uncertain, never merge a possible real pair).
            while len(kept) >= 2:
                ordered = sorted(kept, key=lambda c: c.cx)
                dropped = None
                for a, b in zip(ordered, ordered[1:]):
                    if not a.bbox or not b.bbox:
                        continue
                    width = ((a.bbox[2] - a.bbox[0]) + (b.bbox[2] - b.bbox[0])) / 2
                    if width <= 0 or b.cx - a.cx >= 1.3 * width:
                        continue
                    weak, strong = (a, b) if a.confidence < b.confidence else (b, a)
                    if weak.confidence <= 0.70 * strong.confidence:
                        dropped = weak
                        break
                if dropped is None:
                    break
                kept = [c for c in kept if c is not dropped]
            return kept
        while len(kept) >= 4:
            ordered = sorted(kept, key=lambda c: c.cx)
            gaps = [b.cx - a.cx for a, b in zip(ordered, ordered[1:])]
            median_gap = sorted(gaps)[len(gaps) // 2]
            if median_gap <= 0:
                break
            small_hand = len(ordered) <= 6
            gap_factor = 0.65 if small_hand else 0.7
            conf_ratio = 0.6 if small_hand else 0.75
            dropped = None
            for i, gap in enumerate(gaps):
                if gap >= gap_factor * median_gap:
                    continue
                a, b = ordered[i], ordered[i + 1]
                weak, strong = (a, b) if a.confidence < b.confidence else (b, a)
                if weak.confidence > conf_ratio * strong.confidence:
                    continue
                rest = [c for c in ordered if c is not weak]
                rest_gaps = [y.cx - x.cx for x, y in zip(rest, rest[1:])]
                if rest_gaps and min(rest_gaps) > 0 and (
                        max(rest_gaps) > 1.35 * min(rest_gaps)):
                    continue  # removal does not restore an even grid
                dropped = weak
                break
            if dropped is None:
                break
            kept = [c for c in kept if c is not dropped]
        return kept

    def _extend_played_edges(self, frame, played):
        """Keep the calibrated crop for central ranks. Extend only a clipped row."""
        if self.played_crop != (660, 235, 1740, 460) or frame.shape[:2] != (1080, 2400):
            return []
        row = [c for c in played if c.confidence >= self.conf_th and 300 <= c.cy <= 360]
        if not any(c.cx < 720 or c.cx > 1680 for c in row):
            return []
        wide = self._predict_cards(frame[235:460, 560:1840], dx=560, dy=235, conf=.80)
        extra = []
        for side in (-1, 1):
            half = sorted((c for c in row if (c.cx - 1200)*side > 0),
                          key=lambda c: -side*c.cx)
            if len(half) < 4 or not 39 <= (half[0].cx - half[1].cx)*side <= 60:
                continue
            edge = half[0]
            for c in sorted(wide, key=lambda c: side*c.cx):
                if (660 <= c.cx <= 1740 or abs(c.cy-edge.cy) > 12
                        or not 39 <= (c.cx-edge.cx)*side <= 60):
                    continue
                extra.append(c)
                edge = c
        return extra

    def read_classic_tracker(self, frame):
        return self._aux_cv.read_classic_tracker(frame)

    def read_open_bottom(self, frame: np.ndarray) -> List[str]:
        """Only accept all three corner ranks at the calibrated tracker positions."""
        if frame.shape[:2] != (1080, 2400):
            return []
        cards = sorted(self._predict_cards(frame[:106, 1550:1740], conf=.75, imgsz=480),
                       key=lambda c: c.cx)
        if len(cards) != 3 or any(abs(c.cx-x) > 9 for c, x in zip(cards, (39, 81, 122))):
            return []
        return [card.rank for card in cards]

    def detect(self, frame: np.ndarray) -> DetectionResult:
        h, w = frame.shape[:2]
        # 只做非牌类识别 (按钮/数字/记牌器/地主标识/场次/倒计时), 不跑 OpenCV
        # 牌模板匹配——牌全部由下面的 YOLO 一次检出, 不做重复功再丢弃 (M18)。
        det = self._aux_cv.detect_aux_only(frame)
        det.timestamp = time.time()

        if self.hand_crop is None:
            all_cards = self._predict_cards(frame)
        else:
            # 分带推理: 手牌带与出牌带各自裁剪 (与训练时的裁剪一致, 尺度才对得上),
            # 其余区域 (底牌/明牌/我方出牌) 用整帧兜底, 并丢弃落在两条带内的检出,
            # 避免同一张牌被多路重复计入。
            def in_box(c: CardInstance, box: Optional[Tuple[int, int, int, int]]) -> bool:
                if box is None or c.bbox is None:
                    return False
                return (box[0] <= (c.bbox[0] + c.bbox[2]) / 2 <= box[2]
                        and box[1] <= (c.bbox[1] + c.bbox[3]) / 2 <= box[3])

            def clip(box: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
                return (max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3]))

            all_cards = []
            hx1, hy1, hx2, hy2 = clip(self.hand_crop)
            band = frame[hy1:hy2, hx1:hx2]
            if band.size:
                all_cards += self._predict_cards(band, dx=hx1, dy=hy1)
            hand_box_px = (hx1, hy1, hx2, hy2)

            played_box_px: Optional[Tuple[int, int, int, int]] = None
            if self.played_crop is not None:
                px1, py1, px2, py2 = clip(self.played_crop)
                played_box_px = (px1, py1, px2, py2)
                pband = frame[py1:py2, px1:px2]
                if pband.size:
                    # 仅对低分的 2 复核同一位置的字形，其余牌仍使用原阈值。
                    verify_two = (self.played_two is not None and (h, w) == (1080, 2400)
                                  and self.conf_th == 0.25)
                    played = self._predict_cards(pband, dx=px1, dy=py1,
                                                 conf=0.15 if verify_two else self.conf_th)
                    played.extend(self._extend_played_edges(frame, played))
                    for card in played:
                        if card.confidence >= self.conf_th:
                            all_cards.append(card)
                        elif verify_two and card.rank == "2" and 301 <= card.cy <= 356:
                            x = round(card.cx)
                            roi = cv2.cvtColor(frame[250:385, x-40:x+40], cv2.COLOR_BGR2GRAY)
                            match = cv2.matchTemplate(roi, self.played_two, cv2.TM_CCOEFF_NORMED)
                            _, score, _, (dx, _) = cv2.minMaxLoc(match)
                            if score >= .96 and abs(dx + self.played_two.shape[1]/2 - 40) <= 13:
                                all_cards.append(card)

            my_box_px: Optional[Tuple[int, int, int, int]] = None
            if self.my_played_crop is not None:
                mx1, my1, mx2, my2 = clip(self.my_played_crop)
                my_box_px = (mx1, my1, mx2, my2)
                mband = frame[my1:my2, mx1:mx2]
                if mband.size:
                    all_cards += self._predict_cards(mband, dx=mx1, dy=my1)

            if self.full_frame_conf > 0:
                others = [c for c in self._predict_cards(frame, conf=self.full_frame_conf)
                          if not in_box(c, hand_box_px) and not in_box(c, played_box_px)
                          and not in_box(c, my_box_px)]
                all_cards += others
            elif self.played_model is not None:
                # 兼容旧配置: 出牌区单独权重时整帧推理
                others = [c for c in self._predict_cards(
                              frame, model=self.played_model, conf=self.played_conf_th,
                              imgsz=self.played_imgsz)
                          if not in_box(c, hand_box_px) and not in_box(c, played_box_px)
                          and not in_box(c, my_box_px)]
                all_cards += others

            # Edge extensions may overlap the full-frame pass as well as other bands.
            all_cards = self._nms_across_classes(all_cards)

        if not all_cards and self.played_joker is None:
            # 大厅没有牌，仍需统计本帧的按钮匹配分数。
            det.confidence = OpenCVDetector.compute_confidence(det)
            return det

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

        det.my_hand = self._filter_hand_duplicates(det.my_hand)
        self._check_opponent_ranks(frame, det.left_played, left_box)
        self._check_opponent_ranks(frame, det.right_played, right_box)
        self._recover_small_joker(frame, det.my_hand)
        self._check_hand_digits(frame, det.my_hand)
        det.my_hand = self._dedupe_unique_jokers(det.my_hand)
        det.left_played = self._dedupe_unique_jokers(det.left_played)
        det.right_played = self._dedupe_unique_jokers(det.right_played)
        det.my_played = self._dedupe_unique_jokers(det.my_played)
        det.left_mingpai = self._dedupe_unique_jokers(det.left_mingpai)
        det.landlord_cards = self._dedupe_unique_jokers(det.landlord_cards)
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
