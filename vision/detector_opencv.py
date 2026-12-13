"""第 2 层 (方案 A): OpenCV 28 类红黑角标 + 0-20 数字模板识别器。

核心特性 (方案第 14、16、17 页):
1. 28 类角标模板: 13 点数 x 红/黑 (如 10_red.png, 10_black.png) + SJ.png + BJ.png;
   支持多样本命名 (如 10_red_1.png, 10_red_2.png) 取最高匹配分。
2. 备选 binary_15 模式: 自适应二值化/Canny 边缘预处理后走 15 类形状匹配，供阶段一 A/B 对比。
3. 两套缩放模板: hand_cards/ 与 played_cards/ 独立成套 (手牌 127px vs 出牌 70px 约 0.55x);
   也支持 played_scale_mode="rescale_played" 将出牌区放大后复用手牌模板。
4. 记牌器 15 列数字识别 (从左到右: BJ, SJ, 2, A, K, Q, J, 10, 9, 8, 7, 6, 5, 4, 3)。
5. 统一输出 DetectionResult，下游状态层与策略层无感知切换 OpenCV / YOLO。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from game.card_rules import is_valid_card_multiset, normalize_rank
from utils.config_loader import RegionConfig
from vision.types import ButtonInstance, CardInstance, DetectionResult

# 顶部记牌器从左到右的 15 列固定顺序 (依据实机图 3、图 5 核实)
TRACKER_COLUMN_ORDER: Tuple[str, ...] = (
    "BJ", "SJ", "2", "A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3"
)

# 28 类标准标签名
CARD_CLASSES_28: Tuple[str, ...] = tuple(
    [f"{r}_{c}" for r in ("3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2") for c in ("red", "black")]
    + ["SJ", "BJ"]
)


def _crop_norm(frame: np.ndarray, box: Tuple[float, float, float, float]) -> Tuple[np.ndarray, int, int]:
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(round(box[0] * w))))
    y1 = max(0, min(h - 1, int(round(box[1] * h))))
    x2 = max(x1 + 1, min(w, int(round(box[2] * w))))
    y2 = max(y1 + 1, min(h, int(round(box[3] * h))))
    return frame[y1:y2, x1:x2], x1, y1


def _parse_card_label(stem: str) -> Tuple[str, str]:
    """解析模板文件名如 '10_red_1' -> ('10', 'red'), 'BJ_2' -> ('BJ', 'joker_red')。"""
    parts = stem.split("_")
    rank_raw = parts[0].upper()
    if rank_raw in ("BJ", "D"):
        return "BJ", "joker_red"
    if rank_raw in ("SJ", "X"):
        return "SJ", "joker_black"
    rank = normalize_rank(rank_raw)
    color = parts[1].lower() if len(parts) >= 2 and parts[1].lower() in ("red", "black") else "unknown"
    return rank, color


class OpenCVDetector:
    def __init__(
        self,
        regions: RegionConfig,
        vision_cfg: Dict[str, object],
        templates_dir: str | Path = "vision/templates",
    ) -> None:
        self.regions = regions
        self.cfg = vision_cfg
        self.templates_dir = Path(templates_dir)

        self.opencv_mode = str(vision_cfg.get("opencv_mode", "split_28"))
        self.played_scale_mode = str(vision_cfg.get("played_scale_mode", "dual_templates"))
        self.played_rescale_factor = float(vision_cfg.get("played_rescale_factor", 1.814))
        self.match_threshold = float(vision_cfg.get("match_threshold", 0.80))
        self.button_threshold = float(vision_cfg.get("button_threshold", 0.78))
        self.digit_threshold = float(vision_cfg.get("digit_threshold", 0.82))

        self.hand_templates = self._load_card_templates(self.templates_dir / "hand_cards")
        self.played_templates = self._load_card_templates(self.templates_dir / "played_cards")
        self.rem_digit_templates = self._load_simple_templates(self.templates_dir / "digits_remaining")
        self.tracker_digit_templates = self._load_simple_templates(self.templates_dir / "digits_tracker")
        self.button_templates = self._load_simple_templates(self.templates_dir / "buttons")
        self.badge_templates = self._load_simple_templates(self.templates_dir / "badges")
        self.popup_templates = self._load_simple_templates(self.templates_dir / "popups")

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        if self.opencv_mode == "binary_15":
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            return cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )
        return img

    def _load_card_templates(self, folder: Path) -> Dict[Tuple[str, str], List[np.ndarray]]:
        bank: Dict[Tuple[str, str], List[np.ndarray]] = {}
        if not folder.exists():
            return bank
        for p in sorted(folder.glob("*.png")):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue
            try:
                key = _parse_card_label(p.stem)
            except ValueError:
                continue
            bank.setdefault(key, []).append(self._preprocess(img))
        return bank

    def _load_simple_templates(self, folder: Path) -> Dict[str, List[np.ndarray]]:
        bank: Dict[str, List[np.ndarray]] = {}
        if not folder.exists():
            return bank
        for p in sorted(folder.glob("*.png")):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue
            # 支持 name_1.png 多样本合并到同一类 name
            stem = p.stem
            parts = stem.rsplit("_", 1)
            label = parts[0] if (len(parts) == 2 and parts[1].isdigit()) else stem
            bank.setdefault(label, []).append(img)
        return bank

    def detect_cards_in_roi(
        self,
        frame: np.ndarray,
        box: Tuple[float, float, float, float],
        use_played_scale: bool = False,
        x_nms_px: int = 18,
    ) -> List[CardInstance]:
        roi, ox, oy = _crop_norm(frame, box)
        if roi.size == 0:
            return []

        scale = 1.0
        if use_played_scale and self.played_scale_mode == "rescale_played":
            scale = self.played_rescale_factor
            work_roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            bank = self.hand_templates
        elif use_played_scale and self.played_templates:
            work_roi = roi
            bank = self.played_templates
        else:
            work_roi = roi
            bank = self.hand_templates

        if not bank:
            return []

        proc_roi = self._preprocess(work_roi)
        raw_hits: List[CardInstance] = []
        rh, rw = proc_roi.shape[:2]

        for (rank, color), tmpls in bank.items():
            for tmpl in tmpls:
                th, tw = tmpl.shape[:2]
                if th >= rh or tw >= rw:
                    continue
                res = cv2.matchTemplate(proc_roi, tmpl, cv2.TM_CCOEFF_NORMED)
                ys, xs = np.where(res >= self.match_threshold)
                for y, x in zip(ys.tolist(), xs.tolist()):
                    score = float(res[y, x])
                    cx = ox + (x + tw / 2.0) / scale
                    cy = oy + (y + th / 2.0) / scale
                    bbox = (
                        int(ox + x / scale),
                        int(oy + y / scale),
                        int(ox + (x + tw) / scale),
                        int(oy + (y + th) / scale),
                    )
                    raw_hits.append(CardInstance(rank=rank, color=color, cx=cx, cy=cy, confidence=score, bbox=bbox))

        # 非极大值抑制: 同一水平/垂直邻近位置仅保留得分最高的类别，最终按 x 坐标排序
        raw_hits.sort(key=lambda c: c.confidence, reverse=True)
        kept: List[CardInstance] = []
        for cand in raw_hits:
            if any(abs(cand.cx - k.cx) < x_nms_px and abs(cand.cy - k.cy) < x_nms_px * 1.5 for k in kept):
                continue
            kept.append(cand)
        kept.sort(key=lambda c: c.cx)
        return kept

    def detect_digit(
        self,
        frame: np.ndarray,
        box: Tuple[float, float, float, float],
        bank: Dict[str, List[np.ndarray]],
    ) -> Optional[int]:
        if not bank:
            return None
        roi, _, _ = _crop_norm(frame, box)
        if roi.size == 0:
            return None
        best_val: Optional[int] = None
        best_score = self.digit_threshold
        rh, rw = roi.shape[:2]
        for label, tmpls in bank.items():
            if not label.isdigit():
                continue
            for tmpl in tmpls:
                th, tw = tmpl.shape[:2]
                if th > rh or tw > rw:
                    continue
                res = cv2.matchTemplate(roi, tmpl, cv2.TM_CCOEFF_NORMED)
                score = float(res.max())
                if score >= best_score:
                    best_score = score
                    best_val = int(label)
        return best_val

    def detect_tracker_counts(self, frame: np.ndarray) -> Optional[Dict[str, int]]:
        """识别顶部记牌器 15 列数字; 若未加载数字模板或任一列识别失败则返回 None。"""
        if not self.tracker_digit_templates:
            return None
        box = self.regions.get_optional("top_card_tracker")
        if not box:
            return None
        x1, y1, x2, y2 = [float(v) for v in box]
        # 数字位于记牌器条下半部分 (上半部分是点数标题)
        num_y1 = y1 + (y2 - y1) * 0.45
        col_w = (x2 - x1) / len(TRACKER_COLUMN_ORDER)
        counts: Dict[str, int] = {}
        for idx, rank in enumerate(TRACKER_COLUMN_ORDER):
            cbox = (x1 + idx * col_w, num_y1, x1 + (idx + 1) * col_w, y2)
            val = self.detect_digit(frame, cbox, self.tracker_digit_templates)
            if val is None or val > (1 if rank in ("SJ", "BJ") else 4):
                return None
            counts[rank] = val
        return counts

    def detect_buttons_in_roi(
        self,
        frame: np.ndarray,
        box: Tuple[float, float, float, float],
        bank: Dict[str, List[np.ndarray]],
        allow_names: Optional[Sequence[str]] = None,
    ) -> Dict[str, ButtonInstance]:
        found: Dict[str, ButtonInstance] = {}
        if not bank:
            return found
        roi, ox, oy = _crop_norm(frame, box)
        if roi.size == 0:
            return found
        rh, rw = roi.shape[:2]
        for name, tmpls in bank.items():
            if allow_names is not None and name not in allow_names:
                continue
            best_score = self.button_threshold
            best_inst: Optional[ButtonInstance] = None
            for tmpl in tmpls:
                th, tw = tmpl.shape[:2]
                if th > rh or tw > rw:
                    continue
                res = cv2.matchTemplate(roi, tmpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if float(max_val) >= best_score:
                    best_score = float(max_val)
                    bx1 = ox + int(max_loc[0])
                    by1 = oy + int(max_loc[1])
                    best_inst = ButtonInstance(
                        name=name,
                        cx=bx1 + tw / 2.0,
                        cy=by1 + th / 2.0,
                        confidence=best_score,
                        bbox=(bx1, by1, bx1 + tw, by1 + th),
                    )
            if best_inst is not None:
                found[name] = best_inst
        return found

    def _has_badge(self, frame: np.ndarray, region_name: str, badge_key: str) -> bool:
        box = self.regions.get_optional(region_name)
        if not box or badge_key not in self.badge_templates:
            return False
        hits = self.detect_buttons_in_roi(frame, tuple(box), self.badge_templates, allow_names=[badge_key])
        return badge_key in hits

    def detect(self, frame: np.ndarray) -> DetectionResult:
        h, w = frame.shape[:2]
        det = DetectionResult(timestamp=time.time(), frame_size=(w, h))

        # 1. 手牌识别 (动态居中排布，全框扫描每帧重定位)
        hand_box = self.regions.require_box("my_hand")
        det.my_hand = self.detect_cards_in_roi(frame, hand_box, use_played_scale=False)

        # 2. 左右出牌区、自家出牌区 (my_played 为 TBD 时跳过而不盲猜)
        det.left_played = self.detect_cards_in_roi(frame, self.regions.require_box("left_played"), use_played_scale=True)
        det.right_played = self.detect_cards_in_roi(frame, self.regions.require_box("right_played"), use_played_scale=True)
        my_played_box = self.regions.get_optional("my_played")
        if my_played_box is not None:
            det.my_played = self.detect_cards_in_roi(frame, tuple(my_played_box), use_played_scale=True)

        # 3. 左家明牌区与底牌展开区
        mingpai_box = self.regions.get_optional("left_mingpai")
        if mingpai_box is not None:
            det.left_mingpai = self.detect_cards_in_roi(frame, tuple(mingpai_box), use_played_scale=True)
        bottom_box = self.regions.get_optional("bottom_cards_opened")
        if bottom_box is not None:
            det.landlord_cards = self.detect_cards_in_roi(frame, tuple(bottom_box), use_played_scale=True)

        # 4. 剩余张数与顶部记牌器
        det.left_count = self.detect_digit(frame, self.regions.require_box("left_count"), self.rem_digit_templates)
        det.right_count = self.detect_digit(frame, self.regions.require_box("right_count"), self.rem_digit_templates)
        det.tracker_counts = self.detect_tracker_counts(frame)

        # 5. 动态按钮条 + 弹窗关闭 + 托管按钮
        det.buttons.update(self.detect_buttons_in_roi(frame, self.regions.require_box("btn_bar"), self.button_templates))
        popup_box = self.regions.get_optional("popup_close_area")
        if popup_box is not None:
            det.buttons.update(self.detect_buttons_in_roi(frame, tuple(popup_box), self.popup_templates))
        unhost_box = self.regions.get_optional("btn_unhost")
        if unhost_box is not None:
            unhost_hits = self.detect_buttons_in_roi(frame, tuple(unhost_box), self.button_templates, allow_names=["unhost"])
            det.buttons.update(unhost_hits)
            if "unhost" in unhost_hits:
                det.trustee = True
        cont_box = self.regions.get_optional("btn_continue")
        if cont_box is not None:
            det.buttons.update(self.detect_buttons_in_roi(frame, tuple(cont_box), self.button_templates, allow_names=["continue", "play_again"]))

        # 6. 地主标识判定 (方案第 20 页: 帽子为主、末张地主角标交叉校验)
        if self._has_badge(frame, "my_landlord_badge", "landlord_hat") or self._has_badge(
            frame, "my_hand_landlord_corner", "landlord_corner"
        ):
            det.landlord_seat = "me"
        else:
            opp_badge = self.regions.get_optional("opp_landlord_badge")
            if isinstance(opp_badge, dict):
                if "left" in opp_badge and self.detect_buttons_in_roi(
                    frame, tuple(opp_badge["left"]), self.badge_templates, allow_names=["landlord_hat"]
                ):
                    det.landlord_seat = "left"
                elif "right" in opp_badge and self.detect_buttons_in_roi(
                    frame, tuple(opp_badge["right"]), self.badge_templates, allow_names=["landlord_hat"]
                ):
                    det.landlord_seat = "right"

        # 7. 三道校验之一: 合法性 & 置信度汇总
        confs = [c.confidence for c in det.my_hand] + [b.confidence for b in det.buttons.values()]
        det.confidence = float(sum(confs) / len(confs)) if confs else 0.0
        if det.my_hand and not is_valid_card_multiset([c.rank for c in det.my_hand]):
            det.history_confident = False
            det.confidence = min(det.confidence, 0.4)

        return det
