"""第 2 层 (方案 A): OpenCV 28 类红黑角标 + 0-20 数字模板识别器。

核心特性 (方案第 14、16、17 页):
1. 28 类角标模板: 13 点数 x 红/黑 (如 10_red.png, 10_black.png) + SJ.png + BJ.png;
   支持多样本命名 (如 10_red_1.png, 10_red_2.png) 取最高匹配分。
2. binary_15 模式已删除 (审计 M19): 旧模式下 10_red 与 10_black 经二值化后形状
   相同、匹配分并列, 胜负由模板遍历顺序任意决定, 属不可复现的误识别。
   vision.opencv_mode 只接受 "split_28", 选 binary_15 会在初始化时直接报错。
   如需 15 类形状匹配, 应另建 15 类模板库, 而不是在 28 类库上做二值化合并。
3. 两套缩放模板: hand_cards/ 与 played_cards/ 独立成套 (手牌 127px vs 出牌 70px 约 0.55x);
   也支持 played_scale_mode="rescale_played" 将出牌区放大后复用手牌模板。
4. 记牌器 15 列数字识别 (从左到右: BJ, SJ, 2, A, K, Q, J, 10, 9, 8, 7, 6, 5, 4, 3)。
5. 统一输出 DetectionResult，下游状态层与策略层无感知切换 OpenCV / YOLO。
6. 启动 fail-fast: 手牌/出牌模板库为空时直接报错, 不返回"空识别当成功"的
   DetectionResult (见 __init__)。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from game.card_rules import is_valid_card_multiset, normalize_rank
from utils.logging_setup import get_logger, log_error, log_warning

logger = get_logger("vision.detector_opencv")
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

# 状态机/主循环/恢复层期望的按钮模板名 (game/state_machine.py, main.py,
# controller/recovery.py)。启动时校验按钮+弹窗模板库的并集, 缺失只告警不拦截
# (缺失的按钮只是在对应状态下识别不到, 不应让整机无法启动)。
EXPECTED_BUTTON_NAMES: Tuple[str, ...] = (
    "close_x", "popup_close", "quick_start", "play_again", "cancel_match", "no_afford",
    "ddz_entry",
)

# 场次横幅模板名约定 (vision/templates/mode/ 下):
#   classic*.png     -> 经典洗牌场横幅, 命中即 mode_is_classic=True
#   其它任意名 (*.png, 如 no_shuffle.png) -> 非经典场横幅, 命中即 False。
# 该目录目前不存在/为空是预期状态: 此时每帧 mode_is_classic=None、
# mode_checked=False、mode_unknown=True, 绝不猜测。
MODE_CLASSIC_PREFIX = "classic"

# 剩余张数/倒计时多位数字的合法上界 (M20: 0-20 为剩余张数; 倒计时放宽到 99)。
REMAINING_COUNT_MAX = 20
COUNTDOWN_MAX = 99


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


def _tight_crop_ink(img: np.ndarray) -> np.ndarray:
    """按墨迹包围盒紧裁: 以左上角像素为底色, 取与底色差异 > 30 的像素包围盒
    (外扩 1px)。模板可能是带边距的整图、cell 是连通域紧裁, 两边先各自
    紧裁到字形本身再比, 否则字形在画布内的偏移会直接拉低匹配分。"""
    if img.size == 0:
        return img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    bg = int(gray[0, 0])
    mask = (cv2.absdiff(gray, np.full_like(gray, bg)) > 30).astype(np.uint8)
    if int(mask.sum()) < 4:
        return img
    x, y, w, h = cv2.boundingRect(mask)
    pad = 1
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    return img[y0:y1, x0:x1]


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
        # M19: binary_15 已删除。旧模式下红/黑同点数模板二值化后完全相同,
        # 匹配并列、胜负任意, 不能作为有效识别模式保留。
        if self.opencv_mode == "binary_15":
            raise ValueError(
                "vision.opencv_mode='binary_15' 已删除: 二值化后 10_red 与 10_black 等红/黑"
                "同点数模板形状相同、匹配分并列, 识别结果由遍历顺序任意决定。"
                "请改用 opencv_mode='split_28' (28 类红黑角标模板); 如需 15 类形状匹配,"
                "请另建独立的 15 类模板库, 不要在 28 类库上做二值化合并。"
            )
        if self.opencv_mode != "split_28":
            raise ValueError(
                f"vision.opencv_mode={self.opencv_mode!r} 未知, 目前唯一支持 'split_28'。"
            )
        self.played_scale_mode = str(vision_cfg.get("played_scale_mode", "dual_templates"))
        self.played_rescale_factor = float(vision_cfg.get("played_rescale_factor", 1.814))
        self.match_threshold = float(vision_cfg.get("match_threshold", 0.80))
        self.button_threshold = float(vision_cfg.get("button_threshold", 0.78))
        self.digit_threshold = float(vision_cfg.get("digit_threshold", 0.82))
        # NMS 最佳与次佳分差阈值: 同一位置两类模板分差 >= 该值才算分得清,
        # 否则保留最佳但将其置信度压到 0.5 标记为 ambiguous。
        self.nms_margin = float(vision_cfg.get("nms_margin", 0.05))

        self.hand_templates = self._load_card_templates(self.templates_dir / "hand_cards")
        self.played_templates = self._load_card_templates(self.templates_dir / "played_cards")
        self.rem_digit_templates = self._load_simple_templates(self.templates_dir / "digits_remaining")
        # Whole numbers from the calibrated 2400x1080 table. The alarm at 1/2
        # moves the numeral down and changes its colour from white to yellow.
        self.classic_counts = {
            int(p.stem): cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            for p in (self.templates_dir / "remaining_classic").glob("*.png")
            if p.stem.isdigit()
        }
        self.tracker_digit_templates = self._load_simple_templates(self.templates_dir / "digits_tracker")
        self.joker_templates = self._load_simple_templates(self.templates_dir / "jokers")
        self.classic_tracker = self._load_simple_templates(self.templates_dir / "tracker_classic")
        self.button_templates = self._load_simple_templates(self.templates_dir / "buttons")
        self.badge_templates = self._load_simple_templates(self.templates_dir / "badges")
        self.popup_templates = self._load_simple_templates(self.templates_dir / "popups")
        self.mode_templates = self._load_simple_templates(self.templates_dir / "mode")
        self._last_low_conf_log_ts = 0.0  # 低置信度告警节流: 同一问题最多 5 秒记一次, 避免逐帧刷屏
        self._last_countdown_warn_ts = 0.0  # 倒计时读不到的告警节流 (5 秒一次)
        self._last_tracker_fail_ts = 0.0  # 记牌器列失败告警节流 (5 秒一次)
        self._mode_missing_logged = False  # 场次模板缺失只记一次
        loaded = {k: sum(len(v) for v in bank.values()) for k, bank in (
            ("hand", self.hand_templates), ("played", self.played_templates),
            ("rem_digits", self.rem_digit_templates), ("tracker_digits", self.tracker_digit_templates),
            ("buttons", self.button_templates), ("badges", self.badge_templates),
            ("popups", self.popup_templates), ("mode", self.mode_templates))}
        logger.info("OpenCV 模板已加载: %s (mode=%s, played_scale=%s)", loaded, self.opencv_mode, self.played_scale_mode)

        # 启动 fail-fast: 手牌/出牌任一模板库为空, 识别注定全空, 直接报错不启动,
        # 绝不返回"空 DetectionResult 当成功"。缺失目录一并写入日志便于补采。
        missing_dirs = [
            str(self.templates_dir / name)
            for name, bank in (("hand_cards", self.hand_templates), ("played_cards", self.played_templates))
            if not bank
        ]
        self.ready = not missing_dirs
        if missing_dirs:
            log_error(logger, "E_VISION_TEMPLATES_MISSING",
                      "手牌/出牌模板库为空, 检测器未就绪 (not-ready): 缺失 %s, 请用 vision/calibrate.py 裁剪模板后再启动",
                      missing_dirs)
            raise RuntimeError(
                f"OpenCV 检测器未就绪: 模板库为空 {missing_dirs}。"
                "请用 python -m vision.calibrate --crop-template <路径> 补采模板后再启动。"
            )

        # 按钮模板名校验: 对照状态机期望的 6 个名, 缺失的只告警 (启动时一次),
        # 列出缺失名, 便于按需补模板; 不拦截启动。
        have_buttons = set(self.button_templates) | set(self.popup_templates)
        missing_buttons = [n for n in EXPECTED_BUTTON_NAMES if n not in have_buttons]
        if missing_buttons:
            log_warning(logger, "E_VISION_TEMPLATES_MISSING",
                        "按钮模板缺失 (状态机期望, 对应状态下将识别不到): %s, 已有: %s",
                        missing_buttons, sorted(have_buttons))

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        # binary_15 已删除 (M19), 预处理恒为恒等变换。保留本方法是为了让牌/
        # 数字/按钮/徽章四类模板加载与 ROI 匹配走同一条预处理路径, 避免
        # raw 与二值化混用造成的不一致; 如需新预处理, 只改这里一处。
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
            # 与牌模板同一条 _preprocess 路径, 不留 raw-vs-预处理不一致。
            bank.setdefault(label, []).append(self._preprocess(img))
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

        # 非极大值抑制 (带最佳-次佳分差):
        # 同一位置只留一张牌; 仅当最佳与次佳分差 >= nms_margin (默认 0.05) 才算
        # 分得清而直接压制次佳; 若分差 < 阈值, 最佳也被标记为 ambiguous——
        # 保留它但将其置信度压到 0.5, 下游可据此降低对该张牌的信任, 而不是
        # 把一次并列误判当成高置信结果。
        raw_hits.sort(key=lambda c: c.confidence, reverse=True)
        kept: List[CardInstance] = []
        for cand in raw_hits:
            clash = next(
                (k for k in kept if abs(cand.cx - k.cx) < x_nms_px and abs(cand.cy - k.cy) < x_nms_px * 1.5),
                None,
            )
            if clash is not None:
                if clash.confidence - cand.confidence < self.nms_margin:
                    clash.confidence = min(clash.confidence, 0.5)
                continue
            kept.append(cand)
        kept.sort(key=lambda c: c.cx)
        return kept

    def _match_single_digit(
        self,
        cell: np.ndarray,
        bank: Dict[str, List[np.ndarray]],
    ) -> Optional[Tuple[int, float]]:
        """在单个数字 cell 内匹配 0-9 单数字模板, 返回 (值, 最佳分)。

        匹配方式: 输入与模板先各自按墨迹紧裁 (_tight_crop_ink), 再把模板
        按高度归一化到与输入等高 (过宽时改按宽度归一化), 然后滑动匹配。
        这样模板带边距、cell 紧裁、字形大小不一都不会因画布偏移拉低分数。
        平局处理 (已文档化, 全模块一致): 严格用 `>` 比较, 遍历顺序中先出现的
        标签在并列时获胜 (first wins); 绝不用 `>=` 让后出现的标签覆盖先者。
        bank 的插入顺序即模板文件排序后的顺序, 是确定性的。
        """
        if cell.size == 0:
            return None
        proc = _tight_crop_ink(self._preprocess(cell))
        rh, rw = proc.shape[:2]
        if rh == 0 or rw == 0:
            return None
        best_val: Optional[int] = None
        best_score = self.digit_threshold
        for label, tmpls in bank.items():
            if not (label.isdigit() and len(label) == 1):
                continue
            for tmpl in tmpls:
                tight = _tight_crop_ink(tmpl)
                th, tw = tight.shape[:2]
                if th == 0 or tw == 0:
                    continue
                # 按高度归一化 (保持宽高比); 归一化后过宽则改按宽度归一化。
                s = rh / th
                nw = max(1, int(round(tw * s)))
                if nw > rw:
                    s = rw / tw
                    nw = rw
                    nh = max(1, int(round(th * s)))
                else:
                    nh = rh
                interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
                use = cv2.resize(tight, (nw, nh), interpolation=interp)
                if use.shape[0] > rh or use.shape[1] > rw:
                    continue
                res = cv2.matchTemplate(proc, use, cv2.TM_CCOEFF_NORMED)
                score = float(res.max())
                if score > best_score:  # 严格 >, 先出现者赢得平局
                    best_score = score
                    best_val = int(label)
        if best_val is None:
            return None
        return best_val, best_score

    def _segment_digit_cells(self, roi: np.ndarray) -> Optional[List[np.ndarray]]:
        """把一位/两位数字 ROI 切成逐位 cell (M20)。

        先用连通域分割: 二值化后取连通域, 按高度过滤 (须占 ROI 高度一半以上,
        排除噪点/小划痕), 按 x 排序; 0-20 只需 1-2 位, 超过 2 个有效域即失败。
        若只剩 1 个连通域但 ROI 宽高比明显像两位 (宽 > 1.6 倍高), 则按宽度
        对半切分 (两位数字无间隙粘连时的兜底)。任一环节失败返回 None, 不猜数。
        """
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # 数字笔画可能是深色 (白底黑字) 或浅色 (深底亮字): 取前景像素较少的一侧。
        ink = (bw < 128).astype(np.uint8) if (bw < 128).mean() < 0.5 else (bw >= 128).astype(np.uint8)
        num, _labels, stats, _cent = cv2.connectedComponentsWithStats(ink, connectivity=8)
        h, w = roi.shape[:2]
        # 高度过滤不用 ROI 相对值: 数字字形通常只占 ROI 高度的一小部分
        # (如 countdown ROI 高 133px、字形约 19px), 任何 ROI 高度比例阈值
        # 都会把真数字滤掉。只用绝对下限 (ch>=6px, cw>=2px) 收候选, 再只
        # 留高度不低于最高候选一半的 (同行数字等高, 小噪点/划痕被筛掉)。
        cand = []
        for i in range(1, num):
            x, y, cw, ch, _area = [int(v) for v in stats[i]]
            if ch >= 6 and cw >= 2:
                cand.append((x, y, cw, ch))
        if not cand:
            return None
        max_ch = max(c for _x, _y, _w, c in cand)
        boxes = []
        for (x, y, cw, ch) in cand:
            if ch < 0.5 * max_ch:
                continue
            pad = 1
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(w, x + cw + pad)
            y1 = min(h, y + ch + pad)
            boxes.append((x, roi[y0:y1, x0:x1]))
        boxes.sort(key=lambda t: t[0])
        cells = [c for _x, c in boxes]
        if len(cells) == 1 and w > 1.6 * h:
            # 单连通域但 ROI 明显是两位宽: 对半切分再各读一位。
            mid = w // 2
            return [roi[:, :mid], roi[:, mid:]]
        if len(cells) in (1, 2):
            return cells
        return None

    def detect_digit(
        self,
        frame: np.ndarray,
        box: Tuple[float, float, float, float],
        bank: Dict[str, List[np.ndarray]],
        multi_digit: bool = False,
        max_value: Optional[int] = None,
    ) -> Optional[int]:
        """识别 ROI 内的数字。

        单数字模式 (multi_digit=False, 记牌器列专用, 每列 0-4): 整 ROI 与 0-9
        模板匹配, 最佳分须 >= digit_threshold, 否则 None。
        多位模式 (multi_digit=True, 剩余张数 0-20 与倒计时专用): 先把 ROI 按
        连通域/宽度切成逐位 cell, 每位各读一个 0-9, 再按十进制拼成整数;
        任一位读不到或切分失败都返回 None, 绝不猜一位数充数。
        整体数字模板 (如 "10".."20") 不再需要: 多位模式只用 0-9 单数字模板,
        bank 里即使有 "10" 标签也会被忽略。
        平局: 严格 `>` 比较, 先出现的标签获胜 (见 _match_single_digit)。
        """
        if not bank:
            return None
        roi, _, _ = _crop_norm(frame, box)
        if roi.size == 0:
            return None
        if not multi_digit:
            hit = self._match_single_digit(roi, bank)
            return hit[0] if hit else None
        cells = self._segment_digit_cells(roi)
        if not cells:
            return None
        value = 0
        for cell in cells:
            hit = self._match_single_digit(cell, bank)
            if hit is None:
                return None
            value = value * 10 + hit[0]
        limit = REMAINING_COUNT_MAX if max_value is None else max_value
        if value > limit:
            return None
        return value

    def detect_jokers(self, frame: np.ndarray) -> Optional[Tuple[int, int]]:
        """Read only the two joker columns of the expanded classic 2400x1080 tracker."""
        bank = self.joker_templates
        if frame.shape != (1080, 2400, 3) or not {"header", "0", "1"} <= bank.keys():
            return None

        def score(area, key):
            return cv2.minMaxLoc(cv2.matchTemplate(
                area, bank[key][0], cv2.TM_CCOEFF_NORMED))[1]

        if score(frame[2:51, 662:818], "header") < .93:
            return None
        counts = []
        for x in (700, 779):
            cell = frame[55:103, x-19:x+19]
            zero, one = score(cell, "0"), score(cell, "1")
            if max(zero, one) < .90 or abs(zero - one) < .15:
                return None
            counts.append(int(one > zero))
        return counts[0], counts[1]

    def read_classic_tracker(self, frame):
        """Read all 15 columns for turn-level comparison. The first two are wider."""
        bank = self.classic_tracker
        if frame.shape != (1080, 2400, 3) or not {"header", "0", "1", "2", "3", "4"} <= bank.keys():
            return None
        header = cv2.matchTemplate(frame[2:51, 663:1550], bank["header"][0], cv2.TM_CCOEFF_NORMED)
        if cv2.minMaxLoc(header)[1] < .94:
            return None
        centers = (700, 779, 845, 901, 958, 1015, 1070, 1127, 1184, 1241, 1297, 1352, 1410, 1466, 1520)
        counts = {}
        for rank, x in zip(TRACKER_COLUMN_ORDER, centers):
            roi = frame[55:103, x-20:x+20]
            scores = [cv2.minMaxLoc(cv2.matchTemplate(
                roi, bank[str(i)][0], cv2.TM_CCOEFF_NORMED))[1] for i in range(5)]
            value = scores.index(max(scores))
            if (scores[value] < .91 or scores[value] - sorted(scores)[-2] < .10
                    or (rank in ("BJ", "SJ") and value > 1)):
                return None
            counts[rank] = value
        return counts

    def detect_tracker_counts(self, frame: np.ndarray) -> Optional[Dict[str, int]]:
        """识别顶部记牌器 15 列数字。

        ALL-OR-NOTHING: 15 列中任一列读不到、或读数超出该列合法上界
        (SJ/BJ 最多 1, 其余最多 4), 整表返回 None, 不返回"部分列可信"的
        半张表——下游守恒校验 (game/state.py) 依赖整表一致, 半张表比无表
        更危险。失败时记一条节流告警 (5 秒一次) 说明是哪一列失败。
        """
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
                now = time.time()
                if now - self._last_tracker_fail_ts >= 5.0:
                    self._last_tracker_fail_ts = now
                    log_warning(logger, "E_VISION_LOW_CONF",
                                "记牌器 all-or-nothing 失败: 第 %d 列 (%s) 读数=%s, 整表返回 None",
                                idx, rank, val)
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
        proc_roi = self._preprocess(roi)
        rh, rw = proc_roi.shape[:2]
        for name, tmpls in bank.items():
            if allow_names is not None and name not in allow_names:
                continue
            best_score = self.button_threshold
            best_inst: Optional[ButtonInstance] = None
            for tmpl in tmpls:
                th, tw = tmpl.shape[:2]
                if th > rh or tw > rw:
                    continue
                res = cv2.matchTemplate(proc_roi, tmpl, cv2.TM_CCOEFF_NORMED)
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

    def _detect_mode(self, frame: np.ndarray, det: DetectionResult) -> None:
        """B2: 每帧校验场次模式 (mode_banner ROI + mode 模板库)。

        模板库为空时不做任何猜测 (不用 OCR、不用启发式): mode_is_classic=None、
        mode_checked=False、mode_unknown=True, 并只记一次 E_VISION_TEMPLATES_MISSING。
        模板库存在但无模板命中: mode_checked=True、mode_unknown=True、
        mode_is_classic=None (已校验、未知, 不等于经典)。
        classic 模板命中且分高于其它: True; 其它模板命中更高: False。
        """
        det.mode_checked = False
        det.mode_unknown = True
        det.mode_is_classic = None
        if not self.mode_templates:
            if not self._mode_missing_logged:
                self._mode_missing_logged = True
                log_error(logger, "E_VISION_TEMPLATES_MISSING",
                          "场次模式未校验: vision/templates/mode/ 为空, mode_is_classic=None "
                          "(mode_checked=False, mode_unknown=True); 请裁剪经典/非经典横幅模板后再启用校验")
            return
        box = self.regions.get_optional("mode_banner")
        if not box:
            return
        roi, _, _ = _crop_norm(frame, tuple(box))
        if roi.size == 0:
            return
        det.mode_checked = True
        proc_roi = self._preprocess(roi)
        rh, rw = proc_roi.shape[:2]
        best_classic = 0.0
        best_other = 0.0
        for name, tmpls in self.mode_templates.items():
            for tmpl in tmpls:
                th, tw = tmpl.shape[:2]
                if th > rh or tw > rw:
                    continue
                res = cv2.matchTemplate(proc_roi, tmpl, cv2.TM_CCOEFF_NORMED)
                score = float(res.max())
                if name.startswith(MODE_CLASSIC_PREFIX):
                    best_classic = max(best_classic, score)
                else:
                    best_other = max(best_other, score)
        if max(best_classic, best_other) < self.button_threshold:
            return  # 已校验但无命中: 保持 unknown
        det.mode_unknown = False
        det.mode_is_classic = best_classic >= best_other

    def _detect_countdown(self, frame: np.ndarray, det: DetectionResult) -> None:
        """B3: 每帧读倒计时 (countdown_call 优先, 其次 countdown_follow)。

        两 ROI 各按多位数字切分读取 (M20); 读到即填 countdown_s 并记来源
        countdown_source; 两处都读不到则 countdown_s=None、countdown_source=None,
        并记一条节流告警 (5 秒最多一次), 不用上一帧的残留值充数。
        注意: countdown ROI 内含闹钟图标, 若连通域切分被图标干扰导致读不到,
        会如实返回 None (见 _segment_digit_cells), 需另标纯数字子 ROI 才能根治。
        """
        det.countdown_s = None
        det.countdown_source = None
        if not self.rem_digit_templates:
            return
        for region_name in ("countdown_call", "countdown_follow"):
            box = self.regions.get_optional(region_name)
            if not box:
                continue
            val = self.detect_digit(frame, tuple(box), self.rem_digit_templates,
                                    multi_digit=True, max_value=COUNTDOWN_MAX)
            if val is not None:
                det.countdown_s = val
                det.countdown_source = region_name
                return
        now = time.time()
        if now - self._last_countdown_warn_ts >= 5.0:
            self._last_countdown_warn_ts = now
            log_warning(logger, "E_VISION_LOW_CONF",
                        "倒计时两处 ROI (countdown_call/countdown_follow) 均读不到数字, countdown_s=None")

    def classic_count(self, frame, seat):
        if frame.shape[:2] != (1080, 2400) or len(self.classic_counts) != 20:
            return None
        x = {"left": 801, "right": 1598}[seat]
        roi = frame[458:530, x-30:x+30]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        scores = []
        for number, template in self.classic_counts.items():
            if template is None:
                return None
            channel = roi[:, :, 0] if number <= 2 else gray
            match = cv2.matchTemplate(channel, template, cv2.TM_CCOEFF_NORMED)
            scores.append((cv2.minMaxLoc(match)[1], number))
        scores.sort(reverse=True)
        score, number = scores[0]
        if score >= .90 and score - scores[1][0] >= .06:
            return number
        return None

    def detect_aux_only(self, frame: np.ndarray) -> DetectionResult:
        """只做非牌类识别 (场次模式/剩余张数/记牌器/按钮/徽章/倒计时)。

        供 YOLODetector 复用: YOLO 接管全部牌角标检测, 不应再跑一遍 OpenCV
        全量 detect() 后把牌结果丢弃 (M18)。本方法不做任何牌模板匹配,
        也不定最终 confidence——调用方 (YOLO) 在填入牌结果后自行按
        DetectionResult 文档的公式重算 confidence。
        """
        h, w = frame.shape[:2]
        det = DetectionResult(timestamp=time.time(), frame_size=(w, h))
        self._detect_mode(frame, det)

        # 4. 剩余张数 (多位, 0-20) 与顶部记牌器 (单列单数字, all-or-nothing)
        det.left_count = self.detect_digit(frame, self.regions.require_box("left_count"),
                                           self.rem_digit_templates, multi_digit=True)
        det.right_count = self.detect_digit(frame, self.regions.require_box("right_count"),
                                            self.rem_digit_templates, multi_digit=True)
        if det.left_count is None:
            det.left_count = self.classic_count(frame, "left")
        if det.right_count is None:
            det.right_count = self.classic_count(frame, "right")
        det.tracker_counts = self.detect_tracker_counts(frame)
        det.joker_counts = self.detect_jokers(frame)

        # 倒计时 (B3)
        self._detect_countdown(frame, det)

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
        # 场次选择页的"快速开始": 被踢出房间/退出后会回到该页, 该页没有任何按钮落在
        # btn_bar 里, 不单独搜就会卡死在这一页。
        qs_box = self.regions.get_optional("btn_quick_start")
        if qs_box is not None:
            det.buttons.update(self.detect_buttons_in_roi(frame, tuple(qs_box), self.button_templates, allow_names=["quick_start"]))
        # 游戏主菜单的"斗地主合集"入口: 异常恢复重启客户端后会落在主菜单, 该页既没有
        # start 也没有 quick_start, 不单独搜就会陷入"重启->主菜单->再重启"的死循环。
        ddz_box = self.regions.get_optional("btn_ddz_entry")
        if ddz_box is not None:
            det.buttons.update(self.detect_buttons_in_roi(frame, tuple(ddz_box), self.button_templates, allow_names=["ddz_entry"]))

        # 6. 地主标识判定 (方案第 20 页: 帽子为主、末张地主角标交叉校验)
        # 己方标识与对手的渲染不完全一样: 实测对手用的 landlord_hat 模板在己方区域
        # 只有 0.65 分, 所以己方单独裁了一套 landlord_hat_me。
        if (self._has_badge(frame, "my_landlord_badge", "landlord_hat")
                or self._has_badge(frame, "my_landlord_badge", "landlord_hat_me")
                or self._has_badge(frame, "my_hand_landlord_corner", "landlord_corner")):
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
        return det

    @staticmethod
    def compute_confidence(det: DetectionResult) -> float:
        """按 DetectionResult 文档公式计算置信度: 全部牌 (手牌+各出牌区+
        明牌+底牌) 与全部按钮的 confidence 均值; 无检出为 0.0。"""
        confs = (
            [c.confidence for c in det.my_hand]
            + [c.confidence for c in det.left_played]
            + [c.confidence for c in det.right_played]
            + [c.confidence for c in det.my_played]
            + [c.confidence for c in det.left_mingpai]
            + [c.confidence for c in det.landlord_cards]
            + [b.confidence for b in det.buttons.values()]
        )
        return float(sum(confs) / len(confs)) if confs else 0.0

    def detect(self, frame: np.ndarray) -> DetectionResult:
        det = self.detect_aux_only(frame)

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

        # 7. 三道校验之一: 合法性 & 置信度汇总 (含全部出牌区, 见 compute_confidence)
        det.confidence = self.compute_confidence(det)
        if det.my_hand and not is_valid_card_multiset([c.rank for c in det.my_hand]):
            det.history_confident = False
            det.confidence = min(det.confidence, 0.4)
            log_warning(logger, "E_VISION_LOW_CONF", "手牌非法多重集 (同点数超 4 张或王超 1 张): %s, 置信度压到 %.2f",
                        [c.rank for c in det.my_hand], det.confidence)
        elif det.confidence < 0.75 and det.my_hand:
            now = time.time()
            if now - self._last_low_conf_log_ts >= 5.0:
                self._last_low_conf_log_ts = now
                log_warning(logger, "E_VISION_LOW_CONF", "本帧识别置信度低: %.2f (手牌 %d 张), 建议等下一帧或查快照",
                            det.confidence, len(det.my_hand))

        return det
