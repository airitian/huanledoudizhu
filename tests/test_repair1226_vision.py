"""Repair-1226 vision regressions: joker uniqueness, single-vs-rocket,
hand SJ recovery at any hand size, and small-hand duplicate filtering.

Unit tests build the detector without loading YOLO weights; the final
integration test replays qa/targets.json end to end (skipped if the
sample frames or weights are absent).
"""
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision.detector_yolo import YOLODetector
from vision.types import CardInstance

ROOT = Path(__file__).resolve().parents[1]
LEFT = (0.235, 0.215, 0.520, 0.425)
RIGHT = (0.480, 0.215, 0.765, 0.425)
ANCHORS = {
    "left_played_single_anchor": (0.321, 0.242, 0.376, 0.405),
    "right_played_single_anchor": (0.622, 0.242, 0.682, 0.405),
}


class _Regions:
    def get_optional(self, name):
        return ANCHORS.get(name)


def bare_detector():
    det = object.__new__(YOLODetector)
    det.regions = _Regions()
    det.small_joker = cv2.imread(str(ROOT / "vision/templates/hand_cards/SJ_2.png"))
    det.played_joker = cv2.imread(str(ROOT / "vision/templates/played_small_joker.png"))
    det.played_corrections = {}
    det.played_two = None
    return det


def card(rank, cx, cy=760, conf=0.95, width=52, height=153):
    return CardInstance(rank, "unknown", cx, cy, conf,
                        (int(cx - width / 2), int(cy - height / 2),
                         int(cx + width / 2), int(cy + height / 2)))


def frame_of(rel):
    path = ROOT / rel
    if not path.exists():
        pytest.skip(f"sample frame missing: {rel}")
    return cv2.imread(str(path))


# --- small-hand duplicate filtering (1-5 cards) ---------------------------

def test_small_hand_single_card_duplicate_dropped():
    cards = [card("3", 1116, conf=0.97), card("3", 1169, conf=0.574, width=48)]
    kept = YOLODetector._filter_hand_duplicates(cards)
    assert [c.rank for c in kept] == ["3"]
    assert kept[0].confidence == 0.97


def test_small_hand_real_pair_kept():
    # A real pair sits one full pitch (85px) apart, both confident.
    cards = [card("3", 1116, conf=0.97), card("3", 1201, conf=0.96)]
    assert len(YOLODetector._filter_hand_duplicates(cards)) == 2


def test_small_hand_tight_confident_pair_not_merged():
    # Tight gap but both boxes confident: uncertain, keep both.
    cards = [card("3", 1116, conf=0.97), card("3", 1169, conf=0.93, width=48)]
    assert len(YOLODetector._filter_hand_duplicates(cards)) == 2


def test_small_hand_five_cards_with_pair_kept():
    cards = [card("2", 944), card("10", 1031), card("10", 1116),
             card("10", 1201), card("10", 1286)]
    assert len(YOLODetector._filter_hand_duplicates(cards)) == 5


# --- one deck, one of each joker ------------------------------------------

def test_dedupe_unique_jokers_keeps_glyph_box_over_figure_box():
    glyph = card("SJ", 784, cy=312, conf=0.26, width=27, height=87)
    figure = card("SJ", 842, cy=348, conf=0.356, width=45, height=134)
    kept = YOLODetector._dedupe_unique_jokers([glyph, figure])
    assert kept == [glyph]


def test_dedupe_unique_jokers_hand_keeps_higher_confidence():
    weak = card("BJ", 371, conf=0.28)
    strong = card("BJ", 375, conf=0.80)
    sj = card("SJ", 455, conf=0.28)
    kept = YOLODetector._dedupe_unique_jokers([weak, strong, sj])
    assert sorted(c.rank for c in kept) == ["BJ", "SJ"]
    assert strong in kept and weak not in kept


def test_dedupe_unique_jokers_rocket_untouched():
    cards = [card("BJ", 1456, cy=312, width=24, height=85),
             card("SJ", 1518, cy=312, width=27, height=87)]
    assert YOLODetector._dedupe_unique_jokers(cards) == cards


# --- hand SJ recovery ------------------------------------------------------

def test_hand_sj_recovered_between_bj_and_double_pitch_gap():
    frame = frame_of("qa/exact/G02/f010.png")
    cards = [card("BJ", 371, conf=0.42), card("2", 539, conf=0.83),
             card("2", 626), card("2", 710)]
    bare_detector()._recover_small_joker(frame, cards)
    assert sorted(c.rank for c in cards) == ["2", "2", "2", "BJ", "SJ"]


def test_hand_sj_not_invented_without_gap_or_template():
    frame = frame_of("qa/exact/G02/f010.png")
    # Normal pitch after BJ: no missing column, nothing added.
    cards = [card("BJ", 371), card("2", 456), card("2", 541)]
    bare_detector()._recover_small_joker(frame, cards)
    assert [c.rank for c in cards] == ["BJ", "2", "2"]
    # Double-pitch gap but blank frame: template does not verify, no card.
    blank = np.zeros((1080, 2400, 3), dtype=np.uint8)
    cards = [card("BJ", 371), card("2", 539), card("2", 626)]
    bare_detector()._recover_small_joker(blank, cards)
    assert [c.rank for c in cards] == ["BJ", "2", "2"]


# --- played single joker vs rocket ----------------------------------------

def test_played_figure_box_is_not_a_second_sj():
    frame = frame_of("qa/exact/G05/before03.png")
    cards = [card("SJ", 784, cy=312, conf=0.26, width=27, height=87),
             card("9", 842, cy=348, conf=0.356, width=45, height=134)]
    bare_detector()._check_opponent_ranks(frame, cards, LEFT)
    assert [c.rank for c in cards] == ["SJ"]


def test_played_rocket_sj_recovered_next_to_bj():
    frame = frame_of("qa/exact/G08/before04.png")
    cards = [card("BJ", 1456, cy=312, conf=0.87, width=24, height=85)]
    bare_detector()._check_opponent_ranks(frame, cards, RIGHT)
    assert sorted(c.rank for c in cards) == ["BJ", "SJ"]


def test_played_single_bj_not_promoted_to_rocket():
    frame = frame_of("qa/exact/G07/f052.png")
    cards = [card("BJ", 1511, cy=312, conf=0.67, width=26, height=85)]
    bare_detector()._check_opponent_ranks(frame, cards, RIGHT)
    assert [c.rank for c in cards] == ["BJ"]


def test_played_occluded_single_bj_recovered_by_template_and_red_ink():
    frame = frame_of("qa/exact/G07/f050.png")
    cards = []
    bare_detector()._check_opponent_ranks(frame, cards, RIGHT)
    assert [c.rank for c in cards] == ["BJ"]


def test_played_non_joker_play_gets_no_joker():
    frame = frame_of("qa/exact/G06/before12.png")
    cards = [card("K", 790 + 56 * i, cy=327, width=35, height=119)
             for i in range(4)]
    bare_detector()._check_opponent_ranks(frame, cards, LEFT)
    assert [c.rank for c in cards] == ["K"] * 4
    # Empty bucket on a frame with no joker in that area: stays empty.
    cards = []
    bare_detector()._check_opponent_ranks(frame, cards, RIGHT)
    assert cards == []


# --- end to end ------------------------------------------------------------

def test_qa_1226_targets_end_to_end():
    targets_path = ROOT / "qa/targets.json"
    if not targets_path.exists() or not (ROOT / "models/yolo_cards_15.pt").exists():
        pytest.skip("qa samples or weights missing")
    from utils.config_loader import load_config

    cfg = load_config(str(ROOT / "config"))
    cfg.strategy["vision"]["yolo"]["device"] = "cpu"
    det = YOLODetector(cfg.regions, cfg.strategy["vision"])
    for case in json.loads(targets_path.read_text(encoding="utf-8")):
        image = cv2.imread(str(ROOT / case["file"]))
        assert image is not None, case["file"]
        got = [c.rank for c in getattr(det.detect(image), case["field"])]
        assert Counter(got) == Counter(case["expected"]), (case["file"], got)
