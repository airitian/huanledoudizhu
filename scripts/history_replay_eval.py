"""Offline history screenshot replay evaluation (no phone, no clicking).

Ground truth: human labels only (labels.txt / count_labels.txt /
counts_validation.txt first two numeric columns). frames.csv actual_*
and counts_validation historical predictions are baseline-only, never
labels. Images deduplicated by SHA256. Originals opened read-only;
outputs go to --out-dir outside the private root.
Stages: fused = YOLODetector.detect (YOLO+template review fused inside;
raw-YOLO/template stages are not separately exposed by the detector API,
reported as not separable). --no-recognizer runs parser/metrics only.
"""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
import time
from collections import Counter
from pathlib import Path

RANKS = "3456789TJQKA2sb"
RANK_MAP = {"10": "T", "SJ": "s", "BJ": "b"}


def parse_cards(text):
    if text in ("-", "", None):
        return []
    return list(text)


def parse_labels(path):
    rows = []
    for line in Path(path).read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        img, hand, left, right = line.split()
        rows.append(dict(image=img, hand=parse_cards(hand),
                         left=parse_cards(left), right=parse_cards(right)))
    return rows


def parse_count_labels(path):
    rows = []
    for line in Path(path).read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        img, left, right = line.split()
        rows.append(dict(image=img, left=int(left), right=int(right)))
    return rows


def parse_counts_validation(path):
    rows = []
    for line in Path(path).read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        img, left, right, hist_left, hist_right = line.split()
        conv = lambda v: None if v in ("-", "None") else int(v)  # noqa: E731
        rows.append(dict(image=img, left=conv(left), right=conv(right),
                         hist_left=conv(hist_left), hist_right=conv(hist_right)))
    return rows


def parse_frames_csv(path):
    with open(path, encoding="utf8", newline="") as fh:
        return list(csv.DictReader(fh))


def multiset_prf(expected, actual):
    exp, act = Counter(expected), Counter(actual)
    tp = sum((exp & act).values())
    fp = sum(act.values()) - tp
    fn = sum(exp.values()) - tp
    return tp, fp, fn


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=round(p, 4),
                recall=round(r, 4), f1=round(f1, 4))


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dedup_by_hash(root, images):
    seen, kept, dup = {}, [], []
    for img in images:
        path = root / img
        digest = sha256_file(path) if path.is_file() else f"missing:{img}"
        if digest in seen:
            dup.append((img, seen[digest]))
        else:
            seen[digest] = img
            kept.append(img)
    return kept, dup


def to_label_ranks(cards):
    return [RANK_MAP.get(c.rank, c.rank) for c in cards]


def percentile(values, q):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/stage8/replay"))
    ap.add_argument("--no-recognizer", action="store_true")
    args = ap.parse_args()
    root, out = args.private_root, args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    labels = parse_labels(root / "logs/accuracy_review/labels.txt")
    counts = parse_count_labels(root / "logs/strategy_review/count_labels.txt")
    validation = parse_counts_validation(
        root / "logs/strategy_review/counts_validation.txt")
    frames = parse_frames_csv(root / "logs/accuracy_review/frames.csv")
    calib_images = [r["image"] for r in labels]
    extra_images = [r["image"] for r in validation]
    all_kept, all_dup = dedup_by_hash(root, calib_images + extra_images)
    calib_hashes = {sha256_file(root / i) for i in calib_images
                    if (root / i).is_file()}
    extra_kept, _ = dedup_by_hash(
        root, [i for i in extra_images
               if not (root / i).is_file()
               or sha256_file(root / i) not in calib_hashes])
    stats = dict(
        hand_labels=len(labels),
        hand_cards=sum(len(r["hand"]) for r in labels),
        small_jokers=sum(r["hand"].count("s") for r in labels),
        big_jokers=sum(r["hand"].count("b") for r in labels),
        play_regions=2 * len(labels),
        nonempty_regions=sum(1 for r in labels for k in ("left", "right") if r[k]),
        empty_regions=sum(1 for r in labels for k in ("left", "right") if not r[k]),
        distinct_paths=len(set(calib_images + extra_images)),
        dedup_images=len(all_kept), duplicates=all_dup,
        extra_dedup=len(extra_kept),
        valid_positive_counts=sum(1 for r in validation for k in ("left", "right")
                                  if r[k] and r[k] > 0),
        nonpositive_positions=sum(1 for r in validation for k in ("left", "right")
                                  if not r[k]),
        frames_records=len(frames),
        frames_distinct_images=len({r["frame"] for r in frames}),
        note="calibration and extra sets share game sources; not a fully "
             "independent test set",
    )
    per_frame, errors, timings = [], [], []
    recognizer = None
    if not args.no_recognizer:
        from utils.config_loader import load_config
        from vision.detector_yolo import YOLODetector
        cfg = load_config("config")
        recognizer = YOLODetector(cfg.regions, cfg.strategy["vision"])
    agg = Counter()
    if recognizer is not None:
        import cv2
        warm = root / calib_images[0]
        if warm.is_file():
            t0 = time.perf_counter()
            recognizer.detect(cv2.imread(str(warm)))
            stats["warmup_s"] = round(time.perf_counter() - t0, 3)
        count_map = {r["image"]: r for r in counts}
        for row in labels:
            path = root / row["image"]
            if not path.is_file():
                errors.append(dict(image=row["image"], category="missing_file"))
                continue
            t0 = time.perf_counter()
            det = recognizer.detect(cv2.imread(str(path)))
            timings.append(time.perf_counter() - t0)
            actual = dict(hand=to_label_ranks(det.my_hand),
                          left=to_label_ranks(det.left_played),
                          right=to_label_ranks(det.right_played))
            rec = dict(image=row["image"], expected=row, actual=actual,
                       left_count=det.left_count, right_count=det.right_count)
            per_frame.append(rec)
            for field in ("hand", "left", "right"):
                tp, fp, fn = multiset_prf(row[field], actual[field])
                agg[field + "_tp"] += tp
                agg[field + "_fp"] += fp
                agg[field + "_fn"] += fn
                if Counter(row[field]) != Counter(actual[field]):
                    errors.append(dict(image=row["image"], category=field,
                                       expected="".join(row[field]),
                                       actual="".join(actual[field])))
            for joker in ("s", "b"):
                agg[f"joker_{joker}_expected"] += row["hand"].count(joker)
                agg[f"joker_{joker}_correct"] += min(
                    row["hand"].count(joker), actual["hand"].count(joker))
            for field in ("left", "right"):
                if row[field]:
                    agg["nonempty_total"] += 1
                    agg["nonempty_exact"] += Counter(row[field]) == Counter(actual[field])
            for exp_c, act_c in zip(sorted(row["hand"]), sorted(actual["hand"])):
                if exp_c != act_c:
                    agg[f"confusion_{exp_c}->{act_c}"] += 1
            agg["hand_exact_multiset"] += Counter(row["hand"]) == Counter(actual["hand"])
            agg["hand_exact_order"] += row["hand"] == actual["hand"]
            for side in ("left", "right"):
                if not row[side] and actual[side]:
                    agg["empty_region_false_positive"] += 1
                exp_count = count_map.get(row["image"], {}).get(side)
                if exp_count is not None:
                    agg["count_total"] += 1
                    agg["count_correct"] += getattr(det, side + "_count") == exp_count
    extra_agg = Counter()
    if recognizer is not None:
        import cv2
        seen_hashes = set(calib_hashes)
        for row in validation:
            path = root / row["image"]
            if path.is_file():
                digest = sha256_file(path)
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
            if not path.is_file():
                continue
            det = recognizer.detect(cv2.imread(str(path)))
            for side in ("left", "right"):
                exp, act = row[side], getattr(det, side + "_count")
                if exp and exp > 0:
                    extra_agg["valid_positive_total"] += 1
                    extra_agg["valid_positive_correct"] += act == exp
                    extra_agg["missed"] += act is None
                elif exp == 0:
                    extra_agg["zero_total"] += 1
                    extra_agg["zero_returned_none"] += act is None
                    extra_agg["zero_correct"] += act == 0
                else:
                    extra_agg["no_digit_total"] += 1
                    extra_agg["no_digit_false_positive"] += act is not None
            if row["left"] and row["right"]:
                extra_agg["both_total"] += 1
                extra_agg["both_correct"] += (
                    det.left_count == row["left"] and det.right_count == row["right"])
    metrics = {f: prf(agg[f + "_tp"], agg[f + "_fp"], agg[f + "_fn"])
               for f in ("hand", "left", "right")} if per_frame else {}
    report = dict(
        stats=stats, metrics=metrics,
        hand_exact_multiset=agg["hand_exact_multiset"],
        hand_exact_order=agg["hand_exact_order"],
        empty_region_false_positive=agg["empty_region_false_positive"],
        count_accuracy=(agg["count_correct"] / agg["count_total"]
                        if agg["count_total"] else None),
        timing_s=dict(mean=sum(timings) / len(timings) if timings else None,
                      p50=percentile(timings, 0.5), p95=percentile(timings, 0.95),
                      p99=percentile(timings, 0.99),
                      max=max(timings) if timings else None),
        extra_validation=dict(extra_agg),
        jokers={j: dict(expected=agg[f"joker_{j}_expected"],
                        correct=agg[f"joker_{j}_correct"]) for j in ("s", "b")},
        nonempty_region=dict(total=agg["nonempty_total"],
                             exact=agg["nonempty_exact"]),
        confusion={k[10:]: v for k, v in agg.items()
                   if k.startswith("confusion_")},
        provenance=dict(
            model_sha256={str(m): sha256_file(m) for m in
                          [Path("models/yolo_cards_15.pt")] if m.is_file()},
            git_commit=subprocess.run(["git", "rev-parse", "HEAD"],
                                      capture_output=True, text=True).stdout.strip(),
            python=platform.python_version(), platform=platform.platform()),
        stages="fused YOLODetector only; raw YOLO and template review are "
               "not separately exposed by the detector API",
        not_evaluable=["bottom cards", "landlord seat mapping",
                       "active pass events (empty region != pass)",
                       "state sync", "model call rate", "click execution",
                       "hosting rate"],
    )
    (out / "replay_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str))
    with open(out / "replay_per_frame.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "expected_hand", "actual_hand", "expected_left",
                    "actual_left", "expected_right", "actual_right"])
        for rec in per_frame:
            w.writerow([rec["image"], "".join(rec["expected"]["hand"]),
                        "".join(rec["actual"]["hand"]),
                        "".join(rec["expected"]["left"]) or "-",
                        "".join(rec["actual"]["left"]) or "-",
                        "".join(rec["expected"]["right"]) or "-",
                        "".join(rec["actual"]["right"]) or "-"])
    with open(out / "replay_errors.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "category", "expected", "actual"])
        w.writeheader()
        w.writerows(errors)
    (out / "replay_report.md").write_text(
        "# History replay report\n\n```json\n"
        + json.dumps(report, ensure_ascii=False, indent=2, default=str)
        + "\n```\n", encoding="utf8")
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
