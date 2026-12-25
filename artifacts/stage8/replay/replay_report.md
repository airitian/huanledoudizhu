# History replay report

```json
{
  "stats": {
    "hand_labels": 60,
    "hand_cards": 834,
    "small_jokers": 35,
    "big_jokers": 15,
    "play_regions": 120,
    "nonempty_regions": 68,
    "empty_regions": 52,
    "distinct_paths": 120,
    "dedup_images": 118,
    "duplicates": [
      [
        "logs/single_20261220_134710/f053.jpg",
        "logs/single_20261220_134710/before06.jpg"
      ],
      [
        "logs/single_20261220_144244/f082.jpg",
        "logs/single_20261220_144244/before06.jpg"
      ]
    ],
    "extra_dedup": 58,
    "valid_positive_counts": 108,
    "nonpositive_positions": 12,
    "frames_records": 120,
    "frames_distinct_images": 60,
    "note": "calibration and extra sets share game sources; not a fully independent test set",
    "warmup_s": 9.134
  },
  "metrics": {
    "hand": {
      "tp": 831,
      "fp": 0,
      "fn": 3,
      "precision": 1.0,
      "recall": 0.9964,
      "f1": 0.9982
    },
    "left": {
      "tp": 91,
      "fp": 0,
      "fn": 0,
      "precision": 1.0,
      "recall": 1.0,
      "f1": 1.0
    },
    "right": {
      "tp": 98,
      "fp": 0,
      "fn": 0,
      "precision": 1.0,
      "recall": 1.0,
      "f1": 1.0
    }
  },
  "hand_exact_multiset": 59,
  "hand_exact_order": 59,
  "empty_region_false_positive": 0,
  "count_accuracy": 1.0,
  "timing_s": {
    "mean": 2.2323087270333266,
    "p50": 2.187253036000129,
    "p95": 2.7868093940001017,
    "p99": 3.1502658899999005,
    "max": 3.1502658899999005
  },
  "extra_validation": {
    "valid_positive_total": 104,
    "valid_positive_correct": 104,
    "missed": 0,
    "both_total": 51,
    "both_correct": 51,
    "no_digit_total": 10,
    "no_digit_false_positive": 0,
    "zero_total": 2,
    "zero_returned_none": 2,
    "zero_correct": 0
  },
  "jokers": {
    "s": {
      "expected": 35,
      "correct": 34
    },
    "b": {
      "expected": 15,
      "correct": 15
    }
  },
  "nonempty_region": {
    "total": 68,
    "exact": 68
  },
  "confusion": {
    "2->7": 2,
    "7->9": 2,
    "9->K": 2,
    "K->Q": 2,
    "Q->b": 1
  },
  "provenance": {
    "model_sha256": {
      "models/yolo_cards_15.pt": "edec43b6f7b473250b9e5e49e1d8ac8976c18ad0274890a92ad95a204652eafd"
    },
    "git_commit": "4809c1393c86861189b2d0b8caaecfdc25c56f4b",
    "python": "3.12.3",
    "platform": "Linux-7.0.0-58-generic-x86_64-with-glibc2.39"
  },
  "stages": "fused YOLODetector only; raw YOLO and template review are not separately exposed by the detector API",
  "not_evaluable": [
    "bottom cards",
    "landlord seat mapping",
    "active pass events (empty region != pass)",
    "state sync",
    "model call rate",
    "click execution",
    "hosting rate"
  ]
}
```
