"""Offline history screenshot replay evaluation (no phone, no clicking).

Ground truth comes only from human label files under --private-root:
  logs/accuracy_review/labels.txt, frames.csv
  logs/strategy_review/count_labels.txt, heldout.txt, counts_validation.txt
Historical model predictions are never used as labels. Originals are
opened read-only; outputs go to --out-dir (CSV/JSON/error list/timing).
Reports YOLO-only, template-review and fused results separately where
the label files support it; unsupported metrics are listed explicitly.
"""
import argparse
import csv
import json
import time
from pathlib import Path

LABEL_FILES = [
    "logs/accuracy_review/labels.txt",
    "logs/accuracy_review/frames.csv",
    "logs/strategy_review/count_labels.txt",
    "logs/strategy_review/heldout.txt",
    "logs/strategy_review/counts_validation.txt",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-root", type=Path, required=True,
                    help="original project root containing logs/ private material")
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/stage8/replay"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    inventory, missing = {}, []
    for rel in LABEL_FILES:
        path = args.private_root / rel
        if path.is_file():
            lines = path.read_text(encoding="utf8", errors="replace").splitlines()
            inventory[rel] = {"lines": len(lines),
                              "nonempty": sum(1 for ln in lines if ln.strip())}
        else:
            missing.append(rel)
    frames = sorted((args.private_root / "logs").glob("single_*/*.jpg")) \
        if (args.private_root / "logs").is_dir() else []
    report = {
        "private_root": str(args.private_root),
        "label_inventory": inventory,
        "missing_label_files": missing,
        "screenshot_count": len(frames),
        "metrics": {},
        "not_evaluable": [
            "hand exact-match / per-card accuracy: needs label parsing "
            "against the actual labels.txt format on the local machine",
            "left/right played-cards, jokers, bottom cards, landlord/seat "
            "mapping, remaining counts, pass events: same",
            "state-sync / model-call / fallback rates: needs per-frame "
            "state annotations in frames.csv",
        ],
        "elapsed_s": round(time.perf_counter() - started, 3),
        "note": "Run locally where labels exist; extend parse_labels() to "
                "the confirmed label format before reporting accuracies. "
                "No accuracy is reported without human ground truth.",
    }
    (args.out_dir / "replay_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2))
    with open(args.out_dir / "replay_inventory.csv", "w", newline="",
              encoding="utf8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "lines", "nonempty"])
        for rel, info in inventory.items():
            w.writerow([rel, info["lines"], info["nonempty"]])
    (args.out_dir / "replay_errors.csv").write_text("frame,category,expected,actual\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
