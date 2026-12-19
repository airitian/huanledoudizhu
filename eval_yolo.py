#!/usr/bin/env python3
"""用 YOLO 权重在已标注数据集上做逐框对比评估。

用途: 训练中途/训练结束后, 不依赖真机就能看清"28 类角标认得准不准":
按 IoU>=0.5 把预测框与标注框配对, 分别统计
  - 检出率(召回): 标注框被配上的比例
  - 类别正确率:   配上的框里点数+红黑都猜对的比例
并列出错得最多的类别, 便于决定要不要继续加数据/加轮数。

用法:
  python eval_yolo.py                       # 默认评估 models/yolo_cards_28.pt
  python eval_yolo.py --weights runs/detect/runs/detect/cards28/weights/best.pt
"""
import argparse
import glob
import os
from collections import Counter

import numpy as np
from ultralytics import YOLO

DS = "dataset/yolo_dataset"


def load_labels(path):
    """读取一张图的 YOLO 标注 -> [(cls_id, x1, y1, x2, y2)] (像素坐标)。"""
    boxes = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 5:
                continue
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = [float(v) for v in parts[1:]]
            boxes.append((cls_id, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return boxes


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def main(weights, conf, limit):
    model = YOLO(weights)
    names = model.names
    images = sorted(glob.glob(os.path.join(DS, "images", "train", "*.png")))
    if limit:
        images = images[:limit]

    n_gt = n_hit = n_cls_ok = n_pred = 0
    wrong = Counter()
    missed = Counter()
    for img_path in images:
        lbl_path = os.path.join(DS, "labels", "train", os.path.basename(img_path).replace(".png", ".txt"))
        if not os.path.exists(lbl_path):
            continue
        gts_norm = load_labels(lbl_path)
        import cv2
        h, w = cv2.imread(img_path).shape[:2]
        gts = [(c, x1 * w, y1 * h, x2 * w, y2 * h) for c, x1, y1, x2, y2 in gts_norm]

        res = model.predict(img_path, conf=conf, verbose=False)[0]
        preds = []
        for b in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            preds.append((int(b.cls[0].item()), x1, y1, x2, y2))
        n_pred += len(preds)

        used = set()
        for g in gts:
            best_j, best_iou = -1, 0.0
            for j, p in enumerate(preds):
                if j in used:
                    continue
                v = iou(g[1:], p[1:])
                if v > best_iou:
                    best_j, best_iou = j, v
            n_gt += 1
            if best_j >= 0 and best_iou >= 0.5:
                used.add(best_j)
                n_hit += 1
                if preds[best_j][0] == g[0]:
                    n_cls_ok += 1
                else:
                    wrong[f"{names[g[0]]} -> {names[preds[best_j][0]]}"] += 1
            else:
                missed[names[g[0]]] += 1

    print(f"权重: {weights}  置信度阈值: {conf}  图片数: {len(images)}")
    print(f"标注框 {n_gt} 个, 预测框 {n_pred} 个")
    print(f"检出率(召回)   : {n_hit}/{n_gt} = {n_hit / max(1, n_gt):.1%}")
    print(f"类别正确率     : {n_cls_ok}/{n_hit} = {n_cls_ok / max(1, n_hit):.1%}")
    print(f"端到端正确率   : {n_cls_ok}/{n_gt} = {n_cls_ok / max(1, n_gt):.1%}  (位置对且点数红黑都对)")
    if wrong:
        print("最常认错的类别(前8):")
        for k, v in wrong.most_common(8):
            print(f"  {k}: {v}")
    if missed:
        print("最常漏检的类别(前8):")
        for k, v in missed.most_common(8):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/yolo_cards_28.pt")
    ap.add_argument("--conf", type=float, default=0.55)
    ap.add_argument("--limit", type=int, default=0, help="只评估前 N 张, 0=全部")
    args = ap.parse_args()
    main(args.weights, args.conf, args.limit)
