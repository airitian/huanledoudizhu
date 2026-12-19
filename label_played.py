#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""出牌区自动标注 —— 用 15 类权重给出牌带裁剪图打伪标签, 供人工核对。

背景: 现有 194 张训练图全是手牌带 (480,600,2260,900, 1780x300), 没有一张出牌区。
出牌带 (660,235,1740,460, 1080x225) 的牌角尺度与手牌带不同, 模型在出牌区
检出率只有 82%、类别错 8%, 必须补真实出牌区样本重训。

流程:
  collect_played.py  -> dataset/played_raw/played_*.png (整帧截图)
  label_played.py    -> dataset/yolo15_played/images|labels (出牌带裁剪 + 伪标签)
                        dataset/yolo15_played/review/*.jpg     (人工核对拼图)
  merge_played.py    -> dataset/yolo15_mix (手牌带 + 出牌带, 统一 15 类)
  train_yolo.py --data dataset/yolo15_mix --rect ...

伪标签口径:
  * conf 下限 0.15 (比运行时 0.25 低, 宁可多检后人工删, 也不漏);
  * 类无关 NMS (牌角重叠时只留一个, 不管类别);
  * 低置信 (<0.45) 的框在核对图上用红色标出, 优先人工看。

用法:
  python label_played.py
  python label_played.py --src "dataset/played_raw/played_*.png" --conf 0.15
"""
import argparse
import glob
import os

import cv2
from ultralytics import YOLO

CLASSES15 = ('3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A', '2', 'SJ', 'BJ')
BAND = (660, 235, 1740, 460)
OUT = "dataset/yolo15_played"


def main(src, conf, weights, low_conf):
    imgs = sorted(glob.glob(src))
    if not imgs:
        raise SystemExit(f"没有匹配到截图: {src}")
    os.makedirs(f"{OUT}/images", exist_ok=True)
    os.makedirs(f"{OUT}/labels", exist_ok=True)
    os.makedirs(f"{OUT}/review", exist_ok=True)

    model = YOLO(weights)
    x1, y1, x2, y2 = BAND
    bw, bh = x2 - x1, y2 - y1
    total = 0
    low = 0
    for p in imgs:
        img = cv2.imread(p)
        if img is None:
            print(f"[跳过] 读不出 {p}")
            continue
        crop = img[y1:y2, x1:x2]
        r = model.predict(crop, conf=conf, imgsz=1280, iou=0.5,
                          agnostic_nms=True, verbose=False)[0]

        stem = os.path.splitext(os.path.basename(p))[0]
        cv2.imwrite(f"{OUT}/images/{stem}.png", crop)

        lines = []
        vis = crop.copy()
        n_low = 0
        for b in r.boxes:
            cx, cy, w, h = b.xywhn[0].tolist()
            c = int(b.cls[0])
            cf = float(b.conf[0])
            lines.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            total += 1
            px, py = int(cx * bw), int(cy * bh)
            hw, hh = int(w * bw / 2), int(h * bh / 2)
            color = (0, 0, 255) if cf < low_conf else (0, 200, 0)
            if cf < low_conf:
                n_low += 1
            cv2.rectangle(vis, (px - hw, py - hh), (px + hw, py + hh), color, 2)
            cv2.putText(vis, f"{CLASSES15[c]} {cf:.2f}", (px - hw, max(18, py - hh - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        low += n_low

        with open(f"{OUT}/labels/{stem}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        cv2.imwrite(f"{OUT}/review/{stem}.jpg", vis)
        print(f"  {stem}: {len(lines)} 张 (低置信 {n_low})", flush=True)

    print(f"\n完成: {len(imgs)} 张图, {total} 个框, 其中 {low} 个低置信需优先核对")
    print(f"核对图: {OUT}/review/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dataset/played_raw/played_*.png")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--weights", default="models/yolo_cards_15.pt")
    ap.add_argument("--low-conf", type=float, default=0.45)
    args = ap.parse_args()
    main(args.src, args.conf, args.weights, args.low_conf)
