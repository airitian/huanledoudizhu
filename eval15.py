#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""15 类权重评估: 框级检出/类别正确 + 整帧手牌完全正确率。

关键口径: 整帧完全正确 = 这一帧里每张牌都被检出且点数全对, 一张不差。
这是实战里唯一有意义的指标(差一张牌, 出的牌就可能违法)。

评估集:
  --src gold   60 张人工标注(28 类转 15 类), 标签可靠, 作为主指标
  --src silver 134 张自动标注, 本身有 3~5% 错标, 只作参考

推理与运行时一致: 先裁手牌带(480,600,2260,900)再送 YOLO。

用法:
  python eval15.py --weights models/yolo_cards_15.pt --src gold
  python eval15.py --weights models/yolo_cards_15.pt --src silver --conf 0.35
"""
import argparse
import glob
import os
from collections import Counter

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

CLASSES15 = ('3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A', '2', 'SJ', 'BJ')
CROP = (480, 600, 2260, 900)


def to15(name):
    return name if name in ('SJ', 'BJ') else name.split('_')[0]


def load_gt(src):
    """返回 [(图路径, [(cls15, x1, y1, x2, y2), ...])] (整帧像素坐标)。"""
    out = []
    if src == 'gold':
        names28 = yaml.safe_load(open('dataset/yolo_dataset/data.yaml', encoding='utf-8'))['names']
        for ip in sorted(glob.glob('dataset/yolo_dataset/images/train/*.png')):
            lp = ip.replace('images', 'labels').replace('.png', '.txt')
            if not os.path.exists(lp):
                continue
            img = cv2.imread(ip)
            H, W = img.shape[:2]
            boxes = []
            for line in open(lp, encoding='utf-8'):
                a = line.split()
                if len(a) != 5:
                    continue
                cx, cy, bw, bh = [float(v) for v in a[1:]]
                boxes.append((to15(names28[int(a[0])]),
                              (cx - bw / 2) * W, (cy - bh / 2) * H,
                              (cx + bw / 2) * W, (cy + bh / 2) * H))
            out.append((ip, boxes))
    else:
        for ip in sorted(glob.glob('dataset/yolo_rel15/images/*.png')):
            lp = ip.replace('images', 'labels').replace('.png', '.txt')
            if not os.path.exists(lp):
                continue
            img = cv2.imread(ip)
            H, W = img.shape[:2]
            boxes = []
            for line in open(lp, encoding='utf-8'):
                a = line.split()
                if len(a) != 5:
                    continue
                cx, cy, bw, bh = [float(v) for v in a[1:]]
                boxes.append((CLASSES15[int(a[0])],
                              (cx - bw / 2) * W, (cy - bh / 2) * H,
                              (cx + bw / 2) * W, (cy + bh / 2) * H))
            out.append((ip, boxes))
    return out


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main(weights, src, conf, imgsz):
    model = YOLO(weights)
    names = model.names
    data = load_gt(src)
    x1c, y1c, x2c, y2c = CROP

    n_gt = n_hit = n_ok = n_pred = 0
    perfect = 0
    wrong, missed = Counter(), Counter()
    bad_frames = []

    for ip, gts in data:
        img = cv2.imread(ip)
        band = img[y1c:y2c, x1c:x2c]
        res = model.predict(band, conf=conf, imgsz=imgsz, verbose=False)[0]
        preds = []
        for b in res.boxes:
            px1, py1, px2, py2 = [float(v) for v in b.xyxy[0].tolist()]
            preds.append((str(names[int(b.cls[0].item())]),
                          px1 + x1c, py1 + y1c, px2 + x1c, py2 + y1c))
        n_pred += len(preds)

        used = set()
        frame_ok = True
        for g in gts:
            best_j, best_v = -1, 0.0
            for j, p in enumerate(preds):
                if j in used:
                    continue
                v = iou(g[1:], p[1:])
                if v > best_v:
                    best_j, best_v = j, v
            n_gt += 1
            if best_j >= 0 and best_v >= 0.5:
                used.add(best_j)
                n_hit += 1
                if preds[best_j][0] == g[0]:
                    n_ok += 1
                else:
                    frame_ok = False
                    wrong[f'{g[0]} -> {preds[best_j][0]}'] += 1
            else:
                frame_ok = False
                missed[g[0]] += 1
        # 多检出的框也算这帧不完美(实战会多出牌)
        if len(preds) != len(gts):
            frame_ok = False
        if frame_ok:
            perfect += 1
        else:
            bad_frames.append(os.path.basename(ip))

    print(f'权重 {weights}  评估集 {src}  置信度 {conf}  imgsz {imgsz}')
    print(f'图片 {len(data)} 张, 标注框 {n_gt}, 预测框 {n_pred}')
    print(f'框级检出率     : {n_hit}/{n_gt} = {n_hit/max(1,n_gt):.1%}')
    print(f'类别正确率     : {n_ok}/{max(1,n_hit)} = {n_ok/max(1,n_hit):.1%}')
    print(f'端到端(框+类)  : {n_ok}/{n_gt} = {n_ok/max(1,n_gt):.1%}')
    print(f'整帧完全正确   : {perfect}/{len(data)} = {perfect/max(1,len(data)):.1%}')
    if wrong:
        print('最常认错(前8):')
        for k, v in wrong.most_common(8):
            print(f'  {k}: {v}')
    if missed:
        print('最常漏检(前8):')
        for k, v in missed.most_common(8):
            print(f'  {k}: {v}')
    if bad_frames:
        print(f'不完美的帧({len(bad_frames)}): ' + ', '.join(bad_frames[:20]))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='models/yolo_cards_15.pt')
    ap.add_argument('--src', default='gold', choices=['gold', 'silver'])
    ap.add_argument('--conf', type=float, default=0.35)
    ap.add_argument('--imgsz', type=int, default=1280)
    a = ap.parse_args()
    main(a.weights, a.src, a.conf, a.imgsz)
