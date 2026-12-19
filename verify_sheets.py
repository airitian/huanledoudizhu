#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成人工核对用的拼图: 每张图一条手牌带, 框上只标序号, 便于肉眼读牌。

用法:
  python verify_sheets.py --rel dataset/yolo_rel15 --out /tmp/sheets --per 6 --limit 30
"""
import argparse
import glob
import os

import cv2
import numpy as np

CLASSES15 = ('3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A', '2', 'SJ', 'BJ')
Y1, Y2 = 620, 880
X1, X2 = 480, 2260


def main(rel, out, per, limit, start):
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(f'{rel}/labels/*.txt'))[start:start + limit]
    strips = []
    for lp in files:
        name = os.path.basename(lp)[:-4]
        img = cv2.imread(f'{rel}/images/{name}.png')
        H, W = img.shape[:2]
        strip = img[Y1:Y2, X1:X2].copy()
        for i, line in enumerate(open(lp, encoding='utf-8')):
            a = line.split()
            if len(a) != 5:
                continue
            cx, cy, bw, bh = [float(v) for v in a[1:]]
            x1 = int((cx - bw / 2) * W) - X1
            y1 = int((cy - bh / 2) * H) - Y1
            x2 = int((cx + bw / 2) * W) - X1
            y2 = int((cy + bh / 2) * H) - Y1
            cv2.rectangle(strip, (x1, y1), (x2, y2), (0, 200, 0), 1)
            cv2.putText(strip, str(i), (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        cv2.putText(strip, name, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        strips.append(strip)

    for s in range(0, len(strips), per):
        chunk = strips[s:s + per]
        sep = np.full((6, chunk[0].shape[1], 3), 255, dtype=np.uint8)
        rows = []
        for st in chunk:
            rows += [st, sep]
        sheet = np.vstack(rows[:-1])
        p = f'{out}/sheet_{start + s // per:02d}.png'
        cv2.imwrite(p, sheet)
        print(p, [os.path.basename(f)[:-4] for f in files[s:s + per]])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--rel', default='dataset/yolo_rel15')
    ap.add_argument('--out', default='/tmp/sheets')
    ap.add_argument('--per', type=int, default=6)
    ap.add_argument('--limit', type=int, default=30)
    ap.add_argument('--start', type=int, default=0)
    a = ap.parse_args()
    main(a.rel, a.out, a.per, a.limit, a.start)
