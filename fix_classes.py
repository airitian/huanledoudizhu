#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按已保存的标注框重新分类, 修正"标注时框取整与推理框差 1px"造成的类别偏差。

背景: relabel15_v2 分类时用的是检测到的整数框, 写标签时又按归一化坐标反算了一次
取整框, 两者可能差 1px。实测 hand_064 最后一张 3 就是这样被判成 5 的(3:0.899 /
5:0.883, 差 1px 就翻)。这里统一按标签文件里的框重算一遍, 保证标签与框严格对应。

用法:
  python fix_classes.py --rel dataset/yolo_rel15
"""
import argparse
import collections
import glob
import os
import sys

import cv2

sys.path.insert(0, '.')
from relabel15_v2 import (CLASSES15, CLS_IDX, WIN_H, WIN_W, build_bank,
                          build_knn_index, classify_full)


def main(rel):
    knn = build_knn_index(build_bank(full=True))
    changed = 0
    total = 0
    per_cls = collections.Counter()
    for lp in sorted(glob.glob(f'{rel}/labels/*.txt')):
        name = os.path.basename(lp)[:-4]
        ip = f'{rel}/images/{name}.png'
        if not os.path.exists(ip):
            continue
        img = cv2.imread(ip)
        H, W = img.shape[:2]
        out = []
        for line in open(lp, encoding='utf-8'):
            a = line.split()
            if len(a) != 5:
                continue
            total += 1
            cx, cy, bw, bh = [float(v) for v in a[1:]]
            x1 = int((cx - bw / 2) * W)
            y1 = int((cy - bh / 2) * H)
            p = img[y1:y1 + WIN_H, x1:x1 + WIN_W]
            if p.shape[0] != WIN_H or p.shape[1] != WIN_W:
                out.append(line.strip())
                continue
            k, s, _ = classify_full(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), knn)
            if k in ('SJ', 'BJ'):
                red = ((p[:, :, 2].astype(int) > p[:, :, 1].astype(int) + 25) &
                       (p[:, :, 2] > 90)).sum()
                dark = ((p[:, :, 0] < 120) & (p[:, :, 1] < 120) & (p[:, :, 2] < 120)).sum()
                k = 'BJ' if red > dark else 'SJ'
            old = CLASSES15[int(a[0])]
            if k != old:
                changed += 1
                per_cls[(old, k)] += 1
            out.append(f"{CLS_IDX[k]} {a[1]} {a[2]} {a[3]} {a[4]}")
        with open(lp, 'w', encoding='utf-8') as f:
            f.write('\n'.join(out) + ('\n' if out else ''))

    print(f'重算 {total} 个框, 改类别 {changed} 个 ({100*changed/max(1,total):.2f}%)')
    for (a, b), v in per_cls.most_common(20):
        print(f'  {a} -> {b}: {v}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--rel', default='dataset/yolo_rel15')
    main(ap.parse_args().rel)
