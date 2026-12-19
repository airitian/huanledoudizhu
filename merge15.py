#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合并 15 类训练集: 人工标注 60 张(28 类转 15 类) + 新采 134 张(模板+kNN 标注)。

用法:
  python merge15.py --new dataset/yolo_rel15 --out dataset/yolo15
  python merge15.py --new dataset/yolo_rel15 --out dataset/yolo15 --exclude hand_003,hand_007

说明:
  - 第一轮 dataset/yolo_dataset 是人工标注的 60 张, 28 类(红黑)合并成 15 类点数;
  - 第二轮是模板定位 + kNN 分类的自动标注, 追加进来;
  - 划分 train/val: 随机抽 val_ratio 比例的图做验证集, 两轮数据都参与抽样;
  - --exclude 用于剔除人工核对时发现标错的图。
"""
import argparse
import collections
import glob
import os
import random
import shutil

import cv2
import yaml

OLD = "dataset/yolo_dataset"
OLD_YAML = f"{OLD}/data.yaml"
CLASSES15 = ('3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A', '2', 'SJ', 'BJ')
CLS_IDX = {c: i for i, c in enumerate(CLASSES15)}


def to15(name):
    return name if name in ('SJ', 'BJ') else name.split('_')[0]


def convert_old_label(src, dst, names28):
    n = 0
    with open(dst, 'w', encoding='utf-8') as f:
        for line in open(src, encoding='utf-8'):
            a = line.split()
            if len(a) != 5:
                continue
            k = to15(names28[int(a[0])])
            f.write(f"{CLS_IDX[k]} {' '.join(a[1:])}\n")
            n += 1
    return n


def crop_and_remap(img_path, label_lines, crop):
    """把手牌带裁出来并把归一化标注换算到裁剪后的坐标系。

    crop = (x1, y1, x2, y2)。整张截图 2400x1080 里只有 y 600~900 这一条是手牌,
    裁出来训练可以: (1) 同样的 imgsz 下牌角分辨率更高; (2) 配合 rect 训练快 5 倍以上。
    """
    x1, y1, x2, y2 = crop
    img = cv2.imread(img_path)
    H, W = img.shape[:2]
    sub = img[y1:y2, x1:x2]
    ch, cw = sub.shape[:2]
    out = []
    for a in label_lines:
        cx, cy, bw, bh = [float(v) for v in a[1:]]
        px, py = cx * W, cy * H
        ncx = (px - x1) / cw
        ncy = (py - y1) / ch
        nbw = bw * W / cw
        nbh = bh * H / ch
        if not (0 <= ncx <= 1 and 0 <= ncy <= 1):
            continue
        out.append([a[0]] + [f'{v:.6f}' for v in (ncx, ncy, nbw, nbh)])
    return sub, out


def main(new, out, exclude, val_ratio, seed, crop=None):
    excl = set(x for x in (exclude or '').split(',') if x)
    for d in ('images/train', 'labels/train', 'images/val', 'labels/val'):
        os.makedirs(os.path.join(out, d), exist_ok=True)

    names28 = yaml.safe_load(open(OLD_YAML, encoding='utf-8'))['names']
    items = []          # (img_path, label_path, prefix, is_old)

    for p in sorted(glob.glob(f'{OLD}/images/train/*.png')):
        name = os.path.basename(p)[:-4]
        lb = f'{OLD}/labels/train/{name}.txt'
        if os.path.exists(lb):
            items.append((p, lb, 'r1_', True))

    for p in sorted(glob.glob(f'{new}/images/*.png')):
        name = os.path.basename(p)[:-4]
        lb = f'{new}/labels/{name}.txt'
        if name in excl or not os.path.exists(lb) or os.path.getsize(lb) == 0:
            continue
        items.append((p, lb, 'r2_', False))

    rng = random.Random(seed)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    n_val = max(1, int(len(items) * val_ratio))
    val_idx = set(idx[:n_val])

    cnt = collections.Counter()
    n_old = n_new = 0
    for i, (ip, lb, prefix, is_old) in enumerate(items):
        split = 'val' if i in val_idx else 'train'
        base = prefix + os.path.basename(ip)
        dst = f'{out}/labels/{split}/{base[:-4]}.txt'

        lines = []
        for line in open(lb, encoding='utf-8'):
            a = line.split()
            if len(a) != 5:
                continue
            if is_old:
                k = to15(names28[int(a[0])])
                lines.append([str(CLS_IDX[k])] + a[1:])
            else:
                lines.append(a)

        if crop:
            sub, lines = crop_and_remap(ip, lines, crop)
            cv2.imwrite(f'{out}/images/{split}/{base}', sub)
        else:
            shutil.copy(ip, f'{out}/images/{split}/{base}')

        with open(dst, 'w', encoding='utf-8') as f:
            for a in lines:
                f.write(' '.join(a) + '\n')
        if is_old:
            n_old += 1
        else:
            n_new += 1
        for a in lines:
            cnt[int(a[0])] += 1

    data = {
        'path': os.path.abspath(out),
        'train': 'images/train',
        'val': 'images/val',
        'names': {i: c for i, c in enumerate(CLASSES15)},
    }
    with open(f'{out}/data.yaml', 'w', encoding='utf-8') as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

    print(f'第一轮 {n_old} 张 + 第二轮 {n_new} 张 = 共 {len(items)} 张 '
          f'(train {len(items)-n_val} / val {n_val})')
    print(f'标注总数 {sum(cnt.values())}\n')
    print('各类实例数(升序):')
    for i in sorted(cnt, key=lambda k: cnt[k]):
        print(f'  {CLASSES15[i]:<4} {cnt[i]}')
    missing = [CLASSES15[i] for i in range(len(CLASSES15)) if cnt[i] == 0]
    if missing:
        print(f'\n[!] 完全没有样本的类别: {", ".join(missing)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--new', default='dataset/yolo_rel15')
    ap.add_argument('--out', default='dataset/yolo15')
    ap.add_argument('--exclude', default='')
    ap.add_argument('--val-ratio', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--crop', default='', help='x1,y1,x2,y2 裁剪手牌带, 例如 480,600,2260,900')
    a = ap.parse_args()
    crop = tuple(int(v) for v in a.crop.split(',')) if a.crop else None
    main(a.new, a.out, a.exclude, a.val_ratio, a.seed, crop)
