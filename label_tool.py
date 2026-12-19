#!/usr/bin/env python3
"""
半自动 YOLO 标注工作台 —— 程序自动定位角标框 + 自动判红黑，人工只需填点数。

流程:
  1) prepare : 对 dataset/yolo_raw/ 每张截图，自动检测17张牌的角标框，
               自动判红黑，生成带序号的核对图 + 一个 labels_input.txt（每行一张图的点数序列占位）
  2) 人工编辑 dataset/yolo_labels.txt：按提示填每张图的点数（如 "2 A A K Q 9 7 7 7 5 5 5 3 3 BJ"）
  3) build   : 读回点数序列 + 自动红黑，生成标准 YOLO 格式数据集到 dataset/yolo_dataset/

用法:
  python label_tool.py prepare
  # 人工填 dataset/yolo_labels.txt
  python label_tool.py build
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

RAW = "dataset/yolo_raw"
WORK = "dataset/yolo_work"
LABELS_TXT = "dataset/yolo_labels.txt"
DS = "dataset/yolo_dataset"

# 28类顺序
CLASSES = ('3_red','3_black','4_red','4_black','5_red','5_black','6_red','6_black',
           '7_red','7_black','8_red','8_black','9_red','9_black','10_red','10_black',
           'J_red','J_black','Q_red','Q_black','K_red','K_black','A_red','A_black',
           '2_red','2_black','SJ','BJ')
CLS_IDX = {c: i for i, c in enumerate(CLASSES)}


def detect_boxes(img):
    """检测手牌角标框，返回 [(x1,y1,x2,y2,is_red), ...]，按x排序。"""
    roi = img[690:980, 528:2200]
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    sx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    v = np.abs(sx).mean(axis=0)
    v = np.convolve(v, np.ones(9)/9, mode='same')
    peaks = []
    for i in range(10, len(v)-10):
        if v[i] > v[i-8] and v[i] > v[i+8] and v[i] > np.percentile(v, 72):
            if not peaks or i - peaks[-1] > 40:
                peaks.append(i)
            elif v[i] > v[peaks[-1]]:
                peaks[-1] = i
    # 不过滤峰：双王局前两张是窄牌(间距~57)，普通牌85，都可能。
    # 末端偶发误检峰(空白区)交给人工核对时删除，宁多勿漏。
    # 只去掉彼此太近(<35px,同一张牌内部花纹)的重复峰
    dedup = []
    for p in peaks:
        if not dedup or p - dedup[-1] >= 35:
            dedup.append(p)
    peaks = dedup
    boxes = []
    for e in peaks:
        ex = 528 + e
        x1, y1, x2, y2 = ex+8, 682, ex+60, 834
        if x2 > img.shape[1] or x1 < 0:
            continue
        patch = img[y1:y2, x1:x2]
        red = ((patch[:,:,2].astype(int) > patch[:,:,1].astype(int)+25) & (patch[:,:,2] > 90)).sum()
        dark = ((patch[:,:,0] < 120) & (patch[:,:,1] < 120) & (patch[:,:,2] < 120)).sum()
        boxes.append((x1, y1, x2, y2, red > dark))
    return boxes


def prepare():
    os.makedirs(WORK, exist_ok=True)
    imgs = sorted([f for f in os.listdir(RAW) if f.endswith('.png')])
    if not imgs:
        print(f"{RAW}/ 里没有截图，请先跑 collect_dataset.py")
        return
    lines = ["# 每张图一行: 文件名 | 点数序列(从左到右,空格分隔)",
             "# 点数用: 3-10 J Q K A 2 SJ(小王) BJ(大王)",
             "# 红黑程序自动判，你只填点数。例: hand_000.png | 2 A A K Q 9 7 7 BJ"]
    for fn in imgs:
        img = cv2.imread(os.path.join(RAW, fn))
        boxes = detect_boxes(img)
        # 画核对图
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        d = ImageDraw.Draw(im)
        for i, (x1,y1,x2,y2,is_red) in enumerate(boxes):
            col = (255, 60, 60) if is_red else (60, 60, 255)
            d.rectangle([x1,y1,x2,y2], outline=col, width=3)
            d.text((x1, y1-25), str(i+1), fill=(255,255,0))
        im.crop((500, 640, 2220, 990)).save(os.path.join(WORK, "check_" + fn))
        lines.append(f"{fn} | " + " ".join(["?"] * len(boxes)))
    with open(LABELS_TXT, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"prepare 完成：{len(imgs)} 张核对图 -> {WORK}/")
    print(f"请编辑 {LABELS_TXT}，把每张图的 ? 换成实际点数")


def parse_ranks(ranks):
    out = []
    for r in ranks:
        r = r.strip().upper()
        if r == 'BJ' or r == 'JOKER_BIG':
            out.append(('BJ', None))
        elif r == 'SJ' or r == 'JOKER_SMALL':
            out.append(('SJ', None))
        else:
            out.append((r, None))  # 颜色稍后从自动判定填
    return out


def build():
    if not os.path.exists(LABELS_TXT):
        print(f"找不到 {LABELS_TXT}，请先 prepare 并填写")
        return
    os.makedirs(os.path.join(DS, 'images', 'train'), exist_ok=True)
    os.makedirs(os.path.join(DS, 'labels', 'train'), exist_ok=True)
    entries = []
    for line in open(LABELS_TXT, encoding='utf-8'):
        line = line.strip()
        if not line or line.startswith('#') or '|' not in line:
            continue
        fn, rankstr = [x.strip() for x in line.split('|', 1)]
        ranks = rankstr.split()
        img = cv2.imread(os.path.join(RAW, fn))
        if img is None:
            print(f"跳过(找不到图): {fn}")
            continue
        boxes = detect_boxes(img)
        if len(ranks) != len(boxes):
            print(f"跳过(点数{len(ranks)}≠框数{len(boxes)}): {fn}")
            continue
        h, w = img.shape[:2]
        label_lines = []
        for (x1,y1,x2,y2,is_red), r in zip(boxes, ranks):
            r = r.upper()
            if r in ('-', '?', ''):
                continue  # 误检/未确认框，不进训练集
            if r in ('BJ', 'SJ'):
                cls = r
            else:
                cls = f"{r}_{'red' if is_red else 'black'}"
            if cls not in CLS_IDX:
                print(f"  警告: 未知类别 {cls} (图{fn})")
                continue
            # YOLO格式: class xc yc w h (归一化)
            xc, yc = (x1+x2)/2/w, (y1+y2)/2/h
            bw, bh = (x2-x1)/w, (y2-y1)/h
            label_lines.append(f"{CLS_IDX[cls]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        # 存图和标注
        stem = os.path.splitext(fn)[0]
        cv2.imwrite(os.path.join(DS, 'images', 'train', fn), img)
        with open(os.path.join(DS, 'labels', 'train', stem + '.txt'), 'w') as f:
            f.write("\n".join(label_lines) + "\n")
        entries.append(fn)
    # data.yaml
    with open(os.path.join(DS, 'data.yaml'), 'w', encoding='utf-8') as f:
        f.write(f"path: {os.path.abspath(DS)}\ntrain: images/train\nval: images/train\n\n")
        f.write(f"nc: {len(CLASSES)}\nnames:\n")
        for c in CLASSES:
            f.write(f"  - {c}\n")
    print(f"build 完成：{len(entries)} 张图 -> {DS}/")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
    elif sys.argv[1] == 'prepare':
        prepare()
    elif sys.argv[1] == 'build':
        build()
    else:
        print(__doc__)
