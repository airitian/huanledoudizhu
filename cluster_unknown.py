#!/usr/bin/env python3
"""
把"认不出的框"自动聚成堆 —— 同类牌的角标像素几乎完全一样，会自然归到一簇。

流程:
  1) python auto_label.py            # 先生成 yolo_labels.txt (? = 待确认)
  2) python cluster_unknown.py       # 把所有 ? 框聚类, 输出簇拼图 + 待命名清单
  3) 人工看 dataset/yolo_review/clusters_XX.png, 填 dataset/cluster_names.txt
  4) python apply_clusters.py        # 把簇名回填到 yolo_labels.txt
  5) python label_tool.py build      # 生成 YOLO 数据集
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, '.')
from label_tool import detect_boxes, RAW, LABELS_TXT
from auto_label import vec

REVIEW = "dataset/yolo_review"
NAMES = "dataset/cluster_names.txt"
SIM = 0.93           # 同类角标相关系数阈值


def main():
    os.makedirs(REVIEW, exist_ok=True)
    items = []       # (fn, idx, patch, is_red)
    for line in open(LABELS_TXT, encoding='utf-8'):
        line = line.strip()
        if not line or line.startswith('#') or '|' not in line:
            continue
        fn, seq = [x.strip() for x in line.split('|', 1)]
        img = cv2.imread(os.path.join(RAW, fn))
        if img is None:
            continue
        boxes = detect_boxes(img)
        ranks = seq.split()
        for i, ((x1, y1, x2, y2, is_red), r) in enumerate(zip(boxes, ranks)):
            if r == '?':
                items.append((fn, i, img[y1:y2, x1:x2], bool(is_red)))
    print(f"待确认框: {len(items)}")
    if not items:
        print("没有待确认框，无需聚类")
        return

    V = np.array([vec(p) for _, _, p, _ in items], dtype=np.float32)
    V -= V.mean(axis=1, keepdims=True)
    V /= (V.std(axis=1, keepdims=True) + 1e-6)
    C = (V @ V.T) / V.shape[1]

    # 贪心聚类：优先选相似伙伴最多的框当簇心
    order = np.argsort(-(C > SIM).sum(axis=1))
    assigned = np.full(len(items), -1, dtype=int)
    clusters = []
    for i in order:
        if assigned[i] >= 0:
            continue
        cid = len(clusters)
        members = np.where((C[i] > SIM) & (assigned < 0))[0]
        for m in members:
            assigned[m] = cid
        clusters.append(list(members))
    print(f"聚成 {len(clusters)} 簇")
    sizes = [len(c) for c in clusters]
    print(f"簇大小: 最大{max(sizes)}, 中位{int(np.median(sizes))}, 单例{sum(1 for s in sizes if s==1)}")

    # 每簇代表图拼图
    PER = 12
    for page in range((len(clusters) + PER - 1) // PER):
        part = list(enumerate(clusters))[page*PER:(page+1)*PER]
        cw, ch = 150, 360
        canvas = Image.new('RGB', (cw*4, ch*((len(part)+3)//4)), 'white')
        d = ImageDraw.Draw(canvas)
        for j, (cid, members) in enumerate(part):
            x, y = (j % 4)*cw, (j // 4)*ch
            _, _, p, is_red = items[members[0]]
            im = Image.fromarray(cv2.cvtColor(cv2.resize(p, (110, 320)), cv2.COLOR_BGR2RGB))
            canvas.paste(im, (x+20, y+32))
            d.text((x+3, y+3), f"簇 {cid}  x{len(members)}", fill=(0, 0, 0))
            d.text((x+3, y+18), f"{'red' if is_red else 'black'}", fill=(200, 0, 0) if is_red else (0, 0, 200))
        out = os.path.join(REVIEW, f"clusters_{page:02d}.png")
        canvas.save(out)
        print(f"  簇拼图 {out}")

    # 待命名清单
    with open(NAMES, 'w', encoding='utf-8') as f:
        f.write("# 簇编号 | 点数(3-10/J/Q/K/A/2/SJ/BJ); - 表示误检框/空白\n")
        for cid, members in enumerate(clusters):
            _, _, _, is_red = items[members[0]]
            f.write(f"{cid} | ?    # x{len(members)} {'red' if is_red else 'black'}\n")
    # 映射文件供 apply_clusters 用
    with open(os.path.join(REVIEW, 'cluster_map.tsv'), 'w', encoding='utf-8') as f:
        for j, (fn, idx, _, is_red) in enumerate(items):
            f.write(f"{fn}\t{idx}\t{assigned[j]}\t{'red' if is_red else 'black'}\n")
    print(f"-> 请填 {NAMES}, 然后跑 apply_clusters.py")


if __name__ == '__main__':
    main()
