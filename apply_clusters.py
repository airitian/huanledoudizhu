#!/usr/bin/env python3
"""把人工命名的簇回填到 yolo_labels.txt，然后可直接跑 label_tool.py build。"""
import os
import sys

import cv2

sys.path.insert(0, '.')
from label_tool import LABELS_TXT, detect_boxes, RAW, CLS_IDX

REVIEW = "dataset/yolo_review"
NAMES = "dataset/cluster_names.txt"


def main():
    names = {}
    for line in open(NAMES, encoding='utf-8'):
        line = line.strip()
        if not line or line.startswith('#') or '|' not in line:
            continue
        cid, rank = [x.strip() for x in line.split('|', 1)]
        names[int(cid)] = rank.split('#')[0].strip()

    lines = open(LABELS_TXT, encoding='utf-8').read().splitlines()
    data = {}
    header = []
    for line in lines:
        if line.startswith('#') or '|' not in line:
            header.append(line)
            continue
        fn, seq = [x.strip() for x in line.split('|', 1)]
        data[fn] = seq.split()

    n = 0
    for line in open(os.path.join(REVIEW, 'cluster_map.tsv'), encoding='utf-8'):
        fn, idx, cid, color = line.rstrip('\n').split('\t')
        idx, cid = int(idx), int(cid)
        rank = names.get(cid, '?')
        if fn in data and idx < len(data[fn]) and data[fn][idx] == '?':
            data[fn][idx] = rank
            n += 1

    out = header + [f"{fn} | " + " ".join(data[fn]) for fn in sorted(data)]
    with open(LABELS_TXT, 'w', encoding='utf-8') as f:
        f.write("\n".join(out) + "\n")
    print(f"回填 {n} 个框 -> {LABELS_TXT}")

    # 统计类别覆盖
    covered, total, dropped = {}, 0, 0
    for fn, ranks in data.items():
        boxes = detect_boxes(cv2.imread(os.path.join(RAW, fn)))
        for (x1, y1, x2, y2, is_red), r in zip(boxes, ranks):
            total += 1
            if r == '-':
                dropped += 1
                continue
            cls = r if r in ('BJ', 'SJ') else f"{r}_{'red' if is_red else 'black'}"
            covered[cls] = covered.get(cls, 0) + 1
    print(f"总框 {total}, 丢弃(误检) {dropped}, 有效 {total-dropped}")
    print(f"覆盖 {len(covered)}/28 类:")
    for c in sorted(covered):
        print(f"  {c:10s} {covered[c]}")
    missing = [c for c in CLS_IDX if c not in covered]
    print("缺的类:", missing)


if __name__ == '__main__':
    main()
