#!/usr/bin/env python3
"""
自动认牌标注：用少量人工"字卡"建原型库，自动给所有采集图填点数。

流程:
  1) dataset/seed_labels.txt  人工标注几张清晰图: 文件名 | 点数序列
  2) python auto_label.py     自动分类所有 dataset/yolo_raw/ 的图
     -> dataset/yolo_labels.txt     点数序列(? = 不确定)
     -> dataset/yolo_review/uncertain_XX.png  不确定框放大拼图，供人工确认
  3) 人工把 ? 补上（或直接改 yolo_labels.txt），再跑 label_tool.py build

原理: 同一游戏、同分辨率、角标框位置固定，同类牌的角标像素几乎完全一致。
      先按自动红黑判定把候选限制在同色组，再取相关系数最高的原型。
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, '.')
from label_tool import detect_boxes, RAW, LABELS_TXT

REVIEW = "dataset/yolo_review"
SEED = "dataset/seed_labels.txt"
ACCEPT = 0.88          # 低于此分标 ?
SZ = (26, 76)          # 比较用统一尺寸


def vec(p):
    return cv2.resize(p, SZ).astype(np.float32).ravel()


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def read_seed():
    out = {}
    if not os.path.exists(SEED):
        return out
    for line in open(SEED, encoding='utf-8'):
        line = line.strip()
        if not line or line.startswith('#') or '|' not in line:
            continue
        fn, seq = [x.strip() for x in line.split('|', 1)]
        out[fn] = seq.split()
    return out


def read_confirmed():
    """把上一次已确认的标注也当字卡用（正反馈扩库）。? 与 - 会被跳过。"""
    out = {}
    if not os.path.exists(LABELS_TXT):
        return out
    for line in open(LABELS_TXT, encoding='utf-8'):
        line = line.strip()
        if not line or line.startswith('#') or '|' not in line:
            continue
        fn, seq = [x.strip() for x in line.split('|', 1)]
        out[fn] = seq.split()
    return out


def build_prototypes(seed):
    """返回 {(rank, is_red): [特征向量, ...]}，每类最多8个互不相同的样本。"""
    proto = {}
    for fn, seq in seed.items():
        p = os.path.join(RAW, fn)
        if not os.path.exists(p):
            print(f"种子图不存在: {fn}")
            continue
        img = cv2.imread(p)
        boxes = detect_boxes(img)
        if len(seq) != len(boxes):
            print(f"种子图 {fn}: 点数{len(seq)}≠框数{len(boxes)}，跳过")
            continue
        for (x1, y1, x2, y2, is_red), r in zip(boxes, seq):
            r = r.upper()
            if r in ('-', '?', ''):
                continue
            key = (r, bool(is_red))
            v = vec(img[y1:y2, x1:x2])
            lst = proto.setdefault(key, [])
            if len(lst) < 8 and all(corr(v, x) < 0.999 for x in lst):
                lst.append(v)
    return proto


def classify_one(v, is_red, proto):
    cand = []
    for (rank, red), vs in proto.items():
        if rank in ('BJ', 'SJ') or red == bool(is_red):
            s = max(corr(v, x) for x in vs)
            cand.append((rank, s))
    cand.sort(key=lambda x: -x[1])
    return cand


def bootstrap(files, proto, rounds=4, thr=0.96, max_per=4):
    """把最高分的识别结果自动加入字卡库，逐轮扩大覆盖。"""
    cache = {}
    for fn in files:
        img = cv2.imread(os.path.join(RAW, fn))
        cache[fn] = (img, detect_boxes(img))
    for rd in range(rounds):
        added = 0
        for fn, (img, boxes) in cache.items():
            for (x1, y1, x2, y2, is_red) in boxes:
                v = vec(img[y1:y2, x1:x2])
                cand = classify_one(v, is_red, proto)
                if cand and cand[0][1] >= thr:
                    key = (cand[0][0], bool(is_red))
                    if len(proto.get(key, [])) < max_per and all(corr(v, x) < 0.999 for x in proto.get(key, [])):
                        proto.setdefault(key, []).append(v)
                        added += 1
        print(f"自举第{rd+1}轮: 新增字卡 {added} 张, 共 {len(proto)} 类")
        if added == 0:
            break
    return proto, cache


def main():
    os.makedirs(REVIEW, exist_ok=True)
    seed = read_seed()
    seed.update(read_confirmed())   # 上次确认的标注也变成字卡
    proto = build_prototypes(seed)
    print(f"原型库: {len(proto)} 类 (字卡 {len(seed)} 张)")
    files = sorted(f for f in os.listdir(RAW) if f.startswith('hand_') and f.endswith('.png'))
    proto, cache = bootstrap(files, proto)
    print(f"自举后原型库: {len(proto)} 类")
    for k in sorted(proto):
        print(f"  {k[0]:3s} {'red' if k[1] else 'black':5s} x{len(proto[k])}")

    files = sorted(f for f in os.listdir(RAW) if f.startswith('hand_') and f.endswith('.png'))
    lines = ["# 每张图一行: 文件名 | 点数序列(从左到右,空格分隔)",
             "# 点数用: 3-10 J Q K A 2 SJ(小王) BJ(大王); - = 误检框; ? = 待确认",
             "# 红黑程序自动判，本文件只填点数"]
    uncertain = []   # (fn, idx, patch, candidates)
    nbox_total = n_accept = 0

    for fn in files:
        img, boxes = cache[fn]
        ranks = []
        for i, (x1, y1, x2, y2, is_red) in enumerate(boxes):
            p = img[y1:y2, x1:x2]
            v = vec(p)
            cand = classify_one(v, is_red, proto)
            nbox_total += 1
            if cand and cand[0][1] >= ACCEPT:
                ranks.append(cand[0][0])
                n_accept += 1
            else:
                ranks.append('?')
                uncertain.append((fn, i + 1, p, cand[:3], bool(is_red)))
        lines.append(f"{fn} | " + " ".join(ranks))

    with open(LABELS_TXT, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")

    print(f"\n分类完成: {len(files)} 张图, {nbox_total} 个框, 自动确认 {n_accept} "
          f"({n_accept*100/max(nbox_total,1):.1f}%), 待确认 {len(uncertain)}")
    print(f"-> {LABELS_TXT}")

    # 不确定框放大拼图
    for f in os.listdir(REVIEW):
        if f.startswith('uncertain_'):
            os.remove(os.path.join(REVIEW, f))
    PER = 20
    for page in range((len(uncertain) + PER - 1) // PER):
        part = uncertain[page*PER:(page+1)*PER]
        cw, ch = 130, 340
        canvas = Image.new('RGB', (cw*5, ch*((len(part)+4)//5)), 'white')
        d = ImageDraw.Draw(canvas)
        for j, (fn, idx, patch, cand, is_red) in enumerate(part):
            x, y = (j % 5)*cw, (j // 5)*ch
            im = Image.fromarray(cv2.cvtColor(cv2.resize(patch, (100, 290)), cv2.COLOR_BGR2RGB))
            canvas.paste(im, (x+15, y+40))
            d.text((x+3, y+3), f"{fn[-11:]} #{idx}", fill=(0, 0, 0))
            d.text((x+3, y+18), f"{'red' if is_red else 'black'}", fill=(200, 0, 0) if is_red else (0, 0, 200))
            txt = " ".join(f"{r}:{s:.2f}" for r, s in cand) or "无候选"
            d.text((x+3, y+332), txt[:22], fill=(0, 0, 0))
        out = os.path.join(REVIEW, f"uncertain_{page:02d}.png")
        canvas.save(out)
        print(f"  待确认拼图 {out} ({len(part)} 个)")
    with open(os.path.join(REVIEW, 'uncertain_index.txt'), 'w', encoding='utf-8') as f:
        for j, (fn, idx, _, cand, is_red) in enumerate(uncertain):
            f.write(f"{j}\t{fn}\t{idx}\t{'red' if is_red else 'black'}\t{cand}\n")


if __name__ == '__main__':
    main()
