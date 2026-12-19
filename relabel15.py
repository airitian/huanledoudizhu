#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""15 类重标注: 用模板匹配给出手牌点数, YOLO 28 类模型做交叉校验。

背景
----
prelabel15.py 的产出里 1801 个框有 995 个(55%)是低置信或未匹配的, 直接拿去训练
会把错误标签灌进模型。原因是 28 类模型本身在新采的 134 张上就不稳。

做法
----
1. 从 60 张人工标注图里, 按 15 类点数裁出牌角, 建立每类的模板库(多 exemplar)。
2. 对新图用 detect_boxes 定位, 裁同样的牌角, 与模板库做 TM_CCOEFF_NORMED,
   取最高分对应的点数。
3. 与 28 类 YOLO 的预测比对: 两者一致 -> 高可信标签; 不一致 -> 标为待人工核对。

用法:
  python relabel15.py --src dataset/yolo_raw2 --dst dataset/yolo_rel15
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, '.')
from label_tool import detect_boxes

CLASSES15 = ('3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A', '2', 'SJ', 'BJ')
CLS_IDX = {c: i for i, c in enumerate(CLASSES15)}

HUMAN_IMG = 'dataset/yolo_dataset/images/train'
HUMAN_LBL = 'dataset/yolo_dataset/labels/train'
HUMAN_YAML = 'dataset/yolo_dataset/data.yaml'

# 牌角裁剪: 只取点数区域, 避开下方花色(红黑会污染灰度模板)
BOX_W, BOX_H = 52, 152
GLYPH_Y1, GLYPH_Y2 = 0, 96        # 相对框顶, 取上 96px
TPL_SIZE = (48, 96)               # 统一缩放后的模板尺寸 (w, h)


def to15(name):
    return name if name in ('SJ', 'BJ') else name.split('_')[0]


def crop_glyph(img, x1, y1, x2, y2):
    """裁点数区域并归一化成灰度模板尺寸。"""
    p = img[y1 + GLYPH_Y1:y1 + GLYPH_Y2, x1:x2]
    if p.size == 0:
        return None
    g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, TPL_SIZE, interpolation=cv2.INTER_AREA)


def build_templates():
    """从人工标注集建每类多 exemplar 模板库。"""
    names = yaml.safe_load(open(HUMAN_YAML, encoding='utf-8'))['names']
    bank = {c: [] for c in CLASSES15}
    for lp in sorted(glob.glob(f'{HUMAN_LBL}/*.txt')):
        name = os.path.basename(lp)[:-4]
        ip = f'{HUMAN_IMG}/{name}.png'
        if not os.path.exists(ip):
            continue
        img = cv2.imread(ip)
        H, W = img.shape[:2]
        for line in open(lp, encoding='utf-8'):
            a = line.split()
            if len(a) != 5:
                continue
            k = to15(names[int(a[0])])
            cx, cy, bw, bh = [float(v) for v in a[1:]]
            x1 = int((cx - bw / 2) * W)
            y1 = int((cy - bh / 2) * H)
            x2 = int((cx + bw / 2) * W)
            y2 = int((cy + bh / 2) * H)
            g = crop_glyph(img, x1, y1, x2, y2)
            if g is not None:
                bank[k].append(g)
    return bank


def classify(crop, bank):
    """返回 (点数, 得分, 次优得分)。"""
    best, second = -1.0, -1.0
    best_k = None
    for k, tpls in bank.items():
        if not tpls:
            continue
        s = max(float(cv2.matchTemplate(crop, t, cv2.TM_CCOEFF_NORMED).max())
                for t in tpls)
        if s > best:
            second = best
            best, best_k = s, k
        elif s > second:
            second = s
    return best_k, best, second


def is_blank_box(img, box, min_ink=600):
    x1, y1, x2, y2 = box[:4]
    p = img[y1:y2, x1:x2]
    if p.size == 0:
        return True
    return int((cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) < 200).sum()) < min_ink


def yolo_preds(model, img, names):
    r = model.predict(img, conf=0.10, imgsz=1280, verbose=False)[0]
    return [(to15(names[int(b.cls[0])]), float(b.conf[0]),
             *[int(v) for v in b.xyxy[0].tolist()]) for b in r.boxes]


def pair_by_x(boxes, preds, tol=40):
    """按 x 中心把 detect_boxes 框与 YOLO 预测配对。"""
    out = []
    used = [False] * len(preds)
    for (x1, y1, x2, y2, _) in boxes:
        gcx = (x1 + x2) / 2
        best, bi = 1e9, -1
        for pi, p in enumerate(preds):
            if used[pi]:
                continue
            d = abs((p[2] + p[4]) / 2 - gcx)
            if d < best:
                best, bi = d, pi
        if bi >= 0 and best < tol:
            used[bi] = True
            out.append((preds[bi][0], preds[bi][1]))
        else:
            out.append((None, 0.0))
    return out


def nms_by_x(scored, min_gap):
    """按模板得分贪心做 x 方向 NMS。

    detect_boxes 只去掉 <35px 的重复峰, 实测 40~70px 的间距全是同一张牌内部的
    花纹峰或右侧空白区误检(真牌间距是 85px, 只有大小王相邻时会出现 57/113px)。
    贪心保留得分最高的框, 抑制 min_gap 内的其它框。
    """
    kept = []
    for item in sorted(scored, key=lambda s: -s['score']):
        cx = (item['box'][0] + item['box'][2]) / 2
        if any(abs(cx - (k['box'][0] + k['box'][2]) / 2) < min_gap for k in kept):
            continue
        kept.append(item)
    return sorted(kept, key=lambda s: s['box'][0])


def main(src, dst, weights, thr_tpl, thr_margin, use_yolo, min_gap):
    from ultralytics import YOLO
    for d in ('images', 'labels', 'review'):
        os.makedirs(f'{dst}/{d}', exist_ok=True)

    bank = build_templates()
    print('模板库: ' + ', '.join(f'{k}={len(v)}' for k, v in bank.items()), flush=True)
    missing = [k for k, v in bank.items() if not v]
    if missing:
        print(f'警告: 模板缺失类别 {missing}', flush=True)

    model = YOLO(weights) if use_yolo else None
    names = model.names if model else None

    files = sorted(glob.glob(f'{src}/hand_*.png'))
    print(f'重标注 {len(files)} 张 -> {dst}/\n', flush=True)

    stat = {'agree': 0, 'disagree': 0, 'tpl_only': 0, 'blank': 0, 'total': 0,
            'nms': 0, 'low': 0}
    uncertain = []
    for p in files:
        name = os.path.basename(p)[:-4]
        img = cv2.imread(p)
        H, W = img.shape[:2]

        raw_boxes = detect_boxes(img)
        boxes = []
        for b in raw_boxes:
            if is_blank_box(img, b):
                stat['blank'] += 1
                continue
            boxes.append(b)

        yp_all = yolo_preds(model, img, names) if model else []
        scored = []
        for b in boxes:
            crop = crop_glyph(img, b[0], b[1], b[2], b[3])
            if crop is None:
                continue
            tk, ts, t2 = classify(crop, bank)
            scored.append({'box': b, 'cls': tk, 'score': ts, 'second': t2})
        kept = nms_by_x(scored, min_gap)
        dropped = len(scored) - len(kept)
        boxes = [s['box'] for s in kept]
        yp = pair_by_x(boxes, yp_all) if model else [(None, 0.0)] * len(boxes)
        stat['nms'] += dropped

        vis = img.copy()
        lines = []
        for i, s in enumerate(kept):
            x1, y1, x2, y2, is_red = s['box']
            tk, ts, t2 = s['cls'], s['score'], s['second']
            stat['total'] += 1
            yk, yc = yp[i]

            if yk is None:
                verdict, cls = 'tpl_only', tk
                stat['tpl_only'] += 1
            elif yk == tk:
                verdict, cls = 'agree', tk
                stat['agree'] += 1
            else:
                verdict, cls = 'disagree', tk
                stat['disagree'] += 1

            margin = ts - t2
            ok = (cls is not None and ts >= thr_tpl)
            if not ok:
                stat['low'] += 1
            color = (0, 200, 0) if ok else (0, 0, 255)
            if not ok or verdict == 'disagree':
                uncertain.append((name, i, tk, round(ts, 3), round(margin, 3), yk, round(yc, 3)))

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
            cv2.putText(vis, f'{i}:{tk}({ts:.2f})', (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            if ok and cls in CLS_IDX:
                lines.append(f'{CLS_IDX[cls]} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} '
                             f'{(x2-x1)/W:.6f} {(y2-y1)/H:.6f}')

        cv2.imwrite(f'{dst}/review/{name}.png', vis)
        cv2.imwrite(f'{dst}/images/{name}.png', img)
        with open(f'{dst}/labels/{name}.txt', 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + ('\n' if lines else ''))

    with open(f'{dst}/uncertain.txt', 'w', encoding='utf-8') as f:
        f.write('name\tidx\ttpl_cls\ttpl_score\tmargin\tyolo_cls\tyolo_conf\n')
        for r in uncertain:
            f.write('\t'.join(str(v) for v in r) + '\n')

    t = max(1, stat['total'])
    print('=== 汇总 ===')
    print(f"框总数 {stat['total']}  丢弃空白框 {stat['blank']}  NMS 抑制 {stat['nms']}")
    print(f"低于阈值 {thr_tpl} 被丢弃 {stat['low']}  -> 写入标签 {stat['total'] - stat['low']}")
    print(f"模板与YOLO一致 {stat['agree']} ({100*stat['agree']/t:.1f}%)  "
          f"不一致 {stat['disagree']} ({100*stat['disagree']/t:.1f}%)  "
          f"YOLO未检出 {stat['tpl_only']} ({100*stat['tpl_only']/t:.1f}%)")
    print(f'待核对 {len(uncertain)} 条 -> {dst}/uncertain.txt')
    print(f'核对图 -> {dst}/review/')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='dataset/yolo_raw2')
    ap.add_argument('--dst', default='dataset/yolo_rel15')
    ap.add_argument('--weights', default='models/yolo_cards_28_1280.pt')
    ap.add_argument('--thr-tpl', type=float, default=0.80)
    ap.add_argument('--thr-margin', type=float, default=0.05)
    ap.add_argument('--min-gap', type=float, default=50)
    ap.add_argument('--no-yolo', action='store_true')
    a = ap.parse_args()
    main(a.src, a.dst, a.weights, a.thr_tpl, a.thr_margin, not a.no_yolo, a.min_gap)
