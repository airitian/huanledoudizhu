#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""15 类标注 v3: 滑窗模板匹配同时完成定位与分类。

为什么不用 detect_boxes
----------------------
detect_boxes 靠 Sobel 竖直梯度找牌边, 实测有两个硬伤:
  1. 一张牌可能产生两个峰(牌边 + 字形笔画), 间距 40~70px, 现有去重只管 <35px,
     于是同一张牌被切成两个框(hand_093 的黑 5 就是这样, 两个框得分 0.46/0.48)。
  2. 峰位偏 10~20px 时, 裁出来的字形不完整, 模板分类直接错成别的点数
     (hand_093 的黑 7 被判成 9, 得分 0.96, 属于"高置信错误")。

做法
----
在整条手牌带上滑动 52x96 的字形窗口, 对每类模板做 TM_CCOEFF_NORMED,
取全类最大值得分曲线, 再做 x 方向 NMS。定位和分类一次完成, 且窗口对齐到字形本身。

用法:
  python relabel15_v2.py --src dataset/yolo_raw2 --dst dataset/yolo_rel15
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, '.')
from relabel15 import (CLASSES15, CLS_IDX, HUMAN_IMG, HUMAN_LBL, HUMAN_YAML,
                       TPL_SIZE, to15)

WIN_W, WIN_H = 52, 152         # 匹配窗口 = 整张牌角框
BOX_H = 152                    # 标注框高度(与历史标注一致)
X_MIN, X_MAX = 500, 2250       # 手牌带 x 范围
Y_MIN, Y_MAX = 640, 760        # 窗口顶边搜索范围
Y_STEP = 4
Y_LEVELS = (684, 654, 669)   # 基准 684; 选中抬起 -30; 过渡 -15
RAISED_THR = 0.90            # 抬起层补框要求的高阈值
GRID = 85                     # 普通牌间距(名义值)
GRID_MIN, GRID_MAX = 80, 92   # 实测间距浮动范围, 拟合时一起搜
MAX_TPL_PER_CLASS = 6


def build_bank(max_per_class=MAX_TPL_PER_CLASS, full=False):
    """从人工标注集建模板库。

    full=False: 每类抽样 max_per_class 个, 用于滑窗定位(要快, 窗口多)。
    full=True : 保留全部 exemplar, 只用于已定位框的最终分类(准, 但慢)。
    """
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
            x1, y1 = int((cx - bw / 2) * W), int((cy - bh / 2) * H)
            x2 = int((cx + bw / 2) * W)
            p = img[y1:y1 + WIN_H, x1:x2]
            if p.size == 0 or p.shape[0] != WIN_H or p.shape[1] < 40:
                continue
            g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
            # 标注框取整后宽度可能是 52/53, 统一缩放到窗口尺寸
            bank[k].append(cv2.resize(g, (WIN_W, WIN_H), interpolation=cv2.INTER_AREA))
    # 每类均匀抽样, 保留多样性
    out = {}
    for k, v in bank.items():
        if full or len(v) <= max_per_class:
            out[k] = v
        else:
            idx = np.linspace(0, len(v) - 1, max_per_class).astype(int)
            out[k] = [v[i] for i in idx]
    return out


def classify_full(crop, knn_index, k=5):
    """用全量模板库做 kNN 投票分类。返回 (类别, 最高相似度, 各类加权票)。

    不用"取最大相似度"的模板匹配: 人工标注集里有个别错标样本(实测 hand_026 的
    黑 7 被一个错标成 9 的模板以 0.98 判成 9), 单个错标样本就能带偏结果。
    kNN 投票对少量错标样本不敏感。
    """
    import collections
    q = crop.reshape(-1).astype(np.float32)
    q = q - q.mean()
    q /= (np.linalg.norm(q) + 1e-6)
    s = knn_index['T'] @ q
    idx = np.argsort(-s)[:k]
    vote = collections.Counter()
    for i in idx:
        vote[knn_index['labels'][i]] += float(s[i])
    return vote.most_common(1)[0][0], float(s[idx[0]]), dict(vote)


def build_knn_index(full_bank):
    """把模板库压成 (归一化矩阵, 标签列表), 便于批量算余弦相似度。"""
    items = []
    for k, v in full_bank.items():
        for t in v:
            items.append((k, t))
    T = np.stack([t.reshape(-1).astype(np.float32) for _, t in items])
    T = T - T.mean(1, keepdims=True)
    T /= (np.linalg.norm(T, axis=1, keepdims=True) + 1e-6)
    return {'T': T, 'labels': [k for k, _ in items]}


def score_maps(gray_strip, bank):
    """对一条手牌带算各类得分曲线。返回 (best_score[x], best_cls[x])。"""
    W = gray_strip.shape[1] - WIN_W + 1
    best = np.full(W, -1.0, dtype=np.float32)
    cls = np.zeros(W, dtype=np.int32)
    for ci, k in enumerate(CLASSES15):
        for t in bank[k]:
            r = cv2.matchTemplate(gray_strip, t, cv2.TM_CCOEFF_NORMED)[0]
            m = r > best
            best[m] = r[m]
            cls[m] = ci
    return best, cls


def fit_grid(cands, tol=15):
    """把候选框拟合到等距网格上, 返回网格内的框。

    为什么不用"按得分贪心 NMS": 一张牌右移 30px 的错位窗口仍能到 0.98 分
    (实测 hand_007 的黑 2 在 x=538 真实位置 0.91, 错位到 x=566 反而 0.98),
    贪心会选中错位框, 再把真框挤掉。

    为什么不能写死 85px: 不同对局/皮肤下牌间距实测在 83~90 之间浮动, 写死 85
    会让后面的牌累计偏移(hand_041 一路偏到把 9 的右半边切掉, 于是被判成 10)。
    所以同时拟合相位和间距。

    大小王不参与网格(它们会破坏等距), 单独保留。
    """
    jokers = [c for c in cands if c['cls'] in ('SJ', 'BJ') and c['score'] >= 0.85]
    rest = [c for c in cands if c not in jokers]
    if not rest:
        return sorted(jokers, key=lambda c: c['x1'])

    best = (-1.0, None, None)
    for step in np.arange(GRID_MIN, GRID_MAX + 0.01, 0.5):
        for ph in {(c['x1'] % step) for c in rest}:
            s = 0.0
            for c in rest:
                d = (c['x1'] - ph) % step
                d = min(d, step - d)
                if d <= tol:
                    s += c['score']
            if s > best[0]:
                best = (s, step, ph)
    _, step, ph = best

    def assign(step, ph):
        grid = {}
        for c in rest:
            k = round((c['x1'] - ph) / step)
            if abs(c['x1'] - (ph + k * step)) > tol:
                continue
            if k not in grid or c['score'] > grid[k]['score']:
                grid[k] = c
        return grid

    grid = assign(step, ph)
    # 最小二乘迭代: 长手牌(17~20 张)下, 间距估错 1px 末端就漂 16px 以上, 会被 tol 判成
    # 离群而漏框(实测 hand_041 因此少一张 6)。用已分配的 (k, x) 回归出更准的相位/间距。
    for _ in range(4):
        if len(grid) < 3:
            break
        ks = np.array(sorted(grid), dtype=np.float64)
        xs = np.array([grid[k]['x1'] for k in ks], dtype=np.float64)
        step_new, ph_new = np.polyfit(ks, xs, 1)
        if not (GRID_MIN - 2 <= step_new <= GRID_MAX + 2):
            break
        if abs(step_new - step) < 0.02 and abs(ph_new - ph) < 0.5:
            step, ph = step_new, ph_new
            break
        step, ph = float(step_new), float(ph_new)
        grid = assign(step, ph)

    out = list(grid.values())
    for j in jokers:
        if all(abs(j['x1'] - c['x1']) >= 45 for c in out):
            out.append(j)
    return sorted(out, key=lambda c: c['x1'])


def detect(img, bank, thr, min_gap, fill_thr=0.55):
    """返回 ([{'x1','y1','x2','y2','cls','score'}], 用到的 y 列表), 按 x 排序。

    手牌不是永远在同一高度: 玩家选中牌时这些牌会整体抬起约 30px。
    对每个 x 取多个 y 层的最大得分, 再用 85px 网格约束去掉错位重复框。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    strip = gray[Y_MIN:Y_MAX + WIN_H, X_MIN:X_MAX]
    W = strip.shape[1] - WIN_W + 1

    def level(y):
        return score_maps(strip[y - Y_MIN:y - Y_MIN + WIN_H], bank)

    best, cls = level(Y_LEVELS[0])
    cls = cls.copy()
    ylv = np.full(W, Y_LEVELS[0], dtype=np.int32)
    for y in Y_LEVELS[1:]:
        b, c = level(y)
        m = (b > best) & (b >= RAISED_THR)
        best[m] = b[m]
        cls[m] = c[m]
        ylv[m] = y

    # 候选: 宽松 NMS(20px) 保留错位重复框, 交给网格拟合去分辨
    cands = []
    for i in np.argsort(-best):
        if best[i] < fill_thr:
            break
        x = int(i) + X_MIN
        if any(abs(x - k['x1']) < 20 for k in cands):
            continue
        y = int(ylv[i])
        cands.append({'x1': x, 'y1': y, 'x2': x + WIN_W, 'y2': y + BOX_H,
                      'cls': CLASSES15[int(cls[i])], 'score': float(best[i])})

    kept = [c for c in fit_grid(cands) if c['score'] >= (thr if c['cls'] in ('SJ', 'BJ') else fill_thr)]

    # 孤立低分框: 手牌区右侧常有一块空白/按钮, 网格延伸过去会捡到 0.55~0.7 的垃圾框
    # (实测 hand_002 在 x=2084 捡到一个 J, 0.57 分, 离最近的牌 182px)。
    def has_neighbor(c):
        return any(abs(c['x1'] - o['x1'] - GRID) <= 20 or abs(o['x1'] - c['x1'] - GRID) <= 20
                   for o in kept if o is not c)

    kept = [c for c in kept if c['score'] >= 0.80 or has_neighbor(c)]
    return kept, sorted({k['y1'] for k in kept})


def finalize(cards, img, knn_index):
    """定位后处理: 剔除网格外的重复框 + 用全量模板库 kNN 重新分类。"""
    out = []
    prev = None
    for c in cards:
        if prev is not None:
            gap = c['x1'] - prev['x1']
            joker = prev['cls'] in ('SJ', 'BJ') or c['cls'] in ('SJ', 'BJ')
            # 真牌间距 85px; 只有大小王相邻时才会出现 57px。其它 <70px 的都是同一张牌
            # 被切出来的第二个框(实测 hand_026 的 3 右侧多出一个 55px 的框)。
            if gap < 45 and not joker:
                continue
        out.append(c)
        prev = c
    for c in out:
        crop = cv2.cvtColor(img[c['y1']:c['y1'] + WIN_H, c['x1']:c['x1'] + WIN_W],
                            cv2.COLOR_BGR2GRAY)
        k, s, vote = classify_full(crop, knn_index)
        c['loc_cls'], c['loc_score'] = c['cls'], c['score']
        c['cls'], c['score'], c['vote'] = k, s, vote
        # 大小王在灰度模板下几乎一样(都是竖排 JOKER), 必须用颜色区分:
        # 欢乐斗地主里大王是红色 JOKER, 小王是黑色 JOKER。
        if k in ('SJ', 'BJ'):
            p = img[c['y1']:c['y1'] + WIN_H, c['x1']:c['x1'] + WIN_W]
            red = ((p[:, :, 2].astype(int) > p[:, :, 1].astype(int) + 25) &
                   (p[:, :, 2] > 90)).sum()
            dark = ((p[:, :, 0] < 120) & (p[:, :, 1] < 120) & (p[:, :, 2] < 120)).sum()
            c['cls'] = 'BJ' if red > dark else 'SJ'
    return out


def main(src, dst, thr, min_gap, use_yolo, weights, fill_thr=0.55):
    from ultralytics import YOLO
    for d in ('images', 'labels', 'review'):
        os.makedirs(f'{dst}/{d}', exist_ok=True)

    bank = build_bank()
    full = build_bank(full=True)
    knn_index = build_knn_index(full)
    print('定位模板库: ' + ', '.join(f'{k}={len(v)}' for k, v in bank.items()), flush=True)
    print(f'分类模板库: {len(knn_index["labels"])} 个 exemplar', flush=True)
    model = YOLO(weights) if use_yolo else None

    files = sorted(glob.glob(f'{src}/hand_*.png'))
    print(f'标注 {len(files)} 张 -> {dst}/\n', flush=True)

    uncertain = []
    stat = {'total': 0, 'low': 0, 'dropped': 0}
    yhist = {}
    for p in files:
        name = os.path.basename(p)[:-4]
        img = cv2.imread(p)
        H, W = img.shape[:2]
        cards, ys = detect(img, bank, thr, min_gap, fill_thr)
        n0 = len(cards)
        cards = finalize(cards, img, knn_index)
        stat['dropped'] += n0 - len(cards)
        for y in ys:
            yhist[y] = yhist.get(y, 0) + 1

        # YOLO 交叉校验
        ymap = []
        if model:
            r = model.predict(img, conf=0.10, imgsz=1280, verbose=False)[0]
            for b in r.boxes:
                nm = model.names[int(b.cls[0])]
                ymap.append((to15(nm), float(b.conf[0]), *[int(v) for v in b.xyxy[0].tolist()]))

        vis = img.copy()
        lines = []
        for i, c in enumerate(cards):
            stat['total'] += 1
            yk, yc = None, 0.0
            for (k2, cf, px1, py1, px2, py2) in ymap:
                if abs((px1 + px2) / 2 - (c['x1'] + c['x2']) / 2) < 40:
                    yk, yc = k2, cf
                    break
            agree = (yk == c['cls'])
            if c['score'] < thr + 0.05:
                stat['low'] += 1
            if not agree or c['loc_cls'] != c['cls']:
                uncertain.append((name, i, c['cls'], round(c['score'], 3),
                                  c['loc_cls'], round(c['loc_score'], 3), yk, round(yc, 3)))
            color = (0, 200, 0) if agree else (0, 0, 255)
            cv2.rectangle(vis, (c['x1'], c['y1']), (c['x2'], c['y2']), color, 3)
            cv2.putText(vis, f"{i}:{c['cls']}({c['score']:.2f})", (c['x1'], c['y1'] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            lines.append(f"{CLS_IDX[c['cls']]} {(c['x1']+c['x2'])/2/W:.6f} "
                         f"{(c['y1']+c['y2'])/2/H:.6f} "
                         f"{(c['x2']-c['x1'])/W:.6f} {(c['y2']-c['y1'])/H:.6f}")

        cv2.imwrite(f'{dst}/review/{name}.png', vis)
        cv2.imwrite(f'{dst}/images/{name}.png', img)
        with open(f'{dst}/labels/{name}.txt', 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + ('\n' if lines else ''))

    with open(f'{dst}/uncertain.txt', 'w', encoding='utf-8') as f:
        f.write('name\tidx\tknn_cls\tknn_sim\tloc_cls\tloc_score\tyolo_cls\tyolo_conf\n')
        for r in uncertain:
            f.write('\t'.join(str(v) for v in r) + '\n')

    print('=== 汇总 ===')
    print(f"标注框 {stat['total']}  平均每图 {stat['total']/max(1,len(files)):.1f}  网格外剔除 {stat['dropped']}")
    print(f"边缘置信(低于阈值+0.1) {stat['low']}")
    print(f'字形窗口顶边 y 分布: {dict(sorted(yhist.items()))}')
    print(f'与 YOLO 不一致 {len(uncertain)} 条 -> {dst}/uncertain.txt')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='dataset/yolo_raw2')
    ap.add_argument('--dst', default='dataset/yolo_rel15')
    ap.add_argument('--thr', type=float, default=0.70)
    ap.add_argument('--min-gap', type=int, default=50)
    ap.add_argument('--fill-thr', type=float, default=0.55)
    ap.add_argument('--weights', default='models/yolo_cards_28_1280.pt')
    ap.add_argument('--no-yolo', action='store_true')
    a = ap.parse_args()
    main(a.src, a.dst, a.thr, a.min_gap, not a.no_yolo, a.weights, a.fill_thr)
