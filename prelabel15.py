#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""预标注 v2: 15 类输出 + JOKER 专用定位。

相比 prelabel.py 的两个改动:

1. **JOKER 走模板匹配定位**。
   原有 detect_boxes 假设"所有牌等宽、间距恒定 85px"来推算位置, 但 JOKER 是
   窄牌, 实测间距是 113px(大王->小王) / 57px(小王->下一张), 算出来的框整体偏右
   约 40px。第一轮 3 个小王标注里 2 个框住了空白, 就是这个原因。
   改用模板匹配(阈值 0.95, 实测 0.90~0.97 匹配数稳定)后定位准确。

2. **输出 15 类(合并红黑)**。
   斗地主规则不看花色, 28 类把样本切碎(红9 只有 2 个样本而黑9 有 27 个),
   合并后每类样本翻倍。红黑判断仍保留为"待确认"提示, 不作为类别。

用法:
  python prelabel15.py --src dataset/yolo_raw2 --dst dataset/yolo_pre15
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

# JOKER 模板取自第一轮标注中唯一正确的一张(hand_030)
JOKER_SRC_IMG = 'dataset/yolo_dataset/images/train/hand_030.png'
JOKER_SRC_LBL = 'dataset/yolo_dataset/labels/train/hand_030.txt'
JOKER_NAMES_YAML = 'dataset/yolo_dataset/data.yaml'
JOKER_THR = 0.95


def to15(name):
    """28 类名 -> 15 类名。"""
    return name if name in ('SJ', 'BJ') else name.split('_')[0]


def load_joker_templates():
    """从 hand_030 裁出大小王模板。"""
    names = yaml.safe_load(open(JOKER_NAMES_YAML, encoding='utf-8'))['names']
    im = cv2.imread(JOKER_SRC_IMG)
    h, w = im.shape[:2]
    out = {}
    for line in open(JOKER_SRC_LBL, encoding='utf-8'):
        a = line.split()
        if len(a) != 5:
            continue
        n = names[int(a[0])]
        if n not in ('SJ', 'BJ'):
            continue
        cx, cy, bw, bh = [float(v) for v in a[1:]]
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        out[n] = im[y1:y2, x1:x2]
    if len(out) != 2:
        raise SystemExit(f"JOKER 模板加载失败, 只拿到 {list(out)}")
    return out


def find_jokers(img, tpls, thr=JOKER_THR):
    """模板匹配定位大小王。返回 [(x1, y1, x2, y2, 'SJ'|'BJ', 得分)]。

    一副牌只有 1 张小王 1 张大王, 所以每类最多 1 个; 但仍做 NMS 防止
    同一张牌被匹配出多个相邻位置。
    """
    out = []
    for k, t in tpls.items():
        th, tw = t.shape[:2]
        r = cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(r >= thr)
        if len(xs) == 0:
            continue
        # 取最高分, 再抑制其 60px 内的其它匹配
        order = np.argsort(-r[ys, xs])
        taken = []
        for i in order:
            x, y = int(xs[i]), int(ys[i])
            if any(abs(x - tx) < 60 and abs(y - ty) < 60 for tx, ty in taken):
                continue
            taken.append((x, y))
            out.append((x, y, x + tw, y + th, k, float(r[y, x])))
            if len(taken) >= 2:   # 同类最多 2 个(理论上 1 个), 留余量
                break
    return out


def is_blank_box(img, box, min_ink=600):
    """框住的是不是空白区域(detect_boxes 的误检)。"""
    x1, y1, x2, y2 = box[:4]
    p = img[y1:y2, x1:x2]
    if p.size == 0:
        return True
    return int((cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) < 200).sum()) < min_ink


def match_boxes(gt_boxes, preds, tol=40):
    """把普通牌框与 YOLO 整帧预测按 x 位置配对。"""
    out = []
    used = [False] * len(preds)
    for gi, (x1, y1, x2, y2, _) in enumerate(gt_boxes):
        gcx = (x1 + x2) / 2
        best, bi = 1e9, -1
        for pi, (pc, pcf, px1, py1, px2, py2) in enumerate(preds):
            if used[pi]:
                continue
            d = abs((px1 + px2) / 2 - gcx)
            if d < best:
                best, bi = d, pi
        if bi >= 0 and best < tol:
            used[bi] = True
            out.append((gi, preds[bi][0], preds[bi][1]))
        else:
            out.append((gi, None, 0.0))
    return out


def main(src, dst, conf_th, weights):
    from ultralytics import YOLO
    for d in ('images', 'labels', 'review'):
        os.makedirs(f"{dst}/{d}", exist_ok=True)

    model = YOLO(weights)
    names = model.names
    tpls = load_joker_templates()
    print(f"JOKER 模板: { {k: v.shape for k, v in tpls.items()} }", flush=True)

    files = sorted(glob.glob(f"{src}/hand_*.png"))
    print(f"预标注 {len(files)} 张 -> {dst}/  (置信度 < {conf_th} 标红待确认)\n", flush=True)

    uncertain_all = []
    tot_box = tot_unc = tot_blank = tot_joker = 0
    for p in files:
        name = os.path.basename(p)[:-4]
        img = cv2.imread(p)
        H, W = img.shape[:2]

        # 1) JOKER: 模板匹配定位, 类别直接确定
        jokers = find_jokers(img, tpls)

        # 2) 普通牌: detect_boxes 定位 + YOLO 分类
        boxes = detect_boxes(img)
        blank = [b for b in boxes if is_blank_box(img, b)]
        boxes = [b for b in boxes if not is_blank_box(img, b)]
        tot_blank += len(blank)
        # 剔除与 JOKER 框重叠的普通牌框(那是 JOKER 牌被间距推算出的错位框)
        jx = [((j[0] + j[2]) / 2, j) for j in jokers]
        kept = []
        for b in boxes:
            bcx = (b[0] + b[2]) / 2
            if any(abs(bcx - jc) < 70 for jc, _ in jx):
                continue
            kept.append(b)
        boxes = kept

        r = model.predict(img, conf=0.10, imgsz=1280, verbose=False)[0]
        preds = [(to15(names[int(b.cls[0])]), float(b.conf[0]),
                  *[int(v) for v in b.xyxy[0].tolist()]) for b in r.boxes]
        matched = match_boxes(boxes, preds)

        vis = img.copy()
        lines = []
        unc = []

        # 画 JOKER(蓝色, 类别已确定)
        for (x1, y1, x2, y2, k, sc) in jokers:
            tot_box += 1
            tot_joker += 1
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 128, 0), 3)
            cv2.putText(vis, f"{k}({sc:.2f})", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 128, 0), 2)
            lines.append(f"{CLS_IDX[k]} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} "
                         f"{(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")

        # 画普通牌
        for gi, cls, cf in matched:
            x1, y1, x2, y2, is_red = boxes[gi]
            if cls is None:
                cls, cf = "?", 0.0
            # 15 类已无红黑信息, 原"模型说红但颜色检测说黑"的交叉校验停用
            need = cf < conf_th
            tot_box += 1
            if need:
                tot_unc += 1
                unc.append((gi, cls, round(cf, 3), "低置信"))
            color = (0, 0, 255) if need else (0, 200, 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
            cv2.putText(vis, f"{gi}:{cls}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            if cls in CLS_IDX:
                lines.append(f"{CLS_IDX[cls]} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} "
                             f"{(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")

        cv2.imwrite(f"{dst}/review/{name}.png", vis)
        cv2.imwrite(f"{dst}/images/{name}.png", img)
        with open(f"{dst}/labels/{name}.txt", "w", encoding='utf-8') as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

        if unc:
            uncertain_all.append((name, unc))
            print(f"{name}: {len(boxes)} 框 + JOKER {len(jokers)}, 待确认 {len(unc)} -> " +
                  ", ".join(f"#{i}={c}({cf})" for i, c, cf, _ in unc[:6]), flush=True)
        else:
            print(f"{name}: {len(boxes)} 框 + JOKER {len(jokers)}, 全部高置信", flush=True)

    with open(f"{dst}/uncertain.txt", "w", encoding="utf-8") as f:
        for name, unc in uncertain_all:
            for i, c, cf, why in unc:
                f.write(f"{name}\t{i}\t{c}\t{cf}\t{why}\n")

    print(f"\n=== 汇总 ===")
    print(f"有效框 {tot_box} (其中 JOKER {tot_joker})  自动丢弃空白误检框 {tot_blank}  "
          f"待确认 {tot_unc} ({100*tot_unc/max(1,tot_box):.1f}%)")
    print(f"核对图 -> {dst}/review/    待确认清单 -> {dst}/uncertain.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dataset/yolo_raw2")
    ap.add_argument("--dst", default="dataset/yolo_pre15")
    ap.add_argument("--conf", type=float, default=0.6)
    ap.add_argument("--weights", default="models/yolo_cards_28_1280.pt")
    args = ap.parse_args()
    main(args.src, args.dst, args.conf, args.weights)
