#!/usr/bin/env python3
"""预标注 + 重点核对工具。

用现有 YOLO 权重给新截图打预标注, 人工只需核对"模型自己也不确定"的框,
不用从零填点数(第一轮 60 张是纯人工填的, 太慢)。

做法:
  1. 用 detect_boxes() 定位角标框(位置准, 基于 85px 间距的竖直边缘)
  2. 每个框裁出来喂给 YOLO 分类, 得到预测类别 + 置信度
  3. 置信度高的直接采信; 置信度低的标红, 列入待确认清单
  4. 输出核对图 + 预标注标签 + 待确认清单

用法:
  python prelabel.py                      # 处理 dataset/yolo_raw2/
  python prelabel.py --src dataset/yolo_raw2 --dst dataset/yolo_pre
  python prelabel.py --conf 0.6           # 低于该置信度的框标红待确认
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, '.')
from label_tool import detect_boxes

CLASSES = ('3_red', '3_black', '4_red', '4_black', '5_red', '5_black', '6_red', '6_black',
           '7_red', '7_black', '8_red', '8_black', '9_red', '9_black', '10_red', '10_black',
           'J_red', 'J_black', 'Q_red', 'Q_black', 'K_red', 'K_black', 'A_red', 'A_black',
           '2_red', '2_black', 'SJ', 'BJ')
CLS_IDX = {c: i for i, c in enumerate(CLASSES)}


def match_boxes(gt_boxes, preds, W, tol=40):
    """把 detect_boxes 的框与 YOLO 整帧预测按 x 位置配对。

    返回 [(gt序号, 预测类别, 置信度)]，配不上的类别为 None。
    为什么不用"单框裁出来再分类": 实测那样置信度全在 0.01~0.05, 模型没见过
    孤立裁剪+补白边的图(训练时是整帧 2400x1080 缩到 1280, 角标周围有相邻牌)。
    """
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


def is_blank_box(img, box, min_ink=600):
    """框住的是不是空白区域(detect_boxes 的误检)。

    真实角标框里有数字+花色的深色墨迹; 手牌区右侧空白处也会被竖直边缘
    检测出一个"框", 但里面几乎没有墨迹。实测这种框必须删掉, 否则会教模型
    把空白认成牌。
    """
    x1, y1, x2, y2, _ = box
    p = img[y1:y2, x1:x2]
    if p.size == 0:
        return True
    return int((cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) < 200).sum()) < min_ink


def main(src, dst, conf_th):
    from ultralytics import YOLO
    os.makedirs(f"{dst}/images", exist_ok=True)
    os.makedirs(f"{dst}/labels", exist_ok=True)
    os.makedirs(f"{dst}/review", exist_ok=True)

    model = YOLO("models/yolo_cards_28.pt")
    names = model.names

    files = sorted(glob.glob(f"{src}/hand_*.png"))
    print(f"预标注 {len(files)} 张  (置信度 < {conf_th} 的框标红待确认)\n")

    uncertain_all = []
    tot_box = tot_unc = tot_blank = 0
    for p in files:
        name = os.path.basename(p)[:-4]
        img = cv2.imread(p)
        H, W = img.shape[:2]
        boxes = detect_boxes(img)

        vis = img.copy()
        lines = []
        unc = []
        # 整帧检测(与训练同分辨率), 再按 x 位置与 detect_boxes 的框配对
        r = model.predict(img, conf=0.10, imgsz=1280, verbose=False)[0]
        preds = [(names[int(b.cls[0])], float(b.conf[0]),
                  *[int(v) for v in b.xyxy[0].tolist()]) for b in r.boxes]
        # 先丢掉框住空白区域的误检框, 再配对(否则会抢走真实牌的预测)
        blank = [b for b in boxes if is_blank_box(img, b)]
        boxes = [b for b in boxes if not is_blank_box(img, b)]
        tot_blank += len(blank)
        matched = match_boxes(boxes, preds, W)

        for gi, cls, cf in matched:
            x1, y1, x2, y2, is_red = boxes[gi]
            if cls is None:
                cls, cf = "?", 0.0
            # 红黑与 detect_boxes 的判断不一致时也标红(双重校验)
            red_mismatch = (cls != "?" and cls.endswith("_red") != bool(is_red))
            need = cf < conf_th or red_mismatch
            tot_box += 1
            if need:
                tot_unc += 1
                unc.append((gi, cls, round(cf, 3), "红黑不符" if red_mismatch else "低置信"))
            color = (0, 0, 255) if need else (0, 200, 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
            cv2.putText(vis, f"{gi}:{cls.replace('_','')}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            if cls in CLS_IDX:
                cx = (x1 + x2) / 2 / W
                cy = (y1 + y2) / 2 / H
                bw = (x2 - x1) / W
                bh = (y2 - y1) / H
                lines.append(f"{CLS_IDX[cls]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        cv2.imwrite(f"{dst}/review/{name}.png", vis)
        cv2.imwrite(f"{dst}/images/{name}.png", img)
        with open(f"{dst}/labels/{name}.txt", "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

        if unc:
            uncertain_all.append((name, unc))
            print(f"{name}: {len(boxes)} 框, 待确认 {len(unc)} 个 -> " +
                  ", ".join(f"#{i}={c}({cf})" for i, c, cf, _ in unc[:6]), flush=True)
        else:
            print(f"{name}: {len(boxes)} 框, 全部高置信", flush=True)

    with open(f"{dst}/uncertain.txt", "w", encoding="utf-8") as f:
        for name, unc in uncertain_all:
            for i, c, cf, why in unc:
                f.write(f"{name}\t{i}\t{c}\t{cf}\t{why}\n")

    print(f"\n=== 汇总 ===")
    print(f"有效框 {tot_box}  自动丢弃空白误检框 {tot_blank}  "
          f"待确认 {tot_unc} ({100*tot_unc/max(1,tot_box):.1f}%)")
    print(f"核对图 -> {dst}/review/    待确认清单 -> {dst}/uncertain.txt")
    print(f"预标注标签 -> {dst}/labels/  (可直接用于训练, 但建议先核对标红的框)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dataset/yolo_raw2")
    ap.add_argument("--dst", default="dataset/yolo_pre")
    ap.add_argument("--conf", type=float, default=0.6, help="低于该置信度的框标红待确认")
    args = ap.parse_args()
    main(args.src, args.dst, args.conf)
