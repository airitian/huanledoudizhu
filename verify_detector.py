#!/usr/bin/env python3
"""离线验证 YOLODetector 完整链路: 用已有截图跑 detect(), 与标注逐张对比。

与 eval_yolo.py 的区别: eval_yolo 只评估 YOLO 原始输出框;
本脚本验证的是"检测器 + 区域归类 + 手牌合法性校验"整条业务链路,
即真正上真机时用的那条路。

用法:
  python verify_detector.py                    # 全部 60 张
  python verify_detector.py --limit 10         # 只看前 10 张
  python verify_detector.py --save             # 把每张结果画框存到 logs/det_check/
"""
import argparse
import glob
import os
import sys

import cv2
import yaml

sys.path.insert(0, '.')
from utils.config_loader import load_config
from vision.detector_yolo import YOLODetector

RAW = "dataset/yolo_raw"
LBL = "dataset/yolo_dataset/labels/train"
NAMES = "dataset/yolo_dataset/data.yaml"


def load_gt(img_name):
    """读该图的标注, 只取落在 my_hand 区域内的框 (按 y 坐标粗判)。"""
    f = os.path.join(LBL, img_name.replace(".png", ".txt"))
    if not os.path.exists(f):
        return []
    out = []
    for line in open(f):
        a = line.split()
        if len(a) == 5:
            out.append((int(a[0]), float(a[1]), float(a[2])))
    return out


def main(limit, save):
    cfg = load_config("config")
    det = YOLODetector(cfg.regions, cfg.strategy["vision"])
    names = yaml.safe_load(open(NAMES))["names"]

    files = sorted(glob.glob(f"{RAW}/hand_*.png"))
    if limit:
        files = files[:limit]
    if save:
        os.makedirs("logs/det_check", exist_ok=True)

    hand_box = cfg.regions.require_box("my_hand")
    print(f"检测器: YOLO  手牌区(归一化): {tuple(round(v,3) for v in hand_box)}")
    print(f"图片 {len(files)} 张\n")

    tot_gt = tot_hit = tot_ok = 0
    bad_imgs = []
    for p in files:
        img = cv2.imread(p)
        h, w = img.shape[:2]
        r = det.detect(img)

        # 标注里属于手牌区的框 (中心 y 落在 my_hand 的 y 范围内)
        gts = []
        for c, cx, cy in load_gt(os.path.basename(p)):
            if hand_box[1] <= cy <= hand_box[3]:
                gts.append((c, cx, cy))

        # 预测的手牌 (归一化中心)
        preds = []
        for card in r.my_hand:
            bx = card.bbox
            preds.append((card.rank, card.color, (bx[0] + bx[2]) / 2 / w, (bx[1] + bx[3]) / 2 / h,
                          card.confidence))

        # 逐个标注找最近的预测 (x 方向 40px 容差)
        used = [False] * len(preds)
        ok = hit = 0
        miss = []
        for c, cx, cy in gts:
            bi = -1
            bd = 1e9
            for i, (_, _, px, py, _) in enumerate(preds):
                if used[i]:
                    continue
                d = abs(px - cx) * w
                if d < bd:
                    bd = d
                    bi = i
            if bi >= 0 and bd < 40:
                used[bi] = True
                hit += 1
                want = names[c]
                got = f"{preds[bi][0]}_{preds[bi][1]}"
                if _same(want, got):
                    ok += 1
                else:
                    miss.append(f"{want}->{got}")
            else:
                miss.append(f"{names[c]}->漏")

        tot_gt += len(gts)
        tot_hit += hit
        tot_ok += ok
        flag = ""
        if len(gts) and ok < len(gts):
            flag = f"  错漏: {', '.join(miss[:6])}"
            bad_imgs.append(os.path.basename(p))
        print(f"{os.path.basename(p)}  手牌标注 {len(gts):2d}  识别 {len(preds):2d}  "
              f"配对 {hit:2d}  全对 {ok:2d}  conf {r.confidence:.3f}{flag}")

        if save:
            vis = img.copy()
            for card in r.my_hand:
                x1, y1, x2, y2 = card.bbox
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(vis, f"{card.rank}{card.color[0]} {card.confidence:.2f}",
                            (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imwrite(f"logs/det_check/{os.path.basename(p)}", vis)

    print(f"\n=== 汇总 ===")
    print(f"手牌标注 {tot_gt}  配对 {tot_hit} ({100*tot_hit/max(1,tot_gt):.1f}%)  "
          f"全对 {tot_ok} ({100*tot_ok/max(1,tot_gt):.1f}%)")
    print(f"有错漏的图 {len(bad_imgs)}/{len(files)}")


def _same(want, got):
    """标注名 (如 '10_black') 与检测器输出 (rank,color) 是否同一张牌。"""
    w = want.split("_")
    wr = w[0]
    wc = w[1] if len(w) > 1 else ""
    gr, gc = got.split("_")
    if wc == "black" and gc not in ("black", "spade", "club"):
        return False
    if wc == "red" and gc not in ("red", "heart", "diamond"):
        return False
    return str(wr) == str(gr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save", action="store_true", help="把画框结果存到 logs/det_check/")
    args = ap.parse_args()
    main(args.limit, args.save)
