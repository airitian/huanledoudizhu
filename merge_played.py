#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合并手牌带数据集与出牌带数据集 -> dataset/yolo15_mix (统一 15 类)。

为什么要混着训: 运行时手牌带裁剪 (1780x300) 与出牌带裁剪 (1080x225) 用的是同一套
权重, 两者牌角尺度不同。只训手牌带, 出牌区检出率 82%; 混入出牌带真实样本后模型
才能同时覆盖两种尺度。

划分: 手牌带沿用 yolo15 原有 train/val; 出牌带按文件名排序后每 7 张取 1 张进 val
(确定性划分, 重跑结果不变)。

用法:
  python merge_played.py
  python merge_played.py --played dataset/yolo15_played --out dataset/yolo15_mix
"""
import argparse
import glob
import os
import shutil

CLASSES15 = ('3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A', '2', 'SJ', 'BJ')


def copy_pair(img, lbl, dst_img_dir, dst_lbl_dir):
    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_lbl_dir, exist_ok=True)
    shutil.copy(img, os.path.join(dst_img_dir, os.path.basename(img)))
    if lbl and os.path.exists(lbl):
        shutil.copy(lbl, os.path.join(dst_lbl_dir, os.path.basename(lbl)))
    else:
        open(os.path.join(dst_lbl_dir,
                          os.path.splitext(os.path.basename(img))[0] + ".txt"),
             "w", encoding="utf-8").close()


def main(hand, played, out, val_every):
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    n_hand = 0
    for split in ("train", "val"):
        for img in sorted(glob.glob(os.path.join(hand, "images", split, "*"))):
            stem = os.path.splitext(os.path.basename(img))[0]
            lbl = os.path.join(hand, "labels", split, stem + ".txt")
            copy_pair(img, lbl, os.path.join(out, "images", split),
                      os.path.join(out, "labels", split))
            n_hand += 1

    played_imgs = sorted(glob.glob(os.path.join(played, "images", "*")))
    n_tr = n_val = 0
    for i, img in enumerate(played_imgs):
        stem = os.path.splitext(os.path.basename(img))[0]
        lbl = os.path.join(played, "labels", stem + ".txt")
        split = "val" if i % val_every == val_every - 1 else "train"
        copy_pair(img, lbl, os.path.join(out, "images", split),
                  os.path.join(out, "labels", split))
        if split == "val":
            n_val += 1
        else:
            n_tr += 1

    with open(os.path.join(out, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(out)}\n")
        f.write("train: images/train\nval: images/val\nnames:\n")
        for i, n in enumerate(CLASSES15):
            f.write(f"  {i}: '{n}'\n")

    print(f"手牌带 {n_hand} 张 + 出牌带 {len(played_imgs)} 张 (train {n_tr} / val {n_val})")
    print(f"合并完成 -> {out}/  (data.yaml 已生成)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", default="dataset/yolo15")
    ap.add_argument("--played", default="dataset/yolo15_played")
    ap.add_argument("--out", default="dataset/yolo15_mix")
    ap.add_argument("--val-every", type=int, default=7)
    args = ap.parse_args()
    main(args.hand, args.played, args.out, args.val_every)
