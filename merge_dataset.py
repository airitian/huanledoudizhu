#!/usr/bin/env python3
"""把第一轮数据集与第二轮补采的预标注合并成一份完整训练集。

用法:
  python merge_dataset.py --pre dataset/yolo_pre --out dataset/yolo_merged
  python merge_dataset.py --pre dataset/yolo_pre --out dataset/yolo_merged --exclude hand_003,hand_007

说明:
  - 第一轮 dataset/yolo_dataset 是人工标注的 60 张(825 标注), 全量保留;
  - 第二轮是模型预标注 + 人工核对后的结果, 追加进来;
  - --exclude 用于剔除核对时发现标错的图。
"""
import argparse
import glob
import os
import shutil

import yaml

OLD = "dataset/yolo_dataset"
CLASSES = ('3_red', '3_black', '4_red', '4_black', '5_red', '5_black', '6_red', '6_black',
           '7_red', '7_black', '8_red', '8_black', '9_red', '9_black', '10_red', '10_black',
           'J_red', 'J_black', 'Q_red', 'Q_black', 'K_red', 'K_black', 'A_red', 'A_black',
           '2_red', '2_black', 'SJ', 'BJ')


def main(pre, out, exclude):
    excl = set(x for x in (exclude or "").split(",") if x)
    for d in ("images/train", "labels/train"):
        os.makedirs(os.path.join(out, d), exist_ok=True)

    n_old = n_new = n_skip = 0
    # 第一轮: 人工标注, 全量保留
    for p in sorted(glob.glob(f"{OLD}/images/train/*.png")):
        name = os.path.basename(p)[:-4]
        shutil.copy(p, f"{out}/images/train/r1_{name}.png")
        lb = f"{OLD}/labels/train/{name}.txt"
        if os.path.exists(lb):
            shutil.copy(lb, f"{out}/labels/train/r1_{name}.txt")
        n_old += 1

    # 第二轮: 预标注(已人工核对)
    for p in sorted(glob.glob(f"{pre}/images/*.png")):
        name = os.path.basename(p)[:-4]
        if name in excl:
            n_skip += 1
            continue
        lb = f"{pre}/labels/{name}.txt"
        if not os.path.exists(lb):
            n_skip += 1
            continue
        # 空标签文件(整张图都没有有效牌)也跳过, 避免教模型"这里什么都没牌"
        if os.path.getsize(lb) == 0:
            n_skip += 1
            continue
        shutil.copy(p, f"{out}/images/train/r2_{name}.png")
        shutil.copy(lb, f"{out}/labels/train/r2_{name}.txt")
        n_new += 1

    data = {
        "path": os.path.abspath(out),
        "train": "images/train",
        "val": "images/train",
        "names": {i: c for i, c in enumerate(CLASSES)},
    }
    with open(f"{out}/data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

    # 各类实例数统计
    import collections
    cnt = collections.Counter()
    for f in glob.glob(f"{out}/labels/train/*.txt"):
        for line in open(f):
            a = line.split()
            if len(a) == 5:
                cnt[int(a[0])] += 1

    print(f"第一轮 {n_old} 张 + 第二轮 {n_new} 张 (跳过 {n_skip}) = 共 {n_old+n_new} 张")
    print(f"标注总数 {sum(cnt.values())}\n")
    print("各类实例数(升序):")
    for i in sorted(cnt, key=lambda k: cnt[k]):
        print(f"  {CLASSES[i]:<10} {cnt[i]}")
    missing = [CLASSES[i] for i in range(len(CLASSES)) if cnt[i] == 0]
    if missing:
        print(f"\n[!] 完全没有样本的类别: {', '.join(missing)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", default="dataset/yolo_pre")
    ap.add_argument("--out", default="dataset/yolo_merged")
    ap.add_argument("--exclude", default="", help="逗号分隔的图名(不含扩展名), 剔除标错的图")
    args = ap.parse_args()
    main(args.pre, args.out, args.exclude)
