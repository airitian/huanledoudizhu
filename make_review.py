#!/usr/bin/env python3
"""
标注辅助：去掉牌面重复的截图 + 把核对图拼成大图，方便一次看多张。

用法:
  python make_review.py            # 生成 dataset/yolo_review/ 下的拼图和清单
产出:
  review_XX.png   每张拼 4 张核对图(带序号框)
  review_index.txt 拼图里每一行对应哪个原始文件
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, '.')
from label_tool import detect_boxes, RAW, WORK

REVIEW = "dataset/yolo_review"
PER_PAGE = 4


def hand_fingerprint(img):
    """手牌区缩略灰度，用于判断两张图牌面是否相同。"""
    roi = img[690:980, 528:2200]
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (160, 30)).astype(np.float32)


def main():
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(REVIEW, exist_ok=True)
    files = sorted(f for f in os.listdir(RAW) if f.startswith('hand_') and f.endswith('.png'))
    if not files:
        print("yolo_raw 里还没有采集图")
        return

    # 1) 去重：只保留牌面明显不同的截图
    kept, fps = [], []
    for fn in files:
        img = cv2.imread(os.path.join(RAW, fn))
        if img is None:
            continue
        fp = hand_fingerprint(img)
        if fps and min(float(np.mean((fp - x) ** 2)) for x in fps) < 40:
            continue  # 与已有牌面几乎一样
        kept.append(fn)
        fps.append(fp)
    print(f"原始 {len(files)} 张 -> 去重后 {len(kept)} 张")

    # 2) 生成核对图（自动框 + 自动红黑 + 序号）
    crops = []
    for fn in kept:
        img = cv2.imread(os.path.join(RAW, fn))
        boxes = detect_boxes(img)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        d = ImageDraw.Draw(im)
        for i, (x1, y1, x2, y2, is_red) in enumerate(boxes):
            col = (255, 60, 60) if is_red else (60, 60, 255)
            d.rectangle([x1, y1, x2, y2], outline=col, width=3)
            d.text((x1, y1 - 28), str(i + 1), fill=(255, 255, 0))
        im.crop((500, 640, 2220, 990)).save(os.path.join(WORK, "check_" + fn))
        crops.append((fn, len(boxes), Image.open(os.path.join(WORK, "check_" + fn))))

    # 3) 分页拼图，每张图顶部标注文件名
    index_lines = []
    for page in range((len(crops) + PER_PAGE - 1) // PER_PAGE):
        part = crops[page * PER_PAGE:(page + 1) * PER_PAGE]
        W = max(c[2].width for c in part)
        H = sum(c[2].height + 34 for c in part)
        canvas = Image.new('RGB', (W, H), 'white')
        d = ImageDraw.Draw(canvas)
        y = 0
        for fn, nbox, im in part:
            d.text((6, y + 6), f"{fn}   ({nbox} 框)", fill=(0, 0, 0))
            y += 34
            canvas.paste(im, (0, y))
            y += im.height
        out = os.path.join(REVIEW, f"review_{page:02d}.png")
        canvas.save(out)
        for fn, nbox, _ in part:
            index_lines.append(f"review_{page:02d}.png | {fn} | {nbox}")
        print(f"  拼图 {out}  ({len(part)} 张)")
    with open(os.path.join(REVIEW, 'index.txt'), 'w', encoding='utf-8') as f:
        f.write("\n".join(index_lines) + "\n")
    print(f"完成：{len(crops)} 张核对图，{(len(crops)+PER_PAGE-1)//PER_PAGE} 张拼图 -> {REVIEW}/")


if __name__ == '__main__':
    main()
