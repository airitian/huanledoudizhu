#!/usr/bin/env python3
"""
批量采集游戏截图用于 YOLO 训练 —— 自动开局、看见清晰手牌就抓拍。

判断"该不该截图"不看按钮：只要手牌区能稳定检测出 12~22 个角标框就存图。
按钮只用来推进流程（结算页点继续、托管时取消），因为按钮上叠倒计时数字、模板不稳。

用法:
  python collect_dataset.py --count 60      # 采集60张，存到 dataset/yolo_raw/
"""
import argparse
import os
import subprocess
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, '.')
from label_tool import detect_boxes

ADB = "adb"
OUT = "dataset/yolo_raw"
TPL_DIR = "vision/templates/buttons"


def cap():
    data = subprocess.check_output([ADB, "exec-out", "screencap", "-p"], stderr=subprocess.DEVNULL)
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def tap(x, y):
    subprocess.run([ADB, "shell", "input", "tap", str(int(x)), str(int(y))],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def find(img, tpl, conf=0.72):
    if tpl is None:
        return None
    res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    return (loc[0] + tpl.shape[1] // 2, loc[1] + tpl.shape[0] // 2) if mx >= conf else None


def load():
    return {k: cv2.imread(f"{TPL_DIR}/{k}.png") for k in ["continue", "unhost", "start"]}


def fingerprint(img):
    roi = img[690:980, 528:2200]
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (160, 30)).astype(np.float32)


def is_hand_screen(img, boxes):
    """真手牌画面: 角标框间距恒为85px、牌面浅色、框里有墨迹(数字+花色)。
    结算页/活动弹窗的竖条纹会被 detect_boxes 误检成框，但间距不是85、背景也不对。"""
    if not (12 <= len(boxes) <= 22):
        return False
    xs = [b[0] for b in boxes]
    d = [xs[i+1] - xs[i] for i in range(len(xs) - 1)]
    if abs(float(np.median(d)) - 85) > 3:
        return False
    light, ink = [], []
    for (x1, y1, x2, y2, _) in boxes:
        p = img[y1:y2, x1:x2]
        light.append(((p[:, :, 0] > 180) & (p[:, :, 1] > 180) & (p[:, :, 2] > 180)).mean())
        ink.append((cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) < 200).sum())
    return float(np.mean(light)) > 0.33 and float(np.median(ink)) > 1500


def main(count):
    os.makedirs(OUT, exist_ok=True)
    tpls = load()
    saved = 0
    recent_fp = []          # 最近若干张牌面指纹，用于去重
    t0 = time.time()
    print(f"开始采集 {count} 张 -> {OUT}/", flush=True)

    while saved < count and time.time() - t0 < 900:  # 最多15分钟
        img = cap()
        boxes = detect_boxes(img)
        nbox = len(boxes)

        # 手牌清晰可见 -> 存图
        if is_hand_screen(img, boxes):
            fp = fingerprint(img)
            dup = any(float(np.mean((fp - x) ** 2)) < 60 for x in recent_fp)
            if not dup:
                fn = f"{OUT}/hand_{saved:03d}.png"
                cv2.imwrite(fn, img)
                saved += 1
                recent_fp.append(fp)
                if len(recent_fp) > 12:
                    recent_fp.pop(0)
                print(f"  [{saved}/{count}] 存 {fn} (框{nbox})", flush=True)
            time.sleep(0.35)
            continue

        det = {k: find(img, t) for k, t in tpls.items()}
        # 托管 -> 取消
        if det["unhost"]:
            tap(*det["unhost"])
            time.sleep(0.5)
        # 结算页 -> 继续游戏开新局
        elif det["continue"]:
            tap(*det["continue"])
            time.sleep(1.5)
        # 选场大厅 -> 开始游戏
        elif det["start"]:
            tap(*det["start"])
            time.sleep(2.0)
        else:
            time.sleep(0.3)

    print(f"采集完成：{saved} 张", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=60)
    args = ap.parse_args()
    main(args.count)
