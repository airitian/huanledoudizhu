#!/usr/bin/env python3
"""补采训练截图（第二轮）—— 边抓边统计每种牌已见多少次，稀缺牌优先保留。

与 collect_dataset.py 的区别:
  1. 用现有 YOLO 权重(低阈值)实时认出当前帧有哪些牌，统计各牌已见次数；
  2. 含稀缺牌的帧放宽去重条件优先保存（普通帧仍按指纹去重，避免一堆重复图）；
  3. 每存一张就打印"还缺哪些牌"，抓够随时可以停。

为什么需要: 第一轮 60 张图里 9_red 只有 2 个实例、小王 3 个且模型完全认不出，
模型对稀缺牌"见过但没学会"，必须补真实样本（复制旧图无效，已验证）。

用法:
  python collect_v2.py --count 150
  python collect_v2.py --count 150 --target 60     # 每类目标实例数
"""
import argparse
import collections
import glob
import os
import subprocess
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, '.')
from label_tool import detect_boxes

ADB = "adb"
OUT = "dataset/yolo_raw2"
TPL_DIR = "vision/templates/buttons"
WEIGHTS = "models/yolo_cards_28.pt"

# 第一轮数据集里各牌的实例数(用于判断谁稀缺)
ROUND1 = {
    "K_black": 86, "10_red": 65, "Q_red": 62, "6_red": 58, "5_red": 48,
    "7_black": 45, "K_red": 45, "Q_black": 44, "8_red": 42, "J_red": 37,
    "A_black": 34, "A_red": 34, "4_red": 33, "9_black": 27, "2_black": 26,
    "10_black": 26, "2_red": 23, "8_black": 22, "3_black": 14, "BJ": 12,
    "J_black": 11, "7_red": 8, "5_black": 7, "6_black": 5, "3_red": 3,
    "4_black": 3, "SJ": 3, "9_red": 2,
}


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
    return {k: cv2.imread(f"{TPL_DIR}/{k}.png")
            for k in ["continue", "unhost", "start", "close_x", "awesome"]}


def fingerprint(img):
    roi = img[690:980, 528:2200]
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (160, 30)).astype(np.float32)


def is_hand_screen(img, boxes):
    """真手牌画面: 角标框间距恒为85px、牌面浅色、框里有墨迹。

    深色占比是关键判据: 真实牌角有黑色数字/花色(实测 0.13~0.23),
    而任务/活动界面的半透明背景里几乎没有纯黑像素(实测 0.000) ——
    第一轮补采时这类界面曾被误判成手牌存下来(hand_000/hand_001)。
    """
    if not (12 <= len(boxes) <= 22):
        return False
    xs = [b[0] for b in boxes]
    d = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
    if abs(float(np.median(d)) - 85) > 3:
        return False
    light, ink, dark = [], [], []
    for (x1, y1, x2, y2, _) in boxes:
        p = img[y1:y2, x1:x2]
        light.append(((p[:, :, 0] > 180) & (p[:, :, 1] > 180) & (p[:, :, 2] > 180)).mean())
        ink.append((cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) < 200).sum())
        dark.append((cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) < 90).mean())
    if float(np.median(dark)) < 0.05:
        return False
    return float(np.mean(light)) > 0.33 and float(np.median(ink)) > 1500


def main(count, target, max_min):
    from ultralytics import YOLO
    os.makedirs(OUT, exist_ok=True)
    model = YOLO(WEIGHTS)
    names = model.names
    tpls = load()

    # 续采: 已有图片不覆盖, 从最大编号之后接着存
    existing = sorted(glob.glob(f"{OUT}/hand_*.png"))
    start_no = 0
    if existing:
        nums = [int(os.path.basename(p)[5:8]) for p in existing
                if os.path.basename(p)[5:8].isdigit()]
        start_no = (max(nums) + 1) if nums else 0
        print(f"检测到已有 {len(existing)} 张, 从 hand_{start_no:03d} 继续\n", flush=True)

    seen = collections.Counter()      # 本轮各牌已见实例数
    saved = 0
    recent_fp = []
    t0 = time.time()
    last_save = time.time()
    popup_closed = 0
    print(f"开始补采 {count} 张 -> {OUT}/  (每类目标 {target} 个实例)", flush=True)
    print("稀缺牌优先保留；抓够随时可 Ctrl+C 停止\n", flush=True)

    while saved < count and time.time() - t0 < max_min * 60:
        img = cap()
        boxes = detect_boxes(img)

        # 活动弹窗优先关闭 (实测正常画面该模板得分仅 0.52~0.55, 弹窗 0.95+, 阈值 0.80 安全)
        cx = find(img, tpls["close_x"], conf=0.80)
        if cx and not is_hand_screen(img, boxes):
            tap(*cx)
            popup_closed += 1
            print(f"  [弹窗] 已关闭第 {popup_closed} 个弹窗 at {cx}", flush=True)
            time.sleep(1.2)
            continue

        if is_hand_screen(img, boxes):
            # 低阈值识别本帧有哪些牌(误报可接受, 只用于"优先保存"和统计)
            r = model.predict(img, conf=0.06, imgsz=1280, verbose=False)[0]
            cards = [names[int(b.cls[0])] for b in r.boxes
                     if 0.6 <= float(b.xywhn[0][1]) <= 0.91]
            for c in cards:
                seen[c] += 1

            # 是否有牌还没攒够
            short = [c for c in set(cards)
                     if ROUND1.get(c, 0) + seen[c] < target]
            fp = fingerprint(img)
            dup_tol = 60 if short else 8     # 含稀缺牌时放宽去重
            dup = any(float(np.mean((fp - x) ** 2)) < dup_tol for x in recent_fp)
            if not dup:
                fn = f"{OUT}/hand_{start_no + saved:03d}.png"
                cv2.imwrite(fn, img)
                saved += 1
                last_save = time.time()
                recent_fp.append(fp)
                if len(recent_fp) > 12:
                    recent_fp.pop(0)
                need = sorted([c for c in ROUND1 if ROUND1[c] + seen[c] < target],
                              key=lambda c: ROUND1[c] + seen[c])
                print(f"  [{saved}/{count}] {os.path.basename(fn)} "
                      f"含稀缺牌 {len(short)} 种 | 还缺: "
                      f"{', '.join(f'{c}({ROUND1[c]+seen[c]})' for c in need[:6])}", flush=True)
            time.sleep(0.35)
            continue

        det = {k: find(img, t) for k, t in tpls.items()}
        # awesome 单独用 0.80: 默认 0.72 会在正常手牌画面误触发(实测最高 0.731)
        det["awesome"] = find(img, tpls["awesome"], conf=0.80)
        # awesome = 结算奖励弹窗的"太棒了"按钮。该弹窗里的"继续游戏"是灰色未激活态,
        # 点它没反应(实测卡住 43 秒), 必须先点"太棒了"。
        if det["unhost"]:
            tap(*det["unhost"])
            time.sleep(0.5)
        elif det["awesome"]:
            tap(*det["awesome"])
            print(f"  [结算] 已点太棒了 at {det['awesome']}", flush=True)
            time.sleep(1.5)
        elif det["continue"]:
            tap(*det["continue"])
            time.sleep(1.5)
        elif det["start"]:
            tap(*det["start"])
            time.sleep(2.0)
        else:
            time.sleep(0.3)

        # 卡住告警: 40 秒没存到图就把现场存下来, 方便事后看卡在哪
        if time.time() - last_save > 40:
            cv2.imwrite("logs/collect_stuck.png", img)
            print(f"  [告警] 已 {int(time.time()-last_save)} 秒没存到新图, "
                  f"现场存 logs/collect_stuck.png (角标框 {len(boxes)})", flush=True)
            last_save = time.time()

    print(f"\n采集完成：{saved} 张", flush=True)
    print("\n=== 本轮各牌新增实例数 ===", flush=True)
    for c in sorted(ROUND1, key=lambda c: ROUND1[c] + seen[c]):
        tot = ROUND1[c] + seen[c]
        flag = "" if tot >= target else "  <- 仍不足"
        print(f"  {c:<10} 原 {ROUND1[c]:3d} + 新 {seen[c]:3d} = {tot:3d}{flag}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=150)
    ap.add_argument("--target", type=int, default=60, help="每类目标实例数")
    ap.add_argument("--max-min", type=int, default=40, help="最长采集分钟数")
    args = ap.parse_args()
    main(args.count, args.target, args.max_min)
