#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""标定探针: 开一局并开托管, 连续存帧, 用来实测各阶段 UI 位置。

要标定的项 (config/regions.yaml 里仍为 null):
  my_played            自己打出的牌落在哪
  opp_landlord_badge   对手地主标识
  btn_doubling         加倍阶段按钮区
  btn_continue         结算页继续按钮 (已知, 复核用)

为什么开托管: 托管会自己完成叫牌/加倍/出牌, 我们只负责存帧, 不会因为缺按钮模板
卡在某个阶段; 存完手动关掉托管即可。

用法:
  python probe_states.py --sec 45
"""
import argparse
import os
import subprocess
import time

import cv2
import numpy as np

ADB = "adb"
OUT = "logs/calib"
TPL_DIR = "vision/templates/buttons"
HOST_REGION = (2060, 0, 2200, 120)
HOST_TAP = (2130, 50)


def cap():
    data = subprocess.check_output([ADB, "exec-out", "screencap", "-p"], stderr=subprocess.DEVNULL)
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def tap(x, y):
    subprocess.run([ADB, "shell", "input", "tap", str(int(x)), str(int(y))],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def find(img, tpl, conf=0.75, region=None):
    if tpl is None:
        return None
    x0, y0 = 0, 0
    src = img
    if region:
        x0, y0 = region[0], region[1]
        src = img[region[1]:region[3], region[0]:region[2]]
        if src.size == 0:
            return None
    res = cv2.matchTemplate(src, tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    if mx < conf:
        return None
    return (x0 + loc[0] + tpl.shape[1] // 2, y0 + loc[1] + tpl.shape[0] // 2)


def host_state(img, tpls):
    x0, y0, x1, y1 = HOST_REGION
    src = img[y0:y1, x0:x1]
    best_score, best_key = 0.0, None
    for key in ("host_off", "host_on"):
        tpl = tpls.get(key)
        if tpl is None or src.shape[0] < tpl.shape[0] or src.shape[1] < tpl.shape[1]:
            continue
        res = cv2.matchTemplate(src, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, _ = cv2.minMaxLoc(res)
        if mx > best_score:
            best_score, best_key = mx, key
    if best_key is None or best_score < 0.85:
        return None
    return "off" if best_key == "host_off" else "on"


def fingerprint(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (240, 108)).astype(np.float32)


def main(sec):
    os.makedirs(OUT, exist_ok=True)
    keys = ["continue", "start", "close_x", "awesome", "host_off", "host_on"]
    tpls = {k: cv2.imread(f"{TPL_DIR}/{k}.png") for k in keys}

    saved = 0
    last_fp = None
    t0 = time.time()
    last_host_tap = 0.0
    print(f"开始存帧 {sec} 秒 -> {OUT}/", flush=True)

    while time.time() - t0 < sec:
        img = cap()
        fp = fingerprint(img)

        # 画面明显变化才存, 避免一堆重复帧
        if last_fp is None or float(np.mean((fp - last_fp) ** 2)) > 25.0:
            fn = f"{OUT}/f_{int(time.time() - t0):03d}_{saved:03d}.png"
            cv2.imwrite(fn, img)
            saved += 1
            last_fp = fp
            print(f"  存 {os.path.basename(fn)}", flush=True)

        # 推进: 关弹窗 -> 开局/继续 -> 开托管
        c = find(img, tpls["close_x"], conf=0.80)
        if c:
            tap(*c)
            print(f"  [弹窗] 关闭 at {c}", flush=True)
            time.sleep(1.0)
            continue

        st = host_state(img, tpls)
        if st == "off" and time.time() - last_host_tap > 8:
            tap(*HOST_TAP)
            last_host_tap = time.time()
            print("  [托管] 开启", flush=True)
            time.sleep(1.2)
            continue

        for name in ("continue", "start", "awesome"):
            p = find(img, tpls[name], conf=0.80 if name == "awesome" else 0.75)
            if p:
                tap(*p)
                print(f"  [{name}] 点击 at {p}", flush=True)
                time.sleep(1.5)
                break

        time.sleep(0.3)

    print(f"\n完成: {saved} 帧 -> {OUT}/", flush=True)
    print("记得手动关掉托管 (或再跑一次本脚本时它会自动点开/关)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", type=int, default=45)
    args = ap.parse_args()
    main(args.sec)
