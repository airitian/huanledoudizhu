#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""补采出牌区训练截图 —— 自动打牌推进对局, 专门抓"出牌区有牌"的稳定帧。

背景: 现有全部训练数据 (825 框人工 + 2691 框合并集) 标注的都是手牌带, 没有一张
出牌区的牌, 所以模型在出牌区只能检出约 1/3 (实测 12 张图 55 张牌只检出 18 张)。

本脚本与 collect_v2.py 的区别:
  1. 不要求是"手牌画面", 只看出牌带 (左右两家出牌区) 里有没有牌;
  2. 要求连续两帧出牌带几乎不变才存 —— 避开发牌/出牌动画的中间帧
     (中间帧里牌是斜的/半透明的, 标出来会污染训练集);
  3. 自动推进对局 (提示→出牌 / 不出 / 叫牌 / 继续), 保证持续产生对手出牌画面。

用法:
  python collect_played.py --count 120
  python collect_played.py --count 120 --max-min 30
  python collect_played.py --count 120 --host      # 靠"托管"自动打, 只负责抓帧(推荐)

为什么加 --host:
  欢乐斗地主除了"叫/不叫", 还有"抢/不抢""加倍/不加倍"等阶段, 现有按钮模板只覆盖
  叫牌, 匹配不上就只能干等系统超时自动过牌 (实测 14 分钟只存到 11 张)。
  开局后点一次右上角"托管", 游戏自己把叫牌/出牌全打完, 脚本只负责抓帧和点结算,
  抓帧效率高得多。托管按钮用模板匹配判断"是否还处于未托管状态", 点过之后图标
  变了就不再点, 不会误取消托管。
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

ADB = "adb"
OUT = "dataset/played_raw"
TPL_DIR = "vision/templates/buttons"

# 左右出牌区合并后的横带 (像素)。比 ROI 略放宽: 实测手牌多的对局里
# 左家出牌会顶到 x<744 (hand_066), 放宽到 660 免得切掉最左边的牌。
BAND = (660, 235, 1740, 460)

# 右上角"托管"按钮所在区域 (对局中才出现; 大厅/结算界面该位置是别的图标)
HOST_REGION = (2060, 0, 2200, 120)
# 托管按钮点击位置。实测只有图标区域 (y≈30~55) 能点中, 点文字 (y≈60) 无效,
# 状态不变会被反复重点 —— 所以固定点图标中心。
HOST_TAP = (2130, 50)


def cap():
    data = subprocess.check_output([ADB, "exec-out", "screencap", "-p"], stderr=subprocess.DEVNULL)
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def tap(x, y):
    subprocess.run([ADB, "shell", "input", "tap", str(int(x)), str(int(y))],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def find(img, tpl, conf=0.72, region=None):
    """模板匹配, region=(x1,y1,x2,y2) 时只在该区域内找。"""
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


def load():
    keys = ["continue", "unhost", "start", "close_x", "awesome",
            "hint", "play", "pass", "call", "no_call", "host_off", "host_on"]
    return {k: cv2.imread(f"{TPL_DIR}/{k}.png") for k in keys}


def host_state(img, tpls):
    """判断右上角托管按钮状态: 'off' / 'on' / None(按钮不在, 如大厅或结算界面)。

    关键: 按钮文字在"托管"和"取消托管"之间切换, 机器人图标不变。早期版本用
    "图标+文字"整块做模板, 开着托管时得分仍有 0.85~0.97, 被误判成没开, 于是
    不停重复点, 在开/关之间来回切 —— 只能匹配文字区域才能区分。
    实测两种文字互相得分 0.56, 自身 1.00, 阈值 0.85 分得很开。
    """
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


def band(img):
    x1, y1, x2, y2 = BAND
    return img[y1:y2, x1:x2]


def fingerprint(img):
    g = cv2.cvtColor(band(img), cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (200, 40)).astype(np.float32)


def has_played_cards(model, img):
    """出牌带里是否有牌 —— 直接用 15 类权重裁剪出牌带推理。

    试过用图像统计做判据 (白色占比 / 白色列段 / 纯黑墨迹), 都不行: 城市背景里
    本身就有大片浅色建筑, 194 张图里有牌无牌分不开。模型裁剪推理的检出率高
    (实测 26/26), 用它当判据最稳。
    返回 (是否有牌, 检出张数)。
    """
    x1, y1, x2, y2 = BAND
    band_img = img[y1:y2, x1:x2]
    if band_img.size == 0:
        return False, 0
    r = model.predict(band_img, conf=0.25, imgsz=1280, verbose=False)[0]
    n = len(r.boxes)
    return n > 0, n


def main(count, max_min, per_round, host=False):
    from ultralytics import YOLO
    os.makedirs(OUT, exist_ok=True)
    model = YOLO("models/yolo_cards_15.pt")
    tpls = load()
    missing = [k for k, v in tpls.items() if v is None]
    if missing:
        print(f"[警告] 缺按钮模板: {missing}", flush=True)

    existing = sorted(glob.glob(f"{OUT}/played_*.png"))
    start_no = 0
    if existing:
        nums = [int(os.path.basename(p)[7:10]) for p in existing
                if os.path.basename(p)[7:10].isdigit()]
        start_no = (max(nums) + 1) if nums else 0
        print(f"检测到已有 {len(existing)} 张, 从 played_{start_no:03d} 继续\n", flush=True)

    saved = 0
    round_saved = 0
    recent_fp = []
    prev_fp = None
    stable_hits = 0
    last_save = time.time()
    last_host_tap = 0.0
    t0 = time.time()
    stat = collections.Counter()

    print(f"开始补采出牌区 {count} 张 -> {OUT}/", flush=True)
    print("需要手机已连接并停在游戏大厅/对局中; 抓够随时 Ctrl+C 停止", flush=True)
    if host:
        print("托管模式: 开局后自动点右上角'托管', 由游戏自己打牌, 脚本只抓帧\n", flush=True)
    else:
        print("", flush=True)

    while saved < count and time.time() - t0 < max_min * 60:
        img = cap()

        ok, n_cards = has_played_cards(model, img)
        fp = fingerprint(img)

        if ok:
            # 连续两帧几乎一样才算稳定 (动画中间帧的指纹会明显变化)
            if prev_fp is not None and float(np.mean((fp - prev_fp) ** 2)) < 12.0:
                stable_hits += 1
            else:
                stable_hits = 0
            prev_fp = fp

            if stable_hits >= 1:
                dup = any(float(np.mean((fp - x) ** 2)) < 20.0 for x in recent_fp)
                if not dup and round_saved < per_round:
                    fn = f"{OUT}/played_{start_no + saved:03d}.png"
                    cv2.imwrite(fn, img)
                    saved += 1
                    round_saved += 1
                    last_save = time.time()
                    recent_fp.append(fp)
                    if len(recent_fp) > 40:
                        recent_fp.pop(0)
                    stat['saved'] += 1
                    print(f"  [{saved}/{count}] {os.path.basename(fn)} "
                          f"出牌带检出 {n_cards} 张", flush=True)
                else:
                    stat['dup'] += 1
            time.sleep(0.25)
            continue

        prev_fp = None
        stable_hits = 0
        stat['empty'] += 1

        # 出牌带没牌 -> 推进对局, 让对手继续出牌
        # 活动弹窗优先关 (实测正常画面 close_x 得分仅 0.52~0.55, 弹窗 0.95+)
        c = find(img, tpls["close_x"], conf=0.80)
        if c:
            tap(*c)
            stat['popup'] += 1
            print(f"  [弹窗] 关闭 at {c}", flush=True)
            time.sleep(1.2)
            continue

        # 托管模式: 按钮文字是"托管"才点, 是"取消托管"说明已经开着, 绝不再点
        if host:
            st = host_state(img, tpls)
            if st == "off" and time.time() - last_host_tap > 8:
                tap(*HOST_TAP)
                stat['host'] += 1
                last_host_tap = time.time()
                print(f"  [托管] 开启 at {HOST_TAP}", flush=True)
                time.sleep(1.5)
                continue

        hint = find(img, tpls["hint"], conf=0.75)
        play = find(img, tpls["play"], conf=0.75)
        pas = find(img, tpls["pass"], conf=0.75)

        if hint:
            tap(*hint)
            stat['hint'] += 1
            time.sleep(0.45)
            img2 = cap()
            p2 = find(img2, tpls["play"], conf=0.75)
            if p2:
                tap(*p2)
                stat['play'] += 1
                time.sleep(0.8)
            continue
        if play:
            tap(*play)
            stat['play'] += 1
            time.sleep(0.8)
            continue
        if pas:
            tap(*pas)
            stat['pass'] += 1
            time.sleep(0.6)
            continue

        call = find(img, tpls["call"], conf=0.75)
        no_call = find(img, tpls["no_call"], conf=0.75)
        if call:
            tap(*call)
            stat['call'] += 1
            time.sleep(0.8)
            continue
        if no_call:
            tap(*no_call)
            stat['no_call'] += 1
            time.sleep(0.8)
            continue

        unhost = find(img, tpls["unhost"], conf=0.72)
        awesome = find(img, tpls["awesome"], conf=0.80)   # 0.72 会在正常画面误触发
        cont = find(img, tpls["continue"], conf=0.72)
        start = find(img, tpls["start"], conf=0.72)

        if unhost and not host:
            tap(*unhost)
            stat['unhost'] += 1
            time.sleep(0.5)
        elif awesome:
            tap(*awesome)
            stat['awesome'] += 1
            time.sleep(1.5)
        elif cont:
            tap(*cont)
            stat['continue'] += 1
            round_saved = 0          # 新的一局
            time.sleep(1.5)
        elif start:
            tap(*start)
            stat['start'] += 1
            round_saved = 0
            time.sleep(2.0)
        else:
            time.sleep(0.3)

        if time.time() - last_save > 60:
            os.makedirs("logs", exist_ok=True)
            cv2.imwrite("logs/collect_played_stuck.png", img)
            print(f"  [告警] 已 {int(time.time()-last_save)} 秒没存到新图, "
                  f"现场存 logs/collect_played_stuck.png (出牌带检出 {n_cards} 张)",
                  flush=True)
            last_save = time.time()

    print(f"\n采集完成: {saved} 张 -> {OUT}/", flush=True)
    print("动作统计: " + ", ".join(f"{k}={v}" for k, v in stat.most_common()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--max-min", type=int, default=30, help="最长采集分钟数")
    ap.add_argument("--per-round", type=int, default=12, help="每局最多存几张 (防止一局刷满)")
    ap.add_argument("--host", action="store_true",
                    help="开局后点右上角'托管', 由游戏自动打牌, 脚本只抓帧")
    args = ap.parse_args()
    main(args.count, args.max_min, args.per_round, args.host)
