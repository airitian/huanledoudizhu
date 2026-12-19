#!/usr/bin/env python3
"""
高速自动斗地主 —— 不经过看图思考，模板匹配定位按钮 + 快速点击，全流程自动。

阶段自动推进：
  结算页 -> 点"继续游戏"开新局
  叫地主 -> 点"叫地主"(争主动权)
  加倍   -> 点"不加倍"(保守) 或由计时器自动跳过
  出牌   -> 点"提示"让游戏选牌 -> 检测是否选中 -> 点"出牌"/"不出"

用法:
  python auto_play.py --verify                 # 只截一帧验证按钮匹配，不点击
  python auto_play.py --max-sec 300            # 真正接管5分钟
"""
import argparse
import subprocess
import time

import cv2
import numpy as np

ADB = "adb"
TPL_DIR = "vision/templates/buttons"
LOG = "logs/auto_play.log"

# 各阶段按钮模板
TPL_FILES = {
    "play": "play.png",        # 出牌
    "pass": "pass.png",        # 不出
    "hint": "hint.png",        # 提示
    "call": "call.png",        # 叫地主
    "continue": "continue.png",# 继续游戏(结算页)
    "unhost": "unhost.png",    # 取消托管(托管中)
}


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def cap():
    data = subprocess.check_output(
        [ADB, "exec-out", "screencap", "-p"], stderr=subprocess.DEVNULL
    )
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def tap(x, y):
    subprocess.run(
        [ADB, "shell", "input", "tap", str(int(x)), str(int(y))],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def load_tpls():
    t = {}
    for k, f in TPL_FILES.items():
        t[k] = cv2.imread(f"{TPL_DIR}/{f}")
    return t


def find(img, tpl, conf):
    if tpl is None:
        return None, 0.0
    res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    if mx < conf:
        return None, mx
    return (loc[0] + tpl.shape[1] // 2, loc[1] + tpl.shape[0] // 2), mx


def hand_diff(a, b):
    """提示前后手牌区像素变化 -> 是否选中了牌"""
    x1, y1, x2, y2 = 500, 640, 2220, 1000
    ga = cv2.cvtColor(a[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return int((cv2.absdiff(ga, gb) > 30).sum())


def verify(tpls, conf):
    img = cap()
    log(f"帧尺寸 {img.shape}")
    for k, t in tpls.items():
        pos, c = find(img, t, conf)
        log(f"  {k:9s} conf={c:.3f} pos={pos}")
    log("verify 完成(未点击)")


def run(tpls, conf, max_sec, diff_thr, cooldown):
    log(f"=== 接管开始 最长{max_sec}s 阈值{conf} ===")
    t0 = time.time()
    last_play = 0.0
    rounds = 0
    n_play = n_pass = n_call = n_cont = n_unhost = 0

    while time.time() - t0 < max_sec:
        rounds += 1
        img = cap()
        det = {k: find(img, t, conf)[0] for k, t in tpls.items()}

        # 优先级1(最高): 托管中 -> 立刻取消托管，恢复手动控制
        if det["unhost"]:
            log(f"#{rounds} 检测到托管 -> 取消托管 @{det['unhost']}")
            tap(*det["unhost"])
            n_unhost += 1
            last_play = 0.0  # 取消托管后允许立刻出牌
            time.sleep(0.5)

        # 优先级2: 出牌回合(有 play 即可，pass/hint 可选)
        elif det["play"]:
            if time.time() - last_play < cooldown:
                time.sleep(0.12)
                continue
            log(f"#{rounds} 出牌回合 -> 提示 (按钮={[k for k,v in det.items() if v]})")
            # 提示按钮可能没匹配到，用相对位置推算：hint 在 play 左边约 305px
            hint_pos = det["hint"] or (det["play"][0] - 305, det["play"][1])
            tap(*hint_pos)
            time.sleep(0.3)
            img2 = cap()
            d = hand_diff(img, img2)
            if d >= diff_thr and det["pass"]:
                log(f"  选中牌(差{d}) -> 出牌 @{det['play']}")
                tap(*det["play"])
                n_play += 1
            elif det["pass"]:
                log(f"  无牌可出(差{d}) -> 不出 @{det['pass']}")
                tap(*det["pass"])
                n_pass += 1
            else:
                # 只有孤立 play（地主首出的"明牌+出牌"，或误匹配到牌面）——不点，避免误操作
                log(f"  仅play无pass(差{d}) -> 跳过(避免误点) btn=@{det['play']}")
            last_play = time.time()
            time.sleep(0.4)

        # 优先级3: 叫地主阶段
        elif det["call"]:
            log(f"#{rounds} 叫地主阶段 -> 叫地主 @{det['call']}")
            tap(*det["call"])
            n_call += 1
            time.sleep(0.6)

        # 优先级4: 结算页 -> 继续游戏
        elif det["continue"]:
            log(f"#{rounds} 结算页 -> 继续游戏 @{det['continue']}")
            tap(*det["continue"])
            n_cont += 1
            time.sleep(1.0)

        else:
            if rounds % 24 == 0:
                log(f"等待中... 检出={[k for k,v in det.items() if v]}")
            time.sleep(0.2)

    log(f"=== 结束 轮次{rounds} 出牌{n_play} 不出{n_pass} 叫地主{n_call} 继续{n_cont} 取消托管{n_unhost} ===")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--max-sec", type=int, default=300)
    ap.add_argument("--conf", type=float, default=0.82)
    ap.add_argument("--diff-thr", type=int, default=1500)
    ap.add_argument("--cooldown", type=float, default=1.2)
    args = ap.parse_args()

    tpls = load_tpls()
    if args.verify:
        verify(tpls, args.conf)
    else:
        run(tpls, args.conf, args.max_sec, args.diff_thr, args.cooldown)
