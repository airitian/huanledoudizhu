"""阶段一连通性、触控权限与高速取帧红线验收脚本 (方案第 13、19、27 页)。

验收标准:
1. ADB 可见设备并打印分辨率、自动识别有效游戏画布 (剔除刘海/黑边)。
2. 连续 100 次取帧失败率 0%，单帧平均耗时 < 300ms (超线提示切 scrcpy/minicap 流式，目标 < 50ms)。
3. 流式取帧 distinct 帧验收 (M23): 在固定 5s 窗口内统计*不同*帧的数量
   (按解码时间计数，内容变化单独统计) 与新帧到达间隔; 窗口内无新帧即判定失败
   (旧版只数 latest() 调用次数, 画面卡住也会"通过")。
4. 触控能力验收 (M23): 默认不再点屏幕中心 (0.5, 0.5) —— 中心可能是
   手牌/按钮区, 误触有风险。默认改为 u2 触控通道检查: 能读到设备信息、
   前台包名与 UI 层级 dump, 即证明触控通道可用, 不实际点击。
   只有显式传 --click-test 时才在画布左上角 (0.01, 0.01) 做一次点击,
   该点位于非交互区 (记牌器/顶部黑边外侧), 并明确提示肉眼确认。

路径口径: config-dir 与采样图路径默认相对仓库根目录解析, 不依赖 CWD。
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import cv2

from device.adb_client import AdbDeviceClient
from device.screen_capture import ScreenCapture
from utils.config_loader import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
# 触控测试安全点: 画布归一化左上角 (非交互区, 记牌器与按钮条之外)
SAFE_CLICK_NORM = (0.01, 0.01)
# 流式 distinct 帧验收窗口 (秒)
STREAM_WINDOW_S = 5.0


def _frame_fingerprint(frame) -> bytes:
    """帧指纹: 降采样后哈希, 内容不变则指纹不变 (用于数 distinct 帧)。"""
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    return hashlib.sha256(small.tobytes()).hexdigest().encode()


def _resolve_config_dir(arg: str) -> str:
    p = Path(arg)
    if p.exists():
        return arg
    rooted = REPO_ROOT / arg
    if rooted.exists():
        return str(rooted)
    return arg


def check_touch_capability(client: AdbDeviceClient) -> bool:
    """u2 触控通道检查 (不实际点击): 读设备信息 + 前台包名 + UI 层级 dump,
    三者都通即认为触控/自动化通道可用。任一失败返回 False 并打印原因。"""
    try:
        driver = client.driver
        if driver is None:
            print("      [触控检查失败] uiautomator2 driver 为空")
            return False
        info = driver.info
        if not info.get("displayWidth"):
            print("      [触控检查失败] driver.info 无分辨率")
            return False
        cur = driver.app_current()
        pkg = cur.get("package") if isinstance(cur, dict) else None
        print(f"      设备信息 OK ({info.get('displayWidth')}x{info.get('displayHeight')}), "
              f"当前前台包: {pkg or '未知'}")
        hierarchy = driver.dump_hierarchy()
        if not hierarchy:
            print("      [触控检查失败] UI 层级 dump 为空, 触控通道可能未就绪")
            return False
        print(f"      UI 层级 dump OK ({len(hierarchy)} 字符), 触控通道可用 (本次未实际点击)")
        return True
    except Exception as exc:
        print(f"      [触控检查失败] {exc}")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="阶段一设备连通性与取帧红线验收")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--frames", type=int, default=100, help="连续取帧测速次数 (阶段一红线为 100)")
    parser.add_argument("--stream-window", type=float, default=STREAM_WINDOW_S,
                        help="流式 distinct 帧验收窗口秒数 (默认 5s)")
    parser.add_argument("--click-test", action="store_true",
                        help="在画布左上角安全点 (0.01, 0.01) 做一次真实点击测试 (默认只做无点击的触控通道检查)")
    args = parser.parse_args()

    cfg = load_config(_resolve_config_dir(args.config_dir))
    if args.frames < 1 or args.stream_window <= 0:
        parser.error("采样数和时间窗口必须为正")
    devices = AdbDeviceClient.list_adb_devices()
    print(f"[1/5] ADB 在线设备: {devices}")

    client = AdbDeviceClient(cfg.device)
    if client.serial and client.serial not in devices:
        print("请连接已授权的手机并开启 USB 调试。")
        return 1
    import uiautomator2 as u2
    device = u2.connect(client.serial) if client.serial else u2.connect()
    if not device.info.get("screenOn") or device.app_current().get("package") != client.app_package:
        print("请解锁手机，打开腾讯欢乐斗地主并停在横屏大厅。")
        return 1
    info = client.connect()
    print(
        f"[2/5] 设备已连接: {info.get('displayWidth')}x{info.get('displayHeight')} | "
        f"有效游戏画布: ({client.canvas.x1},{client.canvas.y1})-({client.canvas.x2},{client.canvas.y2})"
    )

    cap = ScreenCapture(client, cfg.device.get("capture", {}))
    backend = cap.start()
    print(f"[3/5] 启用采集后端: {backend} (u2 初始测速={cap.measured_u2_ms})")

    failures = 0
    latencies = []
    sample_saved = False
    previous_ts = 0.0
    try:
        for i in range(args.frames):
            if backend != "u2_screenshot":
                deadline = time.monotonic() + 1.5
                while cap.frame_timestamp <= previous_ts and time.monotonic() < deadline:
                    time.sleep(0.005)
                if cap.frame_timestamp <= previous_ts:
                    print("      无新视频帧，停止测速")
                    failures += args.frames - i
                    break
            t0 = time.monotonic()
            frame, age_ms = cap.latest()
            previous_ts = cap.frame_timestamp
            dt_ms = (time.monotonic() - t0) * 1000.0
            if frame is None:
                failures += 1
            else:
                latencies.append(dt_ms if backend == "u2_screenshot" else age_ms)
                if not sample_saved:
                    out = REPO_ROOT / "logs/verify_sample.png"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    ok, buf = cv2.imencode(".png", frame)
                    if not ok:
                        raise ValueError("截图编码失败")
                    out.write_bytes(buf.tobytes())
                    sample_saved = True
    finally:
        cap.stop()

    avg_ms = sum(latencies) / max(1, len(latencies))
    max_ms = max(latencies) if latencies else 0.0
    fail_rate = failures / max(1, args.frames)
    metric = "截图耗时" if backend == "u2_screenshot" else "解码后帧龄"
    print(f"      连续 {args.frames} 帧测速 ({metric}): 失败={failures} ({fail_rate*100:.1f}%), 平均={avg_ms:.1f}ms, 最大={max_ms:.1f}ms")

    red_line = float(cfg.device.get("capture", {}).get("max_frame_ms", 300.0))
    latency_ok = failures == 0 and avg_ms <= red_line
    if not latency_ok:
        print(f"      [未达标] 需满足失败率 0% 且均值 < {red_line:.0f}ms (请切 scrcpy/minicap 流式取帧)")
    else:
        print("      [达标] 取帧稳定性与时延通过红线!")

    # [4/5] 流式 distinct 帧验收: 固定窗口内数*新到达*的帧, 画面卡住即失败。
    # "新帧"按后端区分 (只数 latest() 调用次数会在流卡住时误判通过):
    # - scrcpy/minicap 按新帧解码时刻计数，不重复计算缓存帧。
    # - u2_screenshot: 每次 latest() 都是一次真实新截屏, 成功调用即算新帧。
    print(f"[4/5] 流式 distinct 帧验收: {args.stream_window:.0f}s 窗口内统计新到达帧与到达间隔")
    stream_ok = False
    distinct_count = 0
    fp_changes = 0
    intervals: list = []
    max_age_ms = 0.0
    try:
        cap2 = ScreenCapture(client, cfg.device.get("capture", {}))
        backend2 = cap2.start()
        try:
            deadline = time.monotonic() + args.stream_window
            last_fp = None
            last_new_ts = None
            previous_ts = cap2.frame_timestamp
            while time.monotonic() < deadline:
                frame, age_ms = cap2.latest()
                now = time.monotonic()
                if frame is None:
                    time.sleep(0.05)
                    continue
                max_age_ms = max(max_age_ms, age_ms)
                fp = _frame_fingerprint(frame)
                if fp != last_fp:
                    fp_changes += 1
                    last_fp = fp
                if backend2 == "u2_screenshot":
                    is_new = True
                else:
                    ts = cap2.frame_timestamp
                    is_new = ts > previous_ts
                    previous_ts = ts
                if is_new:
                    if last_new_ts is not None:
                        intervals.append(now - last_new_ts)
                    last_new_ts = now
                    distinct_count += 1
                time.sleep(0.05)
        finally:
            cap2.stop()
    except Exception as exc:
        print(f"      [未达标] 流式验收异常: {exc}")
    if distinct_count == 0:
        print(f"      [未达标] {args.stream_window:.0f}s 窗口内无新帧到达 "
              f"(distinct 新帧=0, 内容变化={fp_changes} 次, 最大帧龄={max_age_ms:.0f}ms)")
    else:
        avg_interval = sum(intervals) / len(intervals) if intervals else 0.0
        max_interval = max(intervals) if intervals else 0.0
        print(f"      [达标] 新到达帧={distinct_count}, 内容变化={fp_changes} 次, "
              f"新帧平均间隔={avg_interval*1000:.0f}ms, 最大间隔={max_interval*1000:.0f}ms, "
              f"最大帧龄={max_age_ms:.0f}ms")
        stream_ok = True

    # [5/5] 触控验收: 默认无点击通道检查; --click-test 才点左上角安全点。
    if args.click_test:
        tx, ty = client.jitter_click_norm(*SAFE_CLICK_NORM)
        print(f"[5/5] 已在安全点 {SAFE_CLICK_NORM} 执行抖动点击 ({tx}, {ty}) "
              f"(画布左上角非交互区), 请肉眼确认手机有响应 (若无响应请开启「USB调试(安全设置)」)。")
        touch_ok = True
    else:
        print("[5/5] 触控通道检查 (默认不实际点击; 如需真实点击请加 --click-test):")
        touch_ok = check_touch_capability(client)

    tbd = cfg.regions.list_tbd()
    print(f"[TBD 清单] 剩余 {len(tbd)} 项待补采: {tbd}")

    ok = latency_ok and stream_ok and touch_ok
    print("[总体] " + ("全部通过!" if ok else "未全部通过, 见上方 [未达标]/[失败] 项。"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
