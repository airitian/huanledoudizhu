"""阶段一连通性、触控权限与高速取帧红线验收脚本 (方案第 13、19、27 页)。

验收标准:
1. ADB 可见设备并打印分辨率、自动识别有效游戏画布 (剔除刘海/黑边)。
2. 连续 100 次取帧失败率 0%，单帧平均耗时 < 300ms (超线提示切 scrcpy/minicap 流式，目标 < 50ms)。
3. 实机抖动点击中心一次，确认 Android 14+ 触控未被静默拦截。
4. 打印当前 regions.yaml 尚未标定的 TBD 项清单。
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from device.adb_client import AdbDeviceClient
from device.screen_capture import ScreenCapture
from utils.config_loader import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="阶段一设备连通性与取帧红线验收")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--frames", type=int, default=100, help="连续取帧测速次数 (阶段一红线为 100)")
    parser.add_argument("--skip-click", action="store_true", help="跳过中心点击测试")
    args = parser.parse_args()

    cfg = load_config(args.config_dir)
    devices = AdbDeviceClient.list_adb_devices()
    print(f"[1/4] ADB 在线设备: {devices}")

    client = AdbDeviceClient(cfg.device)
    info = client.connect()
    print(
        f"[2/4] 设备已连接: {info.get('displayWidth')}x{info.get('displayHeight')} | "
        f"有效游戏画布: ({client.canvas.x1},{client.canvas.y1})-({client.canvas.x2},{client.canvas.y2})"
    )

    cap = ScreenCapture(client, cfg.device.get("capture", {}))
    backend = cap.start()
    print(f"[3/4] 启用采集后端: {backend} (u2 初始测速={cap.measured_u2_ms})")

    failures = 0
    latencies = []
    sample_saved = False
    try:
        for i in range(args.frames):
            t0 = time.monotonic()
            frame, age_ms = cap.latest()
            dt_ms = (time.monotonic() - t0) * 1000.0
            if frame is None:
                failures += 1
            else:
                latencies.append(dt_ms if backend == "u2_screenshot" else age_ms)
                if not sample_saved:
                    out = Path("logs/verify_sample.png")
                    out.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out), frame)
                    sample_saved = True
    finally:
        cap.stop()

    avg_ms = sum(latencies) / max(1, len(latencies))
    max_ms = max(latencies) if latencies else 0.0
    fail_rate = failures / max(1, args.frames)
    print(f"      连续 {args.frames} 帧测速: 失败={failures} ({fail_rate*100:.1f}%), 平均={avg_ms:.1f}ms, 最大={max_ms:.1f}ms")

    red_line = float(cfg.device.get("capture", {}).get("max_frame_ms", 300.0))
    if failures > 0 or avg_ms > red_line:
        print(f"      [未达标] 需满足失败率 0% 且均值 < {red_line:.0f}ms (请切 scrcpy/minicap 流式取帧)")
    else:
        print("      [达标] 取帧稳定性与时延通过红线!")

    if not args.skip_click:
        tx, ty = client.jitter_click_norm(0.5, 0.5)
        print(f"[4/4] 已执行中心抖动点击 ({tx}, {ty})，请肉眼确认手机有响应 (若无响应请开启「USB调试(安全设置)」)。")

    tbd = cfg.regions.list_tbd()
    print(f"[TBD 清单] 剩余 {len(tbd)} 项待补采: {tbd}")


if __name__ == "__main__":
    main()
