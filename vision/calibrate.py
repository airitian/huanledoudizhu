"""交互式 ROI 标定与模板裁剪工具 (阶段一交付物，用于清零 regions.yaml TBD 清单)。

用法示例:
  1. 补采阶段一 TBD 区域 (连机实时截屏):
     python -m vision.calibrate --tbd my_played
  2. 从已保存的真机截图裁剪 28 类红黑角标/按钮模板:
     python -m vision.calibrate --image dataset/sample.png --crop-template hand_cards/10_red.png
  3. 测量选牌上浮高度 card_selected_offset_y:
     python -m vision.calibrate --measure-offset-y --image dataset/selected.png
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import cv2
import yaml

from device.adb_client import AdbDeviceClient
from utils.config_loader import load_config


def _grab_frame(image_path: str | None, config_dir: str):
    if image_path:
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"无法读取图片: {image_path}")
        return img
    cfg = load_config(config_dir)
    client = AdbDeviceClient(cfg.device)
    client.connect()
    raw = client.raw_screenshot()
    if raw is None:
        raise RuntimeError("实时截屏失败，请检查 ADB 连接与屏幕常亮状态")
    return client.crop_to_canvas(raw)


def _select_norm_box(frame, title: str) -> Tuple[float, float, float, float]:
    h, w = frame.shape[:2]
    rect = cv2.selectROI(title, frame, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    x, y, rw, rh = [int(v) for v in rect]
    if rw <= 0 or rh <= 0:
        raise RuntimeError("未选择有效区域，已取消。")
    return (
        round(x / w, 4),
        round(y / h, 4),
        round((x + rw) / w, 4),
        round((y + rh) / h, 4),
    )


def update_region_yaml(config_dir: str, region_name: str, value) -> None:
    path = Path(config_dir) / "regions.yaml"
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    data.setdefault("regions", {})[region_name] = value
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
    print(f"[已写入] {path} -> regions.{region_name} = {value}")


def main() -> None:
    parser = argparse.ArgumentParser(description="huanledoudizhu 交互式 ROI 标定与模板裁剪工具")
    parser.add_argument("--config-dir", default="config", help="配置目录路径")
    parser.add_argument("--image", default=None, help="离线截图路径 (不填则实时从手机截屏)")
    parser.add_argument("--tbd", default=None, help="标定并回写指定区域名 (如 my_played, btn_unhost, btn_continue)")
    parser.add_argument("--opp-hat", choices=["left", "right"], default=None, help="标定对手地主帽子 (opp_landlord_badge)")
    parser.add_argument("--measure-offset-y", action="store_true", help="框选未上浮与已上浮同排牌顶边差值，写入 card_selected_offset_y")
    parser.add_argument("--crop-template", default=None, help="裁剪模板保存到 vision/templates/<相对路径>")
    args = parser.parse_args()

    frame = _grab_frame(args.image, args.config_dir)
    h, w = frame.shape[:2]
    print(f"画布尺寸: {w}x{h}")

    if args.tbd:
        box = _select_norm_box(frame, f"Select ROI: {args.tbd} (Enter确认, C取消)")
        update_region_yaml(args.config_dir, args.tbd, list(box))
        return

    if args.opp_hat:
        box = _select_norm_box(frame, f"Select opp_landlord_badge.{args.opp_hat}")
        path = Path(args.config_dir) / "regions.yaml"
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        cur = data.setdefault("regions", {}).get("opp_landlord_badge")
        if not isinstance(cur, dict):
            cur = {}
        cur[args.opp_hat] = list(box)
        update_region_yaml(args.config_dir, "opp_landlord_badge", cur)
        return

    if args.measure_offset_y:
        box_a = _select_norm_box(frame, "1/2 框选一张【已选中上浮】手牌顶部")
        box_b = _select_norm_box(frame, "2/2 框选相邻【未选中】手牌顶部")
        offset = round(abs(box_b[1] - box_a[1]), 4)
        update_region_yaml(args.config_dir, "card_selected_offset_y", offset)
        return

    if args.crop_template:
        rect = cv2.selectROI(f"Crop Template: {args.crop_template}", frame, showCrosshair=True, fromCenter=False)
        cv2.destroyAllWindows()
        x, y, rw, rh = [int(v) for v in rect]
        if rw <= 0 or rh <= 0:
            raise RuntimeError("未选择有效裁剪框")
        out_path = Path("vision/templates") / args.crop_template
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), frame[y : y + rh, x : x + rw])
        print(f"[模板已保存] {out_path} ({rw}x{rh})")
        return

    # 默认打印当前 TBD 状态
    cfg = load_config(args.config_dir)
    print("当前尚未标定的 TBD 清单:", cfg.regions.list_tbd())


if __name__ == "__main__":
    main()
