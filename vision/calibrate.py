"""交互式 ROI 标定与模板裁剪工具 (阶段一交付物，用于清零 regions.yaml TBD 清单)。

用法示例:
  1. 补采阶段一 TBD 区域 (连机实时截屏):
     python -m vision.calibrate --tbd my_played
  2. 从已保存的真机截图裁剪 28 类红黑角标/按钮模板:
     python -m vision.calibrate --image dataset/sample.png --crop-template hand_cards/10_red.png
  3. 测量选牌上浮高度 card_selected_offset_y:
     python -m vision.calibrate --measure-offset-y --image dataset/selected.png

M30 说明:
- 回写 regions.yaml 时优先用 ruamel.yaml round-trip (保留原文件注释与顺序);
  未安装 ruamel.yaml 时用手术式文本替换做等价回退 (同样保留注释)。
  ruamel.yaml 是可选依赖: pip install ruamel.yaml (未装也不阻塞本工具)。
- 每次覆盖 regions.yaml 前先写 regions.yaml.bak。
- --tbd 只接受 regions.yaml 里已有的区域名, 未知名字直接报错, 不造 junk key;
  card_selected_offset_y 等标量键拒绝 list/dict 值。
- --crop-template 输出路径锚定到仓库根目录 (不是当前工作目录), 并防路径穿越。
- 无图形界面 (headless) 时 cv2.selectROI 不抛原始 traceback, 而是给明确提示。
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any, Tuple

import cv2
import yaml

from device.adb_client import AdbDeviceClient
from utils.config_loader import load_config

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_ROOT = REPO_ROOT / "vision" / "templates"

# 标量键: 值必须是单个数值, 拒绝 list/dict (曾有人把 [x1,y1,x2,y2] 误写进来)。
SCALAR_REGION_KEYS = {"card_selected_offset_y"}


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


def _select_roi(frame, title: str):
    """cv2.selectROI 的 headless 安全包装: 无 GUI 时给明确提示, 不抛 traceback。"""
    try:
        return cv2.selectROI(title, frame, showCrosshair=True, fromCenter=False)
    except cv2.error as exc:
        raise RuntimeError(
            "cv2.selectROI 无法打开选框窗口: 当前环境没有图形界面 (headless, 无 DISPLAY)。"
            "请在有显示器的机器上运行, 或改用 --image 离线截图 + 已知坐标手工写入 regions.yaml。"
            f"原始错误: {exc}"
        ) from exc


def _select_norm_box(frame, title: str) -> Tuple[float, float, float, float]:
    h, w = frame.shape[:2]
    rect = _select_roi(frame, title)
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


def _validate_region_value(region_name: str, value: Any) -> None:
    """校验回写值类型: 标量键拒绝 list/dict; 框值必须是 4 元归一化坐标;
    opp_landlord_badge 的 dict 值里每个分量也必须是 4 元框。"""
    if region_name in SCALAR_REGION_KEYS:
        if isinstance(value, (list, dict)):
            raise ValueError(
                f"区域 '{region_name}' 是标量 (数值), 不能写入 {type(value).__name__}: {value!r}。"
                "请传入单个数字 (如 0.035)。"
            )
        if not isinstance(value, (int, float)):
            raise ValueError(f"区域 '{region_name}' 必须是数值, 当前为: {value!r}")
        return
    if isinstance(value, dict):
        for sub, sub_val in value.items():
            _validate_box_value(f"{region_name}.{sub}", sub_val)
        return
    if isinstance(value, list):
        _validate_box_value(region_name, value)
        return
    # None 表示恢复为 TBD: 允许 (显式清空)。
    if value is not None:
        raise ValueError(f"区域 '{region_name}' 的值类型不支持: {value!r}")


def _validate_box_value(name: str, value: Any) -> None:
    if not (isinstance(value, (list, tuple)) and len(value) == 4):
        raise ValueError(f"区域 '{name}' 必须为 4 元归一化坐标 [x1, y1, x2, y2], 当前为: {value!r}")
    try:
        x1, y1, x2, y2 = [float(v) for v in value]
    except (TypeError, ValueError):
        raise ValueError(f"区域 '{name}' 含非数值坐标: {value!r}")
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(f"区域 '{name}' 坐标越界或倒置: {[x1, y1, x2, y2]}")


def _backup(path: Path) -> Path:
    """覆盖前先写 .bak (regions.yaml -> regions.yaml.bak), 出错可回滚。"""
    bak = path.with_suffix(path.suffix + ".bak")
    shutil.copy2(path, bak)
    return bak


def _render_value_yaml(value: Any, indent: int) -> list[str]:
    """把值渲染成若干行 YAML 文本 (用于手术式替换的回退路径)。
    用 flow 风格 (如 [0.1, 0.2, 0.3, 0.4]), 与 regions.yaml 现有写法一致,
    且恒为单行, 回写后仍可被 yaml.safe_load 正常解析。"""
    text = yaml.safe_dump(value, allow_unicode=True, sort_keys=False, default_flow_style=True)
    lines = [ln for ln in text.rstrip("\n").split("\n")]
    pad = " " * indent
    return [pad + ln if ln.strip() else ln for ln in lines]


def _surgical_update_text(text: str, region_name: str, value: Any) -> str:
    """手术式文本替换: 只改 regions: 节下目标键的值行 (及所属嵌套块),
    其余行 (含全部注释与顺序) 原样保留。"""
    lines = text.split("\n")
    regions_idx = next(
        (i for i, ln in enumerate(lines) if ln.strip() == "regions:" or ln.startswith("regions:")),
        None,
    )
    if regions_idx is None:
        raise ValueError("regions.yaml 里找不到顶层 'regions:' 节, 无法回写")
    key_indent = None
    key_idx = None
    for i in range(regions_idx + 1, len(lines)):
        ln = lines[i]
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        indent = len(ln) - len(ln.lstrip())
        if indent == 0 and not ln.startswith(" "):
            break  # 已出 regions 节
        if indent <= 2 and ln.strip().startswith(f"{region_name}:"):
            key_indent = indent
            key_idx = i
            break
    new_lines = _render_value_yaml(value, 0)
    if key_idx is None:
        # 键不存在: 插到 regions: 节的末尾 (最后一个属于该节的行之后)。
        insert_at = regions_idx + 1
        for i in range(regions_idx + 1, len(lines)):
            ln = lines[i]
            if ln.strip() and not ln.lstrip().startswith("#") and (len(ln) - len(ln.lstrip())) == 0:
                break
            insert_at = i + 1
        indent = " " * 2
        if len(new_lines) == 1:
            rendered = [f"{indent}{region_name}: {new_lines[0].strip()}"]
        else:
            rendered = [f"{indent}{region_name}:"] + [" " * 2 + ln for ln in new_lines]
        return "\n".join(lines[:insert_at] + rendered + lines[insert_at:])
    assert key_indent is not None
    indent = " " * key_indent
    if len(new_lines) == 1:
        replacement = [f"{indent}{region_name}: {new_lines[0].strip()}"]
    else:
        replacement = [f"{indent}{region_name}:"] + [" " * key_indent + ln for ln in new_lines]
    # 删掉旧值所属的嵌套块 (缩进大于该键的行)。
    end = key_idx + 1
    while end < len(lines):
        ln = lines[end]
        if not ln.strip():
            end += 1
            continue
        if (len(ln) - len(ln.lstrip())) > key_indent:
            end += 1
            continue
        break
    return "\n".join(lines[:key_idx] + replacement + lines[end:])


def update_region_yaml(config_dir: str, region_name: str, value) -> None:
    """回写 regions.yaml 的一个区域值, 保留注释与顺序, 覆盖前写 .bak。

    区域名必须已存在于 regions.yaml (未知名直接报错, 不造 junk key);
    值类型按 _validate_region_value 校验。优先 ruamel.yaml round-trip,
    未安装时用手术式文本替换回退 (两者都保留注释)。
    """
    path = Path(config_dir) / "regions.yaml"
    if not path.exists():
        raise FileNotFoundError(f"找不到配置文件: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    regions = data.get("regions", {}) or {}
    if region_name not in regions:
        raise ValueError(
            f"未知区域名 '{region_name}': regions.yaml 里没有该键, 拒绝写入 (防 junk key)。"
            f"已知区域: {sorted(regions)}。如需新增区域, 请先手工在 regions.yaml 里加带注释的键。"
        )
    _validate_region_value(region_name, value)
    _backup(path)
    try:
        from ruamel.yaml import YAML  # type: ignore
    except ImportError:
        YAML = None  # type: ignore
    if YAML is not None:
        y = YAML()
        y.preserve_quotes = True
        with path.open("r", encoding="utf-8") as f:
            doc = y.load(f)
        doc.setdefault("regions", {})[region_name] = value
        with path.open("w", encoding="utf-8") as f:
            y.dump(doc, f)
    else:
        text = path.read_text(encoding="utf-8")
        path.write_text(_surgical_update_text(text, region_name, value), encoding="utf-8")
    print(f"[已写入] {path} -> regions.{region_name} = {value} (已备份 {path.with_suffix(path.suffix + '.bak')})")


def resolve_crop_template_path(rel: str) -> Path:
    """把 --crop-template 相对路径锚定到仓库根目录的 vision/templates/ 下,
    并防路径穿越 (拒绝绝对路径与逃出 templates 目录的 ../)。"""
    if Path(rel).is_absolute():
        raise ValueError(f"--crop-template 必须是相对路径 (相对 vision/templates/), 当前为绝对路径: {rel!r}")
    out_path = (TEMPLATES_ROOT / rel).resolve()
    root = TEMPLATES_ROOT.resolve()
    if out_path != root and root not in out_path.parents:
        raise ValueError(f"--crop-template 路径穿越被拒绝: {rel!r} 超出 vision/templates/ 范围")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="huanledoudizhu 交互式 ROI 标定与模板裁剪工具")
    parser.add_argument("--config-dir", default="config", help="配置目录路径")
    parser.add_argument("--image", default=None, help="离线截图路径 (不填则实时从手机截屏)")
    parser.add_argument("--tbd", default=None, help="标定并回写指定区域名 (如 my_played, btn_unhost, btn_continue)")
    parser.add_argument("--opp-hat", choices=["left", "right"], default=None, help="标定对手地主帽子 (opp_landlord_badge)")
    parser.add_argument("--measure-offset-y", action="store_true", help="框选未上浮与已上浮同排牌顶边差值，写入 card_selected_offset_y")
    parser.add_argument("--crop-template", default=None, help="裁剪模板保存到 vision/templates/<相对路径>")
    args = parser.parse_args()

    # Validate --tbd name first (M30): only names already in regions.yaml.
    if args.tbd:
        cfg0 = load_config(args.config_dir)
        if args.tbd not in cfg0.regions.raw:
            parser.error(
                f"未知区域名 '{args.tbd}': regions.yaml 里没有该键, 已知区域: {sorted(cfg0.regions.raw)}。"
                "请检查拼写 (如 my_played / btn_unhost / btn_continue)。"
            )
    if args.crop_template:
        try:
            resolve_crop_template_path(args.crop_template)
        except ValueError as exc:
            parser.error(str(exc))

    frame = _grab_frame(args.image, args.config_dir)
    h, w = frame.shape[:2]
    print(f"画布尺寸: {w}x{h}")

    if args.tbd:
        box = _select_norm_box(frame, f"Select ROI: {args.tbd} (Enter确认, C取消)")
        update_region_yaml(args.config_dir, args.tbd, list(box))
        return

    if args.opp_hat:
        box = _select_norm_box(frame, f"Select opp_landlord_badge.{args.opp_hat}")
        cfg = load_config(args.config_dir)
        cur = cfg.regions.get_optional("opp_landlord_badge")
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
        rect = _select_roi(f"Crop Template: {args.crop_template}", frame)
        cv2.destroyAllWindows()
        x, y, rw, rh = [int(v) for v in rect]
        if rw <= 0 or rh <= 0:
            raise RuntimeError("未选择有效裁剪框")
        out_path = resolve_crop_template_path(args.crop_template)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), frame[y : y + rh, x : x + rw])
        print(f"[模板已保存] {out_path} ({rw}x{rh})")
        return

    # 默认打印当前 TBD 状态
    cfg = load_config(args.config_dir)
    print("当前尚未标定的 TBD 清单:", cfg.regions.list_tbd())


if __name__ == "__main__":
    main()
