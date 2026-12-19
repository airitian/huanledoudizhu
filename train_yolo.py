#!/usr/bin/env python3
"""训练 YOLO 28 类角标检测器并导出到 models/yolo_cards_28.pt。

前置: 先跑 collect_dataset.py 采集 + label_tool.py prepare/build 生成 dataset/yolo_dataset/
"""
import argparse
import os
import shutil

from ultralytics import YOLO

DS = "dataset/yolo_dataset"
DEST = "models/yolo_cards_28.pt"


def main(epochs, imgsz, batch, name, mosaic, data_dir=None, dest=None, scale=0.5,
         close_mosaic=15, rect=False):
    DS_ = data_dir or DS
    DEST_ = dest or DEST
    data = os.path.join(DS_, "data.yaml")
    if not os.path.exists(data):
        raise SystemExit(f"找不到 {data}，请先完成采集+标注")

    # 用 YOLOv8n 预训练模型微调(小模型,CPU可训,比从零训练快很多)
    print("加载 YOLOv8n 预训练模型...", flush=True)
    model = YOLO("yolov8n.pt")

    print(f"开始训练: data={DS_} epochs={epochs} imgsz={imgsz} batch={batch} name={name} "
          f"mosaic={mosaic} rect={rect}", flush=True)
    model.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        workers=0,
        project="runs/detect",
        name=name,
        exist_ok=True,
        plots=False,          # 关闭绘图，避免首次训练联网下载字体卡住
        # rect: 数据集是裁出来的手牌带(1780x300), 按长边缩放后只 pad 到 32 的倍数,
        # 不补成方形。实测比补方形快 5 倍以上, 且牌角分辨率更高。
        rect=rect,
        # 小数据集增强
        hsv_h=0.01, hsv_s=0.3, hsv_v=0.2,
        flipud=0.0, fliplr=0.0,   # 牌角标不能翻转
        scale=scale,              # 缩放增强, 让同一张牌以不同大小出现
        # mosaic 会把 4 张图拼一起再缩放, 角标本来就小(52x152 像素),
        # 拼图后数字更糊; 高分辨率训练时调低, 最后若干轮完全关闭。
        mosaic=mosaic,
        close_mosaic=close_mosaic,
    )

    # 导出最佳权重到项目约定路径
    # ultralytics 8.4 会把 runs_dir 与 project 叠加，实际目录可能是
    # runs/detect/runs/detect/cards28，硬编码路径会找不到 best.pt；
    # 因此直接读取 trainer 记录的 best 路径。
    trainer = getattr(model, "trainer", None)
    best = getattr(trainer, "best", None) if trainer is not None else None
    if best and os.path.exists(str(best)):
        shutil.copy(str(best), DEST_)
        print(f"已导出最佳权重 -> {DEST_} (源 {best})", flush=True)
    else:
        save_dir = str(getattr(trainer, "save_dir", "runs/detect/cards28")) if trainer is not None else "runs/detect/cards28"
        cand = os.path.join(save_dir, "weights", "best.pt")
        if os.path.exists(cand):
            shutil.copy(cand, DEST_)
            print(f"已导出最佳权重 -> {DEST_} (源 {cand})", flush=True)
        else:
            print("训练完成但未找到 best.pt", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--name", default="cards28", help="训练输出目录名 (不同实验请用不同名字, 避免覆盖)")
    ap.add_argument("--mosaic", type=float, default=1.0)
    ap.add_argument("--data", default=None, help="数据集目录, 默认 dataset/yolo_dataset")
    ap.add_argument("--dest", default=None, help="导出权重路径, 默认 models/yolo_cards_28.pt")
    ap.add_argument("--scale", type=float, default=0.5, help="缩放增强幅度")
    ap.add_argument("--close-mosaic", type=int, default=15, help="最后多少轮关闭 mosaic")
    ap.add_argument("--rect", action="store_true", help="矩形训练(数据集是裁出来的手牌带时用)")
    args = ap.parse_args()
    main(args.epochs, args.imgsz, args.batch, args.name, args.mosaic,
         args.data, args.dest, args.scale, args.close_mosaic, args.rect)
