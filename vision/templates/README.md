# OpenCV 模板目录规范 (28 类红黑角标 + 0-20 数字 + 按钮)

请使用标定裁剪工具从目标安卓实机经典场截图裁剪模板：
```bash
python -m vision.calibrate --image dataset/frame.png --crop-template hand_cards/10_red.png
```

## 目录命名约定
1. `hand_cards/` (手牌区 28 类，约 127px 牌高尺度):
   - 普通牌按红黑拆分: `3_red.png`, `3_black.png`, ..., `10_red.png`, `10_black.png`, `J_red.png`, ..., `2_black.png`
   - 大小王: `SJ.png` (小王), `BJ.png` (大王)
   - 同类别支持多亮度样本，加数字后缀即可: `7_red_1.png`, `7_red_2.png`
2. `played_cards/` (出牌区 28 类，约 70px 牌高尺度，命名同上；若选用 `played_scale_mode: rescale_played` 可留空)
3. `digits_remaining/` (左右剩余张数 0-20): `0.png`, `1.png`, ..., `20.png`
4. `digits_tracker/` (顶部记牌器 0-4): `0.png`, `1.png`, `2.png`, `3.png`, `4.png`
5. `buttons/` (动态按钮条):
   - 叫牌: `call.png`, `no_call.png`, `rob.png`, `no_rob.png`
   - 加倍: `double.png`, `super_double.png`, `no_double.png`
   - 出牌: `play.png`, `pass.png`, `no_afford.png`, `hint.png`, `mingpai.png`
   - 流程与托管: `start.png`, `quick_start.png`, `continue.png`, `play_again.png`, `unhost.png`
6. `badges/`: `landlord_hat.png`, `landlord_corner.png`
7. `popups/`: 通用关闭 `close_x.png`, `popup_close.png`, `cancel.png`, `later.png` 及高频弹窗模板
