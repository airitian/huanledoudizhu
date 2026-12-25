# 权重来源与环境（2026-12-24）

## WP（正式模型，未修改）
来源 DouZero_API 固定提交 ca8c841552e08d602ad326d2c7450b683bf41226 baselines/douzero_WP，与 kwai/DouZero 官方结构一致。prepare_assets.py 内置 SHA256 校验。
- landlord 132e26479fcb69f457ddbf1ad32a7bdc3aa73cde80a28cc91f29a62c6075955a
- landlord_up b849ea518e66f088d635d3a29956da880f7b5ca89fabc5f70fc356c106ca6a15
- landlord_down 964720faf583f4905662c94aaf73b1a97352b76ae3686fcc949beabbacdd95d1

## ADP（仅对手评测）
同仓库 baselines/douzero_ADP。
- landlord 6f2971813495e9c509cbd4a101213c49587472942fa0f018d04c139a6a647c2d
- landlord_up 7fb7c495ff095db2ddadd8f9f8fd53cad840211578dabc83bbcc8d75085f843e
- landlord_down c173dbe30258f19b6392c30ab1e330b6b3090bbd9ccdc89a9b18123a6ab6e2d9

## ResNet（仅对手评测）
Liberations/DouZero_For_HLDDZ_FullAuto 提交 7b5cccd712e181404a0b438fc9ee7628bf1d1947 baselines/resnet。
- resnet_landlord b025086cbe0df8b14c4eade9bae5e135b48d9da8568e049c173da08f8c047050
- resnet_landlord_up 2d577f0915d5f9988675e1318789d9f6321c990a84f0aca4a74176bcc79cf87b
- resnet_landlord_down 9de5bbff31849d26508da8972d430782cbff942db258bb20ca8286af82571c40
权重文件不入库（.gitignore），按上述来源下载后校验哈希。

## YOLO cards15
仓库 runs/detect/runs/detect/cards15/weights/best.pt，prepare_assets --vision 校验 SHA256 edec43b6f7b473250b9e5e49e1d8ac8976c18ad0274890a92ad95a204652eafd 后复制到 models/yolo_cards_15.pt。

## 环境
审计机：4核CPU、无GPU、约7.8GiB、Python3.12.3、torch2.16.0+cpu、numpy2.5.5、ultralytics8.4.254、opencv-python-headless、pytest。
依赖文件：requirements-training.txt（离线）、requirements.txt（手机/视觉）、requirements-yolo.txt（ultralytics>=8.2.0）。
完整测试：64 passed, 16 skipped（私人真机截图缺失）, 0 errors。
