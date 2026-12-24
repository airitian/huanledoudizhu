# Repository guide for coding agents

先阅读 [AI_HANDOFF.md](AI_HANDOFF.md)，尤其是数据字段、评估范围和手机操作边界。默认从项目根目录使用 Python 3.11。训练只需要 `requirements-training.txt` 与 `python -m scripts.prepare_assets`。当前基线由 `config/strategy.yaml` 指定，历史脚本的 `current` 可能指旧模型。

训练结果放入独立的 `artifacts/` 子目录。按发牌编号分隔训练和评估，单独统计角色和阵营。报告训练样本数、发牌区间、对手、翻胜、翻负、延迟、跳过的测试和已知局限。手机测试前先完成离线验证。训练任务无需运行会点击设备的 `single_game.py` 或 `main.py`。
