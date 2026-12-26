# QA10 实战反馈修复报告
基线 offline_check 7/22 → 修复后 19/22。完整测试 99 passed, 0 skipped。
## 改动
1. vision/detector_yolo.py 手牌牌列间距去重：间距<0.7*中位间距的低置信重复框删除（真对子间距85px不受影响）。修复第1/2/5/8局多认3/2。
2. 小王左边缘漏检恢复：16张无SJ且首牌cx>=600时模板复核左列（score>=0.96）。修复第8局f029/030/039。
3. 右家小王误9模板复核（score>=0.97才改判）；before08模板分0.28未触发，仍失败，待训练数据补小王出牌区样本。
4. tests/test_qa10_state_guards.py：第五张同点拒绝、21张初始化拒绝后恢复、间距去重正反例。
## 剩余失败 3/22
- 第2局f013 地主标遮挡一张2（单帧19张，需多帧恢复，状态层已有稳定性判断）
- 第6局before01 K/10混淆（云端环境复现，基线本机通过，环境差异待本机复核）
- 第6局before08 右家小王读9（模板不匹配）
## 状态机/终局/决策
54张守恒、初始化张数校验、desync降级已有；队友保护保持关闭（已验证有害）。
第3/9/10局不因单局改策略；拆王/拆炸需离线对照，未改正式配置。
终局自动收尾与结算识别需本机实战帧序列验证，云端无连续帧状态机回放。
## Windows部署
解压后覆盖 vision/detector_yolo.py 与 tests/test_qa10_state_guards.py，
跑 python offline_check.py after.json 与 pytest。回滚：git checkout optimize/stage8-validation。
