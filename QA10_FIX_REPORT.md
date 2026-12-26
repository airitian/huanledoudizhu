# QA10 实战反馈修复报告
基线 offline_check 7/22 → 第一轮修复后 19/22 → before08 窗口修复后 20/22。
## 改动
1. vision/detector_yolo.py 手牌牌列间距去重：间距<0.7*中位间距的低置信重复框删除（真对子间距85px不受影响）。修复第1/2/5/8局多认3/2。
2. 小王左边缘漏检恢复：16张无SJ且首牌cx>=600时模板复核左列（score>=0.96）。修复第8局f029/030/039。
3. 右家小王误9模板复核（score>=0.97才改判）。before08 根因不是模板不匹配：现有出牌区小王模板（2026-12-24 已有，非取自该帧）完整匹配分 0.999，但复核窗口只向框中心左右各开 60px，字形在中心左侧 67px 被切掉，分数掉到 0.28。已改窗口向左开 95px、向右 65px，字形中心落在中心左侧 25-75px 才改判；before08 修好，真 9 的 before02（9999）未误改。无需训练、无需新模板。
4. tests/test_qa10_state_guards.py：第五张同点拒绝、21张初始化拒绝后恢复、间距去重正反例、出牌区小王字形偏左正反例。
## 剩余失败 2/22
- 第2局f013 地主标遮挡一张2（单帧19张，需多帧恢复，状态层已有稳定性判断）
- 第6局before01 K/10混淆（云端环境复现，基线本机通过，环境差异待本机复核）
## 状态机/终局/决策
54张守恒、初始化张数校验、desync降级已有；队友保护保持关闭（已验证有害）。
第3/9/10局不因单局改策略；拆王/拆炸需离线对照，未改正式配置。
终局自动收尾与结算识别需本机实战帧序列验证，云端无连续帧状态机回放。
## Windows部署
解压后覆盖 vision/detector_yolo.py 与 tests/test_qa10_state_guards.py，
跑 python offline_check.py after.json 与 pytest。回滚：git checkout optimize/stage8-validation。

## 2026-12-26 审计确认错误 8 项修复
1. 对手 pass 入历史：game/turn_tracker.record_opponent_turns 按轮次（我→右→左）在 single_game/main 记录对手出牌与过牌；空/残留出牌区不等于 pass，结合轮到我方、余牌变化、牌权与残留签名判断。last_move_dict 过牌覆盖 []，card_play_action_seq 含 pass，partner_last_card 可触发（回归测试用真实历史序列验证）。
2. strategy/rule_fallback 队友让牌加条件：地主余牌 <=2 或我是地主上家时不无条件让牌，走正常跟牌兜底。
3. 对手记录顺序右→左；去重签名含出牌区、余牌与历史手数，相同牌重出可再记、残留区不重复记。
4. game/state.record_play 校验轮次与压制关系（自由领出不能 pass、非 pass 必须压过牌权、牌须在可用牌池），非法拒绝并 desync，拒绝不污染账本。
5. single_game 决策/点击/选牌失败释放 prior_action 重试，上限 3 次（DecisionRetry）；决策异常走兜底。
6. vision/detector_yolo 间距去重更严：手牌 <=6 张用更小间距因子与置信比，且删除后须恢复均匀牌列网格才删。
7. strategy/bid_double 默认 call 阈值 0.00（rob 0.40/rerob 0.50）；配置缺失记 E_CONFIG_INVALID 错误日志并用已验证默认值。
8. single_game fallback lead 先校验手牌降序排列，再领最小牌；排序异常不猜。
验证：完整测试 112 passed（素材映射 logs/ 后运行，跑完已删除）；offline_check after2.json 20/22（同已知 2 失败）；60 手回放整手 59/60、手牌 831/834、出牌区 120/120、余牌 104/104。策略开关与 config 未改，未推送。
