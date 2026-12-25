# AI斗地主七阶段优化报告（2026-12-24）

分支 optimize/douzero-audit-v2（基于 optimize/ai-training-handoff）。机器4核CPU无GPU，Python3.12，torch2.16 CPU。全部为离线模拟，未连手机、未真机验证；真实胜率/识别准确率/模型调用成功率无新数据。最终审计明细见 AUDIT_V2_20261224.md。

## 核心结论
1. 本地推理与kwai/DouZero原版等价：1500局面特征/argmax一致，5000副A官方 vs B本地纯WP逐局相同。
2. 修复农民last_move_dict过牌语义：农民胜率+2.68~4.24pp。
3. 修复飞机带单翼对子翼（333444+55）非法判读，避免真机降级。
4. 人工规则整体有害：全策略D vs纯WP pooled -3.63pp（5000副）/-3.66pp（独立5000副）。队友保护单独-3.83pp，exit_guard上家-0.57pp，残局搜索独立集-0.26pp。已在config关闭三者；partner_last/pressure/cover/bomb/two_turn中性保留。G候选vs纯WP开发+0.056pp、独立-0.02pp，即约等于纯WP。
5. 农民胜率异常主因竞叫强牌筛选：地主评分均值0.479 vs农民-0.010，地主阵营83.24%；随机地主WP地主约40%、农民约58-61%。历史15%还叠加旧编码+队友保护双重削弱。
6. 无可直接替换的成熟公开叫牌权重。竞叫门槛经20000组独立验证改为0.00/0.40/0.50（仅降首叫较0.10/0.40/0.50为+0.33~0.62pp，三种对手风格95%CI均不含零；降抢/再抢有害或中性）。与三门槛全降的0.00/0.30/0.40相比，配对差为+0.085/+0.095/+0.200pp，前两种风格CI含零、不能说已被证明更强，第三种CI不含零；选0.00/0.40/0.50还因地主率与倍数风险更低。见AUDIT_V2_20261224.md；仅胜率口径，未建模欢乐豆/倍数。
7. 对手实力（我方纯WP，2000副/角色）：规则AI地主75.85/下66.75/上79.10；ResNet编码修复后公平复测74.30/51.20/57.10，混合ResNet+WP 56.55/41.35/69.30（旧ResNet结果73.20/49.35/56.50作废）；ADP 45.90/60.65/60.35；WP 40.15/60.60/59.10。

## 代码变更
- game/state.py: infoset last_move_dict原版语义+legacy消融开关；tests回归。
- game/card_rules.py: 飞机带单翼翼可同点；tests回归。
- strategy/router.py: close()修worker退出abort；two_turn_finish开关；partner_last与队友保护解耦。
- config/strategy.yaml: teammate_protection=false, exit_guard=false, endgame.enabled=false, 叫牌0.00/0.40/0.50。
- 新脚本: audit_official_parity, compare_pure_vs_modified, eval_opponents, auction_compare, audit_rule_actions, cluster_ci。
- 测试更新到新配置行为。安装 ultralytics 8.4.254 与 cards15 权重后完整测试 66 passed, 16 skipped, 0 errors；跳过均为私人真机截图/录像缺失。
- 离线500局面验收：合法率100%，平均3.93ms，P95 6.88ms，P99 9.82ms。

## 产物
artifacts/audit_v2（含20000组竞叫原始CSV、单规则对照、ResNet修复复测、聚类CI、权重与环境说明）, stage2_audit, stage3, stage4_farmer_anomaly, stage5_auction, bidding_research, stage6_opponents（含权重SHA256）。WP/ADP/ResNet权重在models/下，未改正式WP权重。回滚：切回 optimize/ai-training-handoff。

## 下一步
1. 真机验证（需Feeney确认）：座位方向、飞机对子翼欢乐规则、识别/点击、豆子收益与新竞叫门槛。
2. 自训反事实叫牌模型（DouZero128维+候选动作价值）。
3. 残局搜索改进后复测（当前关闭）；队友为真人时队友保护收益另测。
4. 大规模自对战训练仍暂缓；如启动须分身份、独立验证集、数千局同牌对照。
