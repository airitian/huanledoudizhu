# 第八阶段报告（2026-12-25）

基准分支 optimize/douzero-audit-v2，基准提交 0eada97072db7fd721720230e67629a3647d289e。
执行环境说明：本报告的离线验证在云端独立检出目录完成；本机 Windows 原项目
(C:\Users\Administrator\Documents\ChatGPT\ai斗地主\project) 与私人截图不在云端，
第1/2/4项的本机部分用 scripts/stage8_local_sync.ps1 在本机执行，不覆盖私人素材。

## 1. 配置与权重核验（云端检出）
config/strategy.yaml 实测：call 0.00 / rob 0.40 / rerob 0.50 /
teammate_protection false / exit_guard false / partner_last_card true /
pressure_review true / cover_finish true / bomb_control true /
two_turn_finish true / endgame.enabled false，与要求一致。
WP权重 SHA256 与审计记录一致（landlord 132e2647…、up b849ea51…、down 964720fa…），
架构 LSTM，路径 models/douzero_official/douzero_WP/。

## 2. 16项跳过测试
完整测试：76 passed, 16 skipped, 0 errors（2026-12-25复跑，含10项定向牌型测试）。
64→66→76：64为加2项回归测试前计数，66为审计最终数，76含第八阶段10项定向测试。
16项跳过全部缺私人素材，所需目录：
logs/single_20261220_{115603,115728,120408,120510,121000,121758,124415,125214,131919,
144244,215657,222910,223844}、logs/strategy_review/count_labels.txt、
logs/calib4/*.png、logs/single_20261220_*.jpg（pressure用）。
本机已有31个截图目录，同步脚本把 logs/ 链接/复制到新检出后重跑即可解除，
禁止上传公开GitHub（.gitignore已排除/logs/**）。

## 3. 官方原版交叉验证
官方侧：kwai/DouZero 未修改源码，提交 718a5c9（Update README.md），
独立 GameEnv/InfoSet/get_obs；本地侧 GameState+本地编码器。
同初始牌、同出牌历史（本地纯WP argmax驱动）逐步比较。
5674个局面、180局，覆盖三角色×前中后期、过牌2779、炸弹37、王炸27、
飞机13、四带二6。比较合法动作集合、角色映射、last_move、last_move_dict、
card_play_action_seq、other_hand_cards、剩余牌数、已出牌、底牌、bomb_num、
模型输入x/z：**差异0**。x/z逐元素一致；官方模型独立前向对照：本地侧改用ENGINE.rank_actions实际推理路径后：46926个候选得分最大绝对误差1.082、平均0.024（含1667个单合法动作本地返回0分的情况，单独统计；共享历史优化的浮点差异如实报告），Top1/Top3一致率5674/5674，最终选牌一致率5674/5674，官方合法列表重复动作2614个。特殊牌型用官方move_detector分类：飞机无翼2/单翼12/对翼1、四带二单9/两对1、炸弹37、王炸27、连续过牌1147、自由领出1327。唯一表面差异：官方合法动作列表含重复项，集合层面一致。
脚本 scripts/official_cross_validate.py，数据 artifacts/stage8/official_xval_9000000_5000.json。

## 4. 历史真机回放
云端无私人截图与人工标注，12项指标无法在此计算，不用模型预测冒充标注。
本机执行 stage8_local_sync.ps1 后，用现有标注跑回放；指标口径与错误分类
（牌型/场景/遮挡/动画/选牌状态）按任务书执行，结果回填本节。

## 5. 竞叫收益分解
D(0.00/0.40/0.50) vs B(0.10/0.40/0.50)，20000组：
| 对手 | 净增 | 不同最终发牌 | 同发牌身份改变 | 同发牌同地主 |
|---|---|---|---|---|
| 标准 | +124 | +118 (n=1120) | +6 (n=459) | 0 |
| 激进 | +116 | +120 (n=630) | -4 (n=426) | 0 |
| 保守 | +65 | +73 (n=1666) | -8 (n=393) | 0 |
机制：收益来自避免无人叫重发。B重发后进入随机新局（胜率约40-43%），
D在当前牌叫地主（该子集胜率48-59%）。同发牌仅身份改变时收益约零或负，
说明降首叫本身不提高同牌胜率，价值在重发规避。
规则核对（腾讯QQ游戏官网规则页）：都“不叫”则重新发牌直到有人叫，
与模拟器一致；首叫由系统随机选定（模拟器seed轮转近似）；抢地主每人一次、
不叫者不能抢（模拟器顺序实现一致）；明牌优先叫牌与倍数未建模。
限制：对手叫抢风格为人工设定、倍数/欢乐豆未建模、明牌未建模。
维持0.00/0.40/0.50，不继续降抢/再抢。
脚本 scripts/bidding_gain_decompose.py，数据 artifacts/stage8/bidding_gain_decompose.json。

## 6. 真机准入结论
离线条件：配置/权重核验通过、官方交叉验证零差异、测试66/16/0、
竞叫机制已解释。未满足：16项截图测试与历史回放指标需本机素材完成；
座位方向、识牌、点击、托管仍无真机数据。
结论：**有条件具备少量受控真机验证条件**，前提是先在本机跑完第2/4项
且无新增失败。第一批5-10局只查识牌/座位/记牌/模型调用/操作/超时，
逐局按任务书字段记录，输局分类归因，不宣称胜率提升。
