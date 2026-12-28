"""第 4 层: 多级策略路由与超时降级 (方案第 19 & 24 页)。

路由顺序 (刻意如此, 代码与本文档一致, M26):
- 第 0 级 pass / 单步检查: 无任何合法压制动作, 或只有一个非空合法动作 ->
  直接返回 (source=pass / single_move), 不做任何推理, 不耗任何预算。
- 第 0.5 级 状态守恒: state_synced=False -> 跳过算杀与引擎, 直接纯规则。
- 第 1 级 残局算杀 (endgame, 在引擎之前): 只有完整合法分配验证通过的
  严格必胜 (或一手走完) 才优先于引擎; 有限采样胜率/分配加权胜率只是
  概率估计, 不得高优先级采纳, 仅在引擎不可用/失败时作回退参考。
  算杀只在剩余牌少、倒计时充裕、且剩余预算放得下 solver 并能预留
  引擎与规则回退时间时才触发。
- 第 2 级 强基座引擎 (DouZero/PerfectDou/AlphaDou): 工作线程 + engine_timeout_s
  超时降级 (M6), 超时/异常/预算不足一律落到纯规则, 绝不空等。
- 第 3 级 纯规则兜底: 模型缺失/报错/超时/不同步时 (<0.02s), 保证 100% 合法。

时间预算: decide_play(deadline=...) 接受调用方传入的本回合截止时间
(monotonic 时钟, turn_start + turn_hard_limit_s); 未传时路由在进入时现算。
算杀与引擎调用前都会先查剩余预算, 放不下就跳过, 保证整手在 deadline 内返回。

硬红线: 本模块零大模型调用，任何引擎输出均须经 CardRules 合法列表二次强校验。
"""
from __future__ import annotations

import threading
import time
import weakref
from concurrent.futures import Future, TimeoutError as FutureTimeout
from queue import SimpleQueue
from dataclasses import dataclass
from typing import Dict, List, Optional

from game.card_rules import CardRules, env_to_ranks, get_move_type, TYPE_15_WRONG
from game.state import GameState
from strategy.engine_adapter import BaseEngineAdapter, create_engine_adapter
from strategy.endgame_solver import EndgameSolver
from strategy.control import RemainingCards, bomb
from strategy.pressure import should_review, review_pass
from strategy.rule_fallback import choose_rule_move
from utils.logging_setup import get_logger, log_warning

logger = get_logger("strategy.router")


def _engine_worker(jobs, prepare):
    """单个常驻线程，超时后只完成当前任务，不接收积压的旧牌局。"""
    while True:
        job = jobs.get()
        if job is None:
            return
        future, infer, infoset, legal_moves = job
        try:
            if prepare is not None:
                prepare()
                prepare = None
            future.set_result(infer(infoset, legal_moves))
        except Exception as exc:
            future.set_exception(exc)
        finally:
            del job, future, infer, infoset, legal_moves


@dataclass
class StrategyDecision:
    cards_env: List[int]
    cards_ranks: List[str]
    source: str            # pass | single_move | endgame | endgame_fallback | douzero | perfectdou | alphadou | rule_fallback
    state_synced: bool
    latency_ms: float
    note: str = ""


class StrategyRouter:
    def __init__(
        self,
        strategy_cfg: Dict[str, object],
        engine_adapter: Optional[BaseEngineAdapter] = None,
    ) -> None:
        self.cfg = strategy_cfg
        timing = strategy_cfg.get("timing", {}) if isinstance(strategy_cfg.get("timing"), dict) else {}
        endgame_cfg = strategy_cfg.get("endgame", {}) if isinstance(strategy_cfg.get("endgame"), dict) else {}
        engine_cfg = strategy_cfg.get("engine", {}) if isinstance(strategy_cfg.get("engine"), dict) else {}

        self.turn_hard_limit_s = float(timing.get("turn_hard_limit_s", 4.0))
        self.engine_timeout_s = float(timing.get("engine_timeout_s", 0.5))
        self.low_countdown_fast_s = int(timing.get("low_countdown_fast_s", 5))

        self.endgame_enabled = bool(endgame_cfg.get("enabled", True))
        self.endgame_max_total_left = int(endgame_cfg.get("max_total_left", 16))
        self.endgame_max_my_cards = int(endgame_cfg.get("max_my_cards", 9))
        self.endgame_solver_timeout_s = float(endgame_cfg.get("solver_timeout_s", 1.5))

        self.engine: BaseEngineAdapter = engine_adapter or create_engine_adapter(engine_cfg)
        # torch 前向无法被 Python 线程中断。超时后让旧推理继续完成时，若
        # 下一回合又启动一个推理，会在 CPU 上堆积后台工作并进一步拖慢后续
        # 出牌。用锁保护任务提交，保证同一 router 同时最多一个引擎前向。
        self._engine_call_lock = threading.Lock()
        self._engine_jobs = None
        self._engine_pending = None
        self.bomb_control = bool(strategy_cfg.get("bomb_control", True))
        self.exit_guard = bool(strategy_cfg.get("exit_guard", True))
        self.pressure_review = bool(strategy_cfg.get("pressure_review", False))
        self.cover_finish = bool(strategy_cfg.get("cover_finish", False))
        self.hold_bombs = bool(strategy_cfg.get("hold_bombs", False))
        self.teammate_protection = bool(strategy_cfg.get("teammate_protection", True))
        self.partner_last_card = bool(strategy_cfg.get("partner_last_card", False))
        self.landlord_block_last = bool(strategy_cfg.get("landlord_block_last", False))
        self.down_partner_review = bool(strategy_cfg.get("down_partner_review", False))
        self.up_partner_review = bool(strategy_cfg.get("up_partner_review", False))
        self.farmer_down_cover = bool(strategy_cfg.get("farmer_down_cover", False))
        self.farmer_down_cover_max_left = int(strategy_cfg.get("farmer_down_cover_max_left", 4))
        # M9: 引擎加载失败不能静默吞掉。构造时即把 load_errors 打到日志
        # (E_ENGINE_LOAD), 并留在 self.engine_load_errors 供调用方/诊断查看;
        # 权重缺失时 is_ready() 为 False, 本回合自然走纯规则兜底。
        self.engine_load_errors: Dict[str, str] = dict(getattr(self.engine, "load_errors", {}) or {})
        if self.engine_load_errors:
            for pos, err in self.engine_load_errors.items():
                log_warning(logger, "E_ENGINE_LOAD", "基座权重未就绪 role=%s: %s", pos, err)
        self.endgame_solver = EndgameSolver(
            timeout_s=self.endgame_solver_timeout_s,
            pimc_samples=int(endgame_cfg.get("pimc_samples", 6)),
            max_depth=int(endgame_cfg.get("max_depth", 18)),
            exhaustive_max_worlds=int(endgame_cfg.get("exhaustive_max_worlds", 1024)),
            exact_max_worlds=int(endgame_cfg.get("exact_max_worlds", 256)),
        )

    @staticmethod
    def _legal_moves(hand, rival):
        return CardRules.generate_legal_moves(hand, rival)

    def decide_play(
        self,
        state: GameState,
        countdown_s: Optional[int] = None,
        deadline: Optional[float] = None,
    ) -> StrategyDecision:
        """选一张出牌, 保证在 deadline 内返回 (默认 turn_hard_limit_s 预算)。

        deadline: 本回合截止时间, time.monotonic() 时钟。调用方 (main.py /
        executor) 应在"本回合首次被识别到"的那一刻就按
        ``deadline = time.monotonic() + turn_hard_limit_s`` 算好并传入,
        必须在 think-delay 睡眠之前算, 否则睡眠时间会被算进预算外、导致
        路由误以为还有时间。未传时路由在进入 decide_play 时现算
        (t0 + turn_hard_limit_s), 兼容旧调用。

        顺序 (M26, 刻意如此): pass/单步检查 -> 守恒降级 -> 残局算杀 (精确解
        优先于引擎近似估计) -> 引擎 (工作线程 + 超时) -> 纯规则兜底。
        """
        t0 = time.monotonic()
        if deadline is None:
            deadline = t0 + self.turn_hard_limit_s
        rival_move = state.get_rival_move_env()
        legal_moves = self._legal_moves(state.my_hand_env, rival_move)

        # 第 0 级: 无任何合法出牌或只能不出
        if not legal_moves or (len(legal_moves) == 1 and not legal_moves[0]):
            return StrategyDecision(
                cards_env=[],
                cards_ranks=[],
                source="pass",
                state_synced=state.state_synced,
                latency_ms=round((time.monotonic() - t0) * 1000, 2),
                note="无合法压制牌型，自动不出",
            )

        # 只有一个非空合法动作，无需推理 (M26 注: source 是 single_move, 不是 rule_fallback)
        if len(legal_moves) == 1:
            act = list(legal_moves[0])
            return StrategyDecision(
                cards_env=act,
                cards_ranks=env_to_ranks(act),
                source="single_move",
                state_synced=state.state_synced,
                latency_ms=round((time.monotonic() - t0) * 1000, 2),
                note="唯一合法动作",
            )

        # 第 0.5 级: 前置守恒校验 — state_synced=False 严禁调用深度模型或算杀
        if not state.state_synced:
            return self._fallback_rule(state, legal_moves, t0, f"state_synced=False ({state.desync_reason})")

        # 直接结束牌局优先于估值，也不受队友保护限制。
        for move in legal_moves:
            if move and len(move) == len(state.my_hand_env):
                return StrategyDecision(
                    list(move), env_to_ranks(move), "finish", True,
                    round((time.monotonic() - t0) * 1000, 2), "一手走完",
                )

        if state.joker_counts is not None and RemainingCards(state).joker_conflict:
            return self._fallback_rule(state, legal_moves, t0, "记牌器双王与牌史冲突，本手跳过推算")

        # 地主已过，下家再过就轮到队友自由领出最后一张，避免采样平局时抢牌。
        if (self.partner_last_card and self.teammate_protection
                and state.my_role == "landlord_down" and state.num_cards_left["right"] == 1
                and len(state.play_history) >= 2 and [] in legal_moves
                and state.play_history[-2].seat == "right" and state.play_history[-2].cards_env
                and state.play_history[-1].seat == "left" and not state.play_history[-1].cards_env
                and RemainingCards(state).valid):
            return StrategyDecision(
                [], [], "partner_last_card", True,
                round((time.monotonic() - t0) * 1000, 2), "地主已过，让队友领出最后一张",
            )

        # 已知牌足以排除更大的牌时，可以控住这一手再一次出完。
        # 用两家未知牌的并集作保守上界，不读取对手暗牌分布。
        if len(state.my_hand_env) <= self.endgame_max_my_cards:
            control = self._two_turn_finish(state, legal_moves)
            if control:
                return StrategyDecision(
                    control, env_to_ranks(control), "two_turn_finish", True,
                    round((time.monotonic() - t0) * 1000, 2), "无人能压，余牌一手走完",
                )

        remaining_cards = None
        if self.bomb_control and any(bomb(m) for m in legal_moves):
            remaining_cards = RemainingCards(state)
            line = remaining_cards.close_with_bomb(state.my_hand_env, legal_moves)
            if line:
                return StrategyDecision(
                    line[0], env_to_ranks(line[0]), "bomb_finish", True,
                    round((time.monotonic() - t0) * 1000, 2),
                    "控牌收尾 " + " -> ".join(",".join(env_to_ranks(m)) for m in line),
                )
        # 下一轮重新确认控牌线路，不依赖上一次预测或缓存的手牌。
        if (self.bomb_control and not rival_move and len(state.my_hand_env) <= 10
                and state.get_last_non_pass_seat() == "me"
                and bomb(state.last_move_by_seat["me"])):
            remaining_cards = remaining_cards or RemainingCards(state)
            for move in legal_moves:
                rest = CardRules.subtract_cards(state.my_hand_env, move)
                if (rest and get_move_type(rest)["type"] != TYPE_15_WRONG
                        and remaining_cards.unbeatable(move)):
                    return StrategyDecision(
                        move, env_to_ranks(move), "bomb_followup", True,
                        round((time.monotonic() - t0) * 1000, 2), "炸后控牌，余牌一手走完",
                    )

        if self.exit_guard and state.my_role == "landlord_up" and state.num_cards_left["right"] <= 2:
            remaining_cards = remaining_cards or RemainingCards(state)
            legal_moves = remaining_cards.prevent_exit(state, legal_moves)

        # 检查是否因倒计时不足需要快速模式 (方案第 19 页)
        fast_mode = countdown_s is not None and countdown_s <= self.low_countdown_fast_s

        # 第 1 级: 残局算杀 (仅完整分配验证的严格必胜优先于引擎;
        # 采样/加权胜率只作引擎失败后的回退, 不得高优先级采纳)
        endgame_fallback = None
        has_mingpai = bool(state.mingpai_by_seat.get("left") or state.mingpai_by_seat.get("right"))
        trigger_endgame = (
            self.endgame_enabled
            and not fast_mode
            and (
                state.total_cards_left() <= self.endgame_max_total_left
                or (has_mingpai and len(state.my_hand_env) <= self.endgame_max_my_cards)
            )
        )
        if trigger_endgame:
            # M6: 先查剩余预算。solver 预算之外必须预留引擎超时 (引擎就绪时)
            # + 0.1s 规则兜底与返回, 放不下就跳过算杀, 不要让算杀吃掉整手
            # 预算后引擎无时间可用 (采样结果本就不优先于引擎)。
            remaining = deadline - time.monotonic()
            try:
                engine_ready = bool(self.engine.is_ready(state.my_role))
            except Exception:
                engine_ready = False
            reserve_s = (self.engine_timeout_s if engine_ready else 0.0) + 0.1
            solver_budget = min(self.endgame_solver_timeout_s, max(0.0, remaining - reserve_s))
            if solver_budget <= 0.05:
                logger.debug(
                    "残局算杀跳过: 剩余预算 %.2fs 放不下 solver (需 >%.2fs)", remaining, 0.05,
                )
            else:
                infoset = state.to_douzero_infoset()
                remaining_cards = remaining_cards or RemainingCards(state)
                known = {state.seat_to_role[s]: sorted(cards.elements())
                         for s, cards in remaining_cards.known.items()}
                last_seat = state.get_last_non_pass_seat()
                last_role = state.seat_to_role.get(last_seat) if last_seat else None
                res = self.endgame_solver.solve(
                    my_role=state.my_role,
                    my_hand_env=state.my_hand_env,
                    rival_move_env=rival_move,
                    last_non_pass_role=last_role,
                    num_left_by_role=infoset["num_cards_left_dict"],  # type: ignore[arg-type]
                    unknown_cards_env=state.get_unknown_cards_env(),
                    known_mingpai_by_role=known,
                    timeout_override_s=solver_budget,
                )
                if res is not None and CardRules.is_legal_move(res.action_env, legal_moves):
                    # 严格必胜必须同时带完整验证标记; 仅 guaranteed_win 而无
                    # exhaustive 的结果 (旧口径/外部注入) 一律不按必胜采纳。
                    strict_win = bool(
                        res.guaranteed_win
                        and getattr(res, "exhaustive", False)
                        and getattr(res, "proof", "") in ("exhaustive", "immediate_finish")
                    )
                    if strict_win and time.monotonic() < deadline:
                        logger.info(
                            "残局严格必胜: proof=%s allocations=%s/%s nodes=%s",
                            res.proof, res.allocations_checked, res.allocations_total,
                            res.nodes_visited,
                        )
                        return StrategyDecision(
                            cards_env=res.action_env,
                            cards_ranks=env_to_ranks(res.action_env),
                            source="endgame",
                            state_synced=True,
                            latency_ms=round((time.monotonic() - t0) * 1000, 2),
                            note=(
                                f"残局严格必胜 proof={res.proof} "
                                f"allocations={res.allocations_checked}/{res.allocations_total} "
                                f"nodes={res.nodes_visited}"
                            ),
                        )
                    if (
                        not strict_win
                        and res.win_rate >= 0.85
                        and 0 < res.completed_worlds == res.total_worlds
                    ):
                        # 概率结果 (采样或分配加权) 不抢引擎优先级, 先存下;
                        # 引擎不可用/超时/非法时才在规则兜底前回退采用。
                        endgame_fallback = res
                        logger.info(
                            "残局概率结果待回退: proof=%s win_rate=%.2f worlds=%s/%s guaranteed=%s",
                            getattr(res, "proof", "sampled"), res.win_rate,
                            res.completed_worlds, res.total_worlds, res.guaranteed_win,
                        )

        if self.teammate_protection and state.is_teammate_leading() and [] in legal_moves:
            # 我是地主上家，地主还能用一张或一对直接走完时交给模型拦截。
            threat = (state.my_role == "landlord_up" and len(rival_move) in (1, 2)
                      and state.num_cards_left[state.landlord_seat] == len(rival_move))
            # 按座位独立控制。先处理地主直接走完的风险，再权衡接手和让牌。
            enabled = (self.down_partner_review if state.my_role == "landlord_down"
                       else self.up_partner_review)
            review_partner = (enabled
                              and self.engine.is_ready(state.my_role)
                              and deadline - time.monotonic() >= self.engine_timeout_s)
            if not threat and not review_partner:
                return StrategyDecision(
                    [], [], "teammate_lead_protection", True,
                    round((time.monotonic() - t0) * 1000, 2), "队友控场，保留牌权",
                )

        # 可选实验：对方余牌充足时，能用散牌接小单就保留炸弹。
        if (self.hold_bombs and len(rival_move) == 1 and rival_move[0] <= 10
                and len(state.my_hand_env) > self.endgame_max_my_cards
                and min(state.num_cards_left.values()) > 5
                and any(len(m) == 1 and m[0] < 17 and state.my_hand_env.count(m[0]) == 1
                        for m in legal_moves)):
            legal_moves = [m for m in legal_moves if not bomb(m)]

        # 第 2 级: 强基座引擎 (DouZero 一期主力 / 二期候选 adapter)
        fallback_note = f"基座({self.engine.name})未能及时返回合法动作，走纯规则兜底"
        if self.engine.is_ready(state.my_role):
            # M6: 调用前先查剩余预算。连一次 engine_timeout 都放不下时直接
            # 走纯规则, 不要启动一个注定超时的推理。
            remaining = deadline - time.monotonic()
            if remaining < self.engine_timeout_s:
                log_warning(
                    logger, "E_ENGINE_TIMEOUT",
                    "剩余预算 %.2fs < 引擎超时 %.2fs, 跳过基座引擎走纯规则", remaining, self.engine_timeout_s,
                )
            else:
                down_cover = (
                    self.farmer_down_cover
                    and state.my_role == "landlord_down"
                    and state.get_last_non_pass_seat() == state.landlord_seat
                    and bool(rival_move)
                    and state.num_cards_left.get(state.landlord_seat, 17) <= self.farmer_down_cover_max_left
                    and hasattr(self.engine, "rank_actions")
                )
                review = (self.pressure_review and not fast_mode
                          and hasattr(self.engine, "rank_actions") and should_review(state, legal_moves))
                leader = state.get_last_non_pass_seat() if self.landlord_block_last else None
                block_last = (
                    self.landlord_block_last and state.my_role == "landlord"
                    and bool(rival_move) and leader in ("left", "right")
                    and state.num_cards_left[leader] == 1 and [] in legal_moves
                    and hasattr(self.engine, "rank_actions")
                    and (remaining_cards or RemainingCards(state)).valid
                )
                override = ""
                if review or down_cover or block_last:
                    ranked = self._call_engine_with_timeout(state, legal_moves, rank=True)
                    act_score = ranked[0] if ranked else None
                    if (down_cover or block_last) and ranked and not act_score[0]:
                        # 仅在拦截实验中把过牌替换为模型得分最高的非空应对。
                        act_score = next((item for item in ranked if item[0]), act_score)
                        if act_score[0]:
                            override = "landlord_block_last " if block_last else "farmer_down_cover "
                else:
                    act_score = self._call_engine_with_timeout(state, legal_moves)
                if act_score is not None:
                    act, score = act_score
                    if time.monotonic() > deadline:
                        log_warning(
                            logger, "E_ENGINE_TIMEOUT",
                            "基座引擎返回时已过 deadline (%.2fs), 弃用结果走纯规则",
                            time.monotonic() - t0,
                        )
                    elif CardRules.is_legal_move(act, legal_moves):
                        if (self.cover_finish and not fast_mode and not act
                                and len(state.my_hand_env) <= 9 and deadline - time.monotonic() > .1):
                            remaining_cards = remaining_cards or RemainingCards(state)
                            cover = remaining_cards.finish_after_cover(state, legal_moves)
                            if cover is not None and time.monotonic() < deadline:
                                risk, move, rest = cover
                                return StrategyDecision(
                                    move, env_to_ranks(move), "cover_finish", True,
                                    round((time.monotonic() - t0) * 1000, 2),
                                    f"接牌后剩 {env_to_ranks(rest)}，均匀分牌下地主反炸风险上界 {risk:.1%}")
                        if review and not act:
                            result = review_pass(
                                state, remaining_cards or RemainingCards(state), ranked,
                                min(deadline - .05, time.monotonic() + .15))
                            if result and CardRules.is_legal_move(result[0], legal_moves):
                                return StrategyDecision(
                                    result[0], env_to_ranks(result[0]), "pressure_review", True,
                                    round((time.monotonic() - t0) * 1000, 2), result[1])
                        return StrategyDecision(
                            cards_env=act,
                            cards_ranks=env_to_ranks(act),
                            source=self.engine.name,
                            state_synced=True,
                            latency_ms=round((time.monotonic() - t0) * 1000, 2),
                            note=f"{override}engine_score={score:.4f}",
                        )
                    else:
                        log_warning(
                            logger, "E_ENGINE_TIMEOUT",
                            "基座引擎返回非法动作 %s, 降级纯规则", act,
                        )

        # 第 2.5 级: 引擎不可用/失败时, 残局概率结果作回退 (非必胜口径)
        if (
            endgame_fallback is not None
            and time.monotonic() < deadline
            and CardRules.is_legal_move(endgame_fallback.action_env, legal_moves)
        ):
            res = endgame_fallback
            return StrategyDecision(
                cards_env=res.action_env,
                cards_ranks=env_to_ranks(res.action_env),
                source="endgame_fallback",
                state_synced=True,
                latency_ms=round((time.monotonic() - t0) * 1000, 2),
                note=(
                    f"残局概率回退 proof={getattr(res, 'proof', 'sampled')} "
                    f"win_rate={res.win_rate:.2f} guaranteed=False "
                    f"worlds={res.completed_worlds}/{res.total_worlds} nodes={res.nodes_visited}"
                ),
            )

        # 第 3 级: 纯规则兜底
        if not self.engine.is_ready(state.my_role):
            log_warning(logger, "E_ENGINE_LOAD", "基座(%s)权重未就绪 (role=%s), 走纯规则兜底", self.engine.name, state.my_role)
            fallback_note = f"基座({self.engine.name})权重未就绪，走纯规则兜底"
        return self._fallback_rule(state, legal_moves, t0, fallback_note)

    @staticmethod
    def _two_turn_finish(state: GameState, legal_moves: List[List[int]]) -> Optional[List[int]]:
        unknown = state.get_unknown_cards_env()
        max_size = max(state.num_cards_left["left"], state.num_cards_left["right"])
        for move in legal_moves:
            if not move or len(move) == len(state.my_hand_env):
                continue
            rest = CardRules.subtract_cards(state.my_hand_env, move)
            if get_move_type(rest)["type"] == TYPE_15_WRONG:
                continue
            if not any(reply and len(reply) <= max_size
                       for reply in CardRules.generate_legal_moves(unknown, move)):
                return list(move)
        return None

    def _call_engine_with_timeout(
        self,
        state: GameState,
        legal_moves: List[List[int]],
        rank: bool = False,
    ):
        """复用一个守护线程。每手独立接收结果，超时后不再采用迟到的结果。"""
        until = time.perf_counter() + self.engine_timeout_s
        try:
            with self._engine_call_lock:
                if self._engine_pending is not None and not self._engine_pending.done():
                    log_warning(logger, "E_ENGINE_TIMEOUT", "上一手尚在推理，本手走纯规则")
                    return None
                infoset = state.to_douzero_infoset()
                infer = self.engine.rank_actions if rank else self.engine.act
                if self._engine_jobs is None:
                    jobs = SimpleQueue()
                    prepare = getattr(self.engine, "prepare_inference_thread", None)
                    threading.Thread(target=_engine_worker, args=(jobs, prepare), daemon=True,
                                     name="hlddz-engine").start()
                    # 线程不持有路由器，路由器回收时唤醒并退出。
                    weakref.finalize(self, jobs.put, None)
                    self._engine_jobs = jobs
                pending = Future()
                self._engine_jobs.put((pending, infer, infoset, legal_moves))
                self._engine_pending = pending
            result = pending.result(timeout=max(0.0, until - time.perf_counter()))
            if time.perf_counter() <= until:
                return result
        except FutureTimeout:
            pass
        except Exception as exc:
            log_warning(logger, "E_ENGINE_TIMEOUT", "基座引擎异常，降级纯规则: %s", exc)
            return None
        log_warning(logger, "E_ENGINE_TIMEOUT", "基座引擎超时 %.2fs (role=%s)，降级纯规则",
                    self.engine_timeout_s, state.my_role)
        return None

    def _fallback_rule(
        self,
        state: GameState,
        legal_moves: List[List[int]],
        t0: float,
        note: str,
    ) -> StrategyDecision:
        if state.my_role == "landlord":
            opp_min = min(state.num_cards_left["left"], state.num_cards_left["right"])
            tm_left = 17
        else:
            ld_seat = state.role_to_seat.get("landlord")
            opp_min = state.num_cards_left.get(ld_seat, 17) if ld_seat else min(
                state.num_cards_left["left"], state.num_cards_left["right"]
            )
            tm_seats = [s for s in ("left", "right") if s != ld_seat]
            tm_left = state.num_cards_left[tm_seats[0]] if tm_seats else 17

        act = choose_rule_move(
            hand_env=state.my_hand_env,
            legal_moves=legal_moves,
            my_role=state.my_role,
            teammate_leading=state.is_teammate_leading(),
            opp_min_left=opp_min,
            teammate_left=tm_left,
        )
        if not CardRules.is_legal_move(act, legal_moves):
            act = list(legal_moves[0])
        return StrategyDecision(
            cards_env=act,
            cards_ranks=env_to_ranks(act),
            source="rule_fallback",
            state_synced=state.state_synced,
            latency_ms=round((time.monotonic() - t0) * 1000, 2),
            note=note,
        )

