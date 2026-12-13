"""第 4 层: 多级策略路由与超时降级 (方案第 19 & 24 页)。

路由顺序 (刻意如此, 代码与本文档一致, M26):
- 第 0 级 pass / 单步检查: 无任何合法压制动作, 或只有一个非空合法动作 ->
  直接返回 (source=pass / single_move), 不做任何推理, 不耗任何预算。
- 第 0.5 级 状态守恒: state_synced=False -> 跳过算杀与引擎, 直接纯规则。
- 第 1 级 残局算杀 (endgame, 在引擎之前): 残局是近乎完全信息, Alpha-Beta/PIMC
  求的是精确必胜解; 引擎只是近似价值估计。精确解优先于近似估计, 且算杀只在
  剩余牌少、倒计时充裕、且本回合剩余预算放得下 solver 时才触发。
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
from dataclasses import dataclass
from typing import Dict, List, Optional

from game.card_rules import CardRules, env_to_ranks
from game.state import GameState
from strategy.engine_adapter import BaseEngineAdapter, create_engine_adapter
from strategy.endgame_solver import EndgameSolver
from strategy.rule_fallback import choose_rule_move
from utils.logging_setup import get_logger, log_warning

logger = get_logger("strategy.router")


@dataclass
class StrategyDecision:
    cards_env: List[int]
    cards_ranks: List[str]
    source: str            # pass | single_move | endgame | douzero | perfectdou | alphadou | rule_fallback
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
        )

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
        legal_moves = CardRules.generate_legal_moves(state.my_hand_env, rival_move)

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

        # 检查是否因倒计时不足需要快速模式 (方案第 19 页)
        fast_mode = countdown_s is not None and countdown_s <= self.low_countdown_fast_s

        # 第 1 级: 残局算杀 (信息接近完全且时间充裕时优先求必胜解; 精确解优先于引擎近似估计)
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
            # M6: 先查剩余预算。solver 预算 + 预留 0.1s (规则兜底与返回) 放不下
            # 就跳过算杀, 不要让算杀吃掉整手预算。
            remaining = deadline - time.monotonic()
            solver_budget = min(self.endgame_solver_timeout_s, max(0.0, remaining - 0.1))
            if solver_budget <= 0.05:
                logger.debug(
                    "残局算杀跳过: 剩余预算 %.2fs 放不下 solver (需 >%.2fs)", remaining, 0.05,
                )
            else:
                infoset = state.to_douzero_infoset()
                last_seat = state.get_last_non_pass_seat()
                last_role = state.seat_to_role.get(last_seat) if last_seat else None
                res = self.endgame_solver.solve(
                    my_role=state.my_role,
                    my_hand_env=state.my_hand_env,
                    rival_move_env=rival_move,
                    last_non_pass_role=last_role,
                    num_left_by_role=infoset["num_cards_left_dict"],  # type: ignore[arg-type]
                    unknown_cards_env=state.get_unknown_cards_env(),
                    known_mingpai_by_role=infoset["all_handcards"],   # type: ignore[arg-type]
                    timeout_override_s=solver_budget,
                )
                if res is not None and (res.guaranteed_win or res.win_rate >= 0.85):
                    logger.info("残局算杀命中: win_rate=%.2f guaranteed=%s nodes=%s", res.win_rate, res.guaranteed_win, res.nodes_visited)
                    if CardRules.is_legal_move(res.action_env, legal_moves):
                        return StrategyDecision(
                            cards_env=res.action_env,
                            cards_ranks=env_to_ranks(res.action_env),
                            source="endgame",
                            state_synced=True,
                            latency_ms=round((time.monotonic() - t0) * 1000, 2),
                            note=f"残局算杀 win_rate={res.win_rate:.2f} guaranteed={res.guaranteed_win} nodes={res.nodes_visited}",
                        )

        # 第 2 级: 强基座引擎 (DouZero 一期主力 / 二期候选 adapter)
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
                        return StrategyDecision(
                            cards_env=act,
                            cards_ranks=env_to_ranks(act),
                            source=self.engine.name,
                            state_synced=True,
                            latency_ms=round((time.monotonic() - t0) * 1000, 2),
                            note=f"engine_score={score:.4f}",
                        )
                    else:
                        log_warning(
                            logger, "E_ENGINE_TIMEOUT",
                            "基座引擎返回非法动作 %s, 降级纯规则", act,
                        )

        # 第 3 级: 纯规则兜底
        if not self.engine.is_ready(state.my_role):
            log_warning(logger, "E_ENGINE_LOAD", "基座(%s)权重未就绪 (role=%s), 走纯规则兜底", self.engine.name, state.my_role)
        return self._fallback_rule(state, legal_moves, t0, f"基座({self.engine.name})权重未就绪，走纯规则兜底")

    def _call_engine_with_timeout(
        self,
        state: GameState,
        legal_moves: List[List[int]],
    ) -> Optional[tuple]:
        """在工作线程里跑 engine.act(), engine_timeout_s 内未返回即超时。

        返回 (action_env, score), 超时或异常时返回 None (调用方走纯规则)。
        超时线程设为 daemon: 推理可能仍在后台跑完, 但绝不阻塞本回合返回;
        torch 推理本身不可中断, 这是已知取舍, 见 M6。
        """
        infoset = state.to_douzero_infoset()
        box: Dict[str, object] = {}

        def _run() -> None:
            try:
                box["out"] = self.engine.act(infoset, legal_moves)
            except Exception as exc:  # noqa: BLE001 - 线程内异常须带回主线程处理
                box["error"] = exc

        th = threading.Thread(target=_run, daemon=True, name="hlddz-engine")
        th.start()
        th.join(timeout=self.engine_timeout_s)
        if th.is_alive():
            log_warning(
                logger, "E_ENGINE_TIMEOUT",
                "基座引擎超时 %.2fs 未返回 (role=%s), 降级纯规则", self.engine_timeout_s, state.my_role,
            )
            return None
        if "error" in box:
            log_warning(logger, "E_ENGINE_TIMEOUT", "基座引擎异常, 降级纯规则: %s", box["error"])
            return None
        return box["out"]  # type: ignore[return-value]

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
