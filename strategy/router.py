"""第 4 层: 多级策略路由与超时降级 (方案第 19 & 24 页)。

路由层级:
- 第 0 级 前置检查: state_synced=False -> 跳过深度模型与算杀，直接降级第 3 级纯规则。
- 第 1.5 级 残局算杀: state_synced=True 且达到残局/明牌条件且倒计时充裕 -> Alpha-Beta/PIMC (<1.5s)。
- 第 1 级 强基座引擎: DouZero (或二期核实后的 PerfectDou/AlphaDou) (<0.5s)。
- 第 3 级 纯规则策略: 模型缺失/报错/超时/不同步时兜底 (<0.02s)，保证 100% 合法。
- 第 4 级 不出: 无任何合法压制动作时返回空列表。

硬红线: 本模块零大模型调用，任何引擎输出均须经 CardRules 合法列表二次强校验。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from game.card_rules import CardRules, env_to_ranks
from game.state import GameState
from strategy.engine_adapter import BaseEngineAdapter, create_engine_adapter
from strategy.endgame_solver import EndgameSolver
from strategy.rule_fallback import choose_rule_move


@dataclass
class StrategyDecision:
    cards_env: List[int]
    cards_ranks: List[str]
    source: str            # douzero | perfectdou | alphadou | endgame | rule_fallback | pass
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

        self.engine: BaseEngineAdapter = engine_adapter or create_engine_adapter(engine_cfg)
        self.endgame_solver = EndgameSolver(
            timeout_s=float(endgame_cfg.get("solver_timeout_s", 1.5)),
            pimc_samples=int(endgame_cfg.get("pimc_samples", 6)),
            max_depth=int(endgame_cfg.get("max_depth", 18)),
        )

    def decide_play(
        self,
        state: GameState,
        countdown_s: Optional[int] = None,
    ) -> StrategyDecision:
        t0 = time.monotonic()
        rival_move = state.get_rival_move_env()
        legal_moves = CardRules.generate_legal_moves(state.my_hand_env, rival_move)

        # 第 4 级: 无任何合法出牌或只能不出
        if not legal_moves or (len(legal_moves) == 1 and not legal_moves[0]):
            return StrategyDecision(
                cards_env=[],
                cards_ranks=[],
                source="pass",
                state_synced=state.state_synced,
                latency_ms=round((time.monotonic() - t0) * 1000, 2),
                note="无合法压制牌型，自动不出",
            )

        # 只有一个非空合法动作，无需推理
        if len(legal_moves) == 1:
            act = list(legal_moves[0])
            return StrategyDecision(
                cards_env=act,
                cards_ranks=env_to_ranks(act),
                source="rule_fallback",
                state_synced=state.state_synced,
                latency_ms=round((time.monotonic() - t0) * 1000, 2),
                note="唯一合法动作",
            )

        # 第 0 级: 前置守恒校验 — state_synced=False 严禁调用深度模型或算杀
        if not state.state_synced:
            return self._fallback_rule(state, legal_moves, t0, f"state_synced=False ({state.desync_reason})")

        # 检查是否因倒计时不足需要快速模式 (方案第 19 页)
        fast_mode = countdown_s is not None and countdown_s <= self.low_countdown_fast_s

        # 第 1.5 级: 残局算杀 (信息接近完全且时间充裕时优先求必胜解)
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
            )
            if res is not None and (res.guaranteed_win or res.win_rate >= 0.85):
                if CardRules.is_legal_move(res.action_env, legal_moves):
                    return StrategyDecision(
                        cards_env=res.action_env,
                        cards_ranks=env_to_ranks(res.action_env),
                        source="endgame",
                        state_synced=True,
                        latency_ms=round((time.monotonic() - t0) * 1000, 2),
                        note=f"残局算杀 win_rate={res.win_rate:.2f} guaranteed={res.guaranteed_win} nodes={res.nodes_visited}",
                    )

        # 第 1 级: 强基座引擎 (DouZero 一期主力 / 二期候选 adapter)
        if self.engine.is_ready(state.my_role):
            try:
                infoset = state.to_douzero_infoset()
                act, score = self.engine.act(infoset, legal_moves)
                elapsed = time.monotonic() - t0
                if elapsed <= self.turn_hard_limit_s and CardRules.is_legal_move(act, legal_moves):
                    return StrategyDecision(
                        cards_env=act,
                        cards_ranks=env_to_ranks(act),
                        source=self.engine.name,
                        state_synced=True,
                        latency_ms=round(elapsed * 1000, 2),
                        note=f"engine_score={score:.4f}",
                    )
            except Exception as exc:
                return self._fallback_rule(state, legal_moves, t0, f"基座异常降级: {exc}")

        # 第 3 级: 纯规则兜底
        return self._fallback_rule(state, legal_moves, t0, f"基座({self.engine.name})权重未就绪，走纯规则兜底")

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
