"""Collect pure DouZero self-play trajectories for offline training/reranking."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from game.card_rules import CardRules, FULL_DECK_COUNTS, env_to_ranks
from game.state import GameState
from strategy.engine_adapter import create_engine_adapter
from utils.config_loader import load_config


def setup_engine():
    cfg = load_config("config").strategy
    return create_engine_adapter(cfg["engine"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=910000)
    ap.add_argument("--out", type=Path, default=Path("logs/self_play_douzero.jsonl"))
    args = ap.parse_args()
    if args.games < 1 or args.seed < 0 or args.out.suffix != ".jsonl":
        ap.error("Use positive --games, non-negative --seed and a .jsonl output")
    if args.out.with_suffix(".summary.json").exists():
        ap.error("Choose a new output name")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    engine = setup_engine()
    roles = ("landlord", "landlord_up", "landlord_down")
    if not all(engine.is_ready(r) for r in roles):
        raise RuntimeError(getattr(engine, "load_errors", {}))
    seats = ("me", "right", "left")
    deck_base = [r for r, n in FULL_DECK_COUNTS.items() for _ in range(n)]
    totals = {"wins": 0, "turns": 0, "records": 0}
    t0 = time.monotonic()
    with args.out.open("x", encoding="utf-8") as fh:
        for game_idx in range(args.games):
            deck = deck_base.copy()
            random.Random(args.seed + game_idx).shuffle(deck)
            hands = [deck[i:i + 17] for i in (0, 17, 34)]
            bottom = deck[51:]
            landlord = (args.seed + game_idx) % 3
            states = [GameState() for _ in range(3)]
            for i, state in enumerate(states):
                cards = hands[i] + bottom if i == landlord else hands[i]
                if not state.initialize_round(cards, seats[(landlord - i) % 3], bottom):
                    raise RuntimeError(state.desync_reason)
            game_records = []
            winner = None
            for turn in range(162):
                actor = (landlord + turn) % 3
                state = states[actor]
                legal = CardRules.generate_legal_moves(state.my_hand_env, state.get_rival_move_env())
                role = state.my_role
                ranked = engine.rank_actions(state.to_douzero_infoset(), legal)
                if not ranked:
                    raise RuntimeError(f"empty model ranking for {game_idx=} {turn=}")
                move, score = ranked[0]
                top = [{"move": env_to_ranks(m), "score": float(s)} for m, s in ranked[:10]]
                if not CardRules.is_legal_move(move, legal):
                    raise RuntimeError(f"illegal action game={game_idx} turn={turn} role={role}")
                game_records.append({
                    "game": game_idx,
                    "seed": args.seed + game_idx,
                    "turn": turn,
                    "role": role,
                    "infoset": state.to_douzero_infoset(),
                    "legal_actions": [env_to_ranks(m) for m in legal],
                    "chosen_action": env_to_ranks(move),
                    "chosen_score": float(score),
                    "top_actions": top,
                })
                if len(move) == len(state.my_hand_env):
                    winner = actor
                    break
                ranks = env_to_ranks(move)
                for i, observer in enumerate(states):
                    if not observer.record_play(seats[(actor - i) % 3], ranks, source="self_play"):
                        raise RuntimeError(observer.desync_reason)
            if winner is None:
                raise RuntimeError(f"turn limit game={game_idx}")
            win = int((winner == landlord) == (landlord == 0))
            for rec in game_records:
                rec["game_result"] = win  # Seat 0 only, never the per-action training label.
                rec["role_return"] = 1 if (rec["role"] == "landlord") == (winner == landlord) else -1
                rec["winner_role"] = "landlord" if winner == landlord else "farmer"
                fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            totals["wins"] += win
            totals["turns"] += len(game_records)
            totals["records"] += len(game_records)
            if (game_idx + 1) % 100 == 0 or game_idx + 1 == args.games:
                fh.flush()
                elapsed = time.monotonic() - t0
                print(f"{game_idx + 1}/{args.games} wins={totals['wins']} rate={totals['wins']/(game_idx+1):.2%} records={totals['records']} elapsed={elapsed:.1f}s", flush=True)
    summary = {**totals, "seed": args.seed, "games": args.games, "win_rate": totals["wins"] / args.games, "seconds": time.monotonic() - t0}
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
