"""Check complete, aligned seed ranges before summarizing paired endgame trials."""
import csv
import json
from collections import Counter
from pathlib import Path

from scripts.summarize_farmer_trials import pairs

LOGS = Path("experiments/farmer_history")


def read(name):
    with (LOGS / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def summarize(rows, first, mode):
    if [int(r["seed"]) for r in rows] != list(range(first, first + 1200)):
        raise ValueError("Wrong seed range or incomplete trial")
    key = "turn" if mode == "guard" else mode + "_turn"
    matched = []
    for r in rows:
        pair = {k: int(r[k]) for k in ("base", mode)}
        if set(pair.values()) - {0, 1} or (not int(r[key]) and pair["base"] != pair[mode]):
            raise ValueError(r)
        matched.append(pair)
    result = pairs(matched, "base", mode)
    result["triggered"] = sum(int(r[key]) > 0 for r in rows)
    result["flipped_seeds"] = [int(r["seed"]) for r in rows if r["base"] != r[mode]]
    return result


def main():
    trial = read("partner_finish_121.csv")
    if len(trial) != 2400:
        raise ValueError("Incomplete seat comparison")
    out = {}
    for role in ("up", "down"):
        sample = [r for r in trial if r["role"] == role]
        out[role] = {m: summarize(sample, 1210000, m) for m in ("one", "model")}
    replay = read("partner_last_card.csv")
    if any(r["after_win"] != "1" for r in replay):
        raise ValueError("Failed archived last-card pass")
    out["archived"] = dict(eligible=len(replay), before=sum(int(r["before_win"]) for r in replay),
                           after=len(replay))
    fresh = read("partner_holdout_123.csv")
    out["guard"] = summarize(fresh, 1230000, "guard")
    changed = [r for r in fresh if int(r["turn"]) and r["old_move"] != "pass"]
    out["guard"]["changed_from"] = dict(Counter(r["old_source"] for r in changed))
    out["guard"]["original_pass"] = sum(r["old_move"] == "pass" for r in fresh)
    if any(int(r["turn"]) and r["guard"] != "1" for r in fresh):
        raise ValueError("Failed holdout pass")
    report = json.dumps(out, indent=2)
    (LOGS/"partner_metrics.json").write_text(report+"\n", encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
