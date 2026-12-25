"""Parser/metrics tests using the confirmed label formats."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from history_replay_eval import (  # noqa: E402
    dedup_by_hash, multiset_prf, parse_cards, parse_count_labels,
    parse_counts_validation, parse_labels, prf)


def test_parse_labels(tmp_path):
    p = tmp_path / "labels.txt"
    p.write_text(
        "logs/single_20261220_121000/before01.jpg s222AAAKQT9985555 A 8\n"
        "logs/single_20261220_125214/before04.jpg bs222KKQQ9977 - -\n",
        encoding="utf8")
    rows = parse_labels(p)
    assert rows[0]["hand"][:3] == ["s", "2", "2"]
    assert rows[0]["left"] == ["A"] and rows[0]["right"] == ["8"]
    assert rows[1]["left"] == [] and rows[1]["right"] == []


def test_parse_counts(tmp_path):
    p = tmp_path / "count_labels.txt"
    p.write_text("logs/x/before01.jpg 16 19\n", encoding="utf8")
    assert parse_count_labels(p)[0] == {
        "image": "logs/x/before01.jpg", "left": 16, "right": 19}
    q = tmp_path / "counts_validation.txt"
    q.write_text("logs/x/f062.jpg - - None None\n"
                 "logs/x/f144.jpg 3 0 3 None\n", encoding="utf8")
    rows = parse_counts_validation(q)
    assert rows[0]["left"] is None and rows[0]["hist_left"] is None
    assert rows[1]["right"] == 0 and rows[1]["hist_right"] is None


def test_multiset_prf_duplicates():
    assert multiset_prf(list("222A"), list("22AA")) == (3, 1, 1)
    assert prf(3, 1, 1)["f1"] == 0.75
    assert parse_cards("-") == []


def test_dedup_by_hash(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"same")
    (tmp_path / "b.jpg").write_bytes(b"same")
    (tmp_path / "c.jpg").write_bytes(b"diff")
    kept, dup = dedup_by_hash(tmp_path, ["a.jpg", "b.jpg", "c.jpg"])
    assert kept == ["a.jpg", "c.jpg"] and dup == [("b.jpg", "a.jpg")]
