"""Directed special-move classification tests (official detector types)."""
import os
import sys
from pathlib import Path

import pytest

OFFICIAL = Path(os.environ.get(
    "DOUZERO_OFFICIAL_SRC",
    r"C:\Users\Administrator\Documents\ChatGPT\ai斗地主\douzero_official"
    if os.name == "nt" else "../douzero_official_src"))
pytestmark = pytest.mark.skipif(
    not OFFICIAL.exists(), reason="official DouZero source unavailable")
sys.path.insert(0, str(OFFICIAL.resolve()))
from douzero.env.move_detector import get_move_type  # noqa: E402


@pytest.mark.parametrize("move,expected", [
    ([3, 3, 3, 4, 4, 4], 10),                 # plane no wing, not four-with-two
    ([3, 3, 3, 4, 4, 4, 5, 6], 11),           # plane single wings
    ([3, 3, 3, 4, 4, 4, 5, 5], 11),           # plane pair as single wings
    ([3, 3, 3, 4, 4, 4, 5, 5, 6, 6], 12),     # plane pair wings
    ([3, 3, 3, 3, 4, 5], 13),                 # four with two singles
    ([3, 3, 3, 3, 4, 4, 5, 5], 14),           # four with two pairs
    ([3, 3, 3, 3], 4),                        # bomb
    ([20, 30], 5),                            # rocket
    ([], 0),                                  # pass
    ([3, 3, 3, 3, 3], 15),                    # wrong: five of a kind impossible
])
def test_special_move_types(move, expected):
    assert get_move_type(sorted(move))["type"] == expected
