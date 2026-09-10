from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


SELECTOR_DIR = Path(__file__).resolve().parents[1] / "protocols" / "selectors"
sys.path.insert(0, str(SELECTOR_DIR))
import selection_core as core


def test_largest_remainder_preserves_quota():
    result = core.largest_remainder_allocation({"a": 5, "b": 3, "c": 2}, 7)
    assert result == {"a": 4, "b": 2, "c": 1}
    assert sum(result.values()) == 7


def test_representative_selection_is_deterministic_duplicate_free():
    positions = np.arange(23, dtype=np.int64)
    first = core.take_representatives(positions, 9)
    second = core.take_representatives(positions, 9)
    assert np.array_equal(first, second)
    assert first.size == 9
    assert np.unique(first).size == first.size
