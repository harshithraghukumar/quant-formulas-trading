"""Checks for the bhavcopy helpers in examples/nse_bhavcopy_data.py (pandas needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from nse_bhavcopy_data import adjustment_factors, stitch_renames  # noqa: E402


def _frame(values, col="X"):
    idx = pd.date_range("2024-01-01", periods=len(values), freq="B")
    return pd.DataFrame({col: values}, index=idx)


def test_bonus_1_to_1_is_adjusted():
    # 1:1 bonus on day 3: price halves overnight; the history before must be halved too
    c = _frame([100.0, 102.0, 51.5, 52.0])
    o = _frame([100.0, 101.0, 51.0, 51.8])
    adj = adjustment_factors(o, c)
    adjusted = (c * adj)["X"].to_numpy()
    assert adjusted == pytest.approx([50.0, 51.0, 51.5, 52.0])


def test_normal_fall_is_not_adjusted():
    c = _frame([100.0, 90.0, 85.0])
    o = _frame([100.0, 88.0, 86.0])  # -12% gap: a real fall, not a corporate action
    assert np.all(adjustment_factors(o, c).to_numpy() == 1.0)


def test_rename_chain_is_stitched():
    idx = pd.date_range("2024-01-01", periods=3, freq="B")
    c = pd.DataFrame({"LTI": [1.0, np.nan, np.nan], "LTIM": [np.nan, 2.0, np.nan],
                      "LTM": [np.nan, np.nan, 3.0]}, index=idx)
    out = stitch_renames({"c": c})["c"]
    assert list(out.columns) == ["LTM"]
    assert out["LTM"].tolist() == [1.0, 2.0, 3.0]
