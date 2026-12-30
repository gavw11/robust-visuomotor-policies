"""Checks your scripts/stats.py: wilson(k, n), mcnemar_exact(only_a, only_b), holm(pvals).

Run: python -m pytest tests -q -k stats
Expected values come from standard references (R's binom.test / p.adjust, Wilson 1927).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
stats = pytest.importorskip("stats", reason="Create scripts/stats.py first.")


def test_stats_wilson():
    lo, hi = stats.wilson(7, 10)
    assert abs(lo - 0.3968) < 1e-3 and abs(hi - 0.8922) < 1e-3, (
        f"wilson(7, 10) should be about (0.397, 0.892), like LeRobot printed for the pretrained model. Got ({lo:.3f}, {hi:.3f})")
    lo, hi = stats.wilson(0, 2)
    assert abs(lo) < 1e-9 and abs(hi - 0.6576) < 1e-3, f"wilson(0, 2) should be about (0, 0.658). Got ({lo:.3f}, {hi:.3f})"
    lo, hi = stats.wilson(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3, f"wilson(50, 100) should be about (0.404, 0.596). Got ({lo:.3f}, {hi:.3f})"


def test_stats_mcnemar_exact():
    assert abs(stats.mcnemar_exact(10, 2) - 0.03857) < 1e-4, "only_a=10, only_b=2: exact two-sided p is about 0.0386"
    assert abs(stats.mcnemar_exact(5, 5) - 1.0) < 1e-9, "equal disagreements: p = 1"
    assert stats.mcnemar_exact(0, 0) == 1.0, "no disagreeing episodes: no evidence, return 1.0"
    assert abs(stats.mcnemar_exact(0, 6) - 0.03125) < 1e-6, "0 vs 6: p = 2 * 0.5**6 = 0.03125"


def test_stats_holm():
    got = np.asarray(stats.holm([0.01, 0.04, 0.03, 0.005]), float)
    want = np.array([0.03, 0.06, 0.06, 0.02])
    assert np.allclose(got, want), f"holm([0.01, 0.04, 0.03, 0.005]) should be {want.tolist()} (same order as input). Got {got.tolist()}"
    got = np.asarray(stats.holm([0.5, 0.9]), float)
    assert np.allclose(got, [1.0, 1.0]), "Holm-adjusted p-values are capped at 1"
