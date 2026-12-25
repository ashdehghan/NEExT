"""Corrected resampled t-test and Holm adjustment."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib.nodeclass.stats import corrected_ttest, holm

DIFFS = np.array([0.02, 0.01, 0.03, -0.01, 0.02, 0.00, 0.04, 0.01, 0.02, 0.01])


def test_zero_ratio_is_the_plain_paired_test():
    out = corrected_ttest(DIFFS, ratio=0.0)
    plain = stats.ttest_1samp(DIFFS, 0.0)
    assert out["t"] == pytest.approx(plain.statistic)
    assert out["p"] == pytest.approx(plain.pvalue)


def test_overlap_correction_shrinks_t_by_the_known_factor():
    ratio = 0.3 / 0.7
    plain, corrected = corrected_ttest(DIFFS, 0.0), corrected_ttest(DIFFS, ratio)
    assert corrected["t"] == pytest.approx(plain["t"] * np.sqrt(0.1 / (0.1 + ratio)))
    assert corrected["p"] > plain["p"]
    assert corrected["ci_low"] < corrected["diff"] < corrected["ci_high"]


def test_identical_scores_are_not_significant():
    assert corrected_ttest(np.zeros(10), 0.3 / 0.7)["p"] == 1.0


def test_holm_known_values_keep_input_order_and_cap_at_one():
    np.testing.assert_allclose(holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
    np.testing.assert_allclose(holm([0.6, 0.9]), [1.0, 1.0])
