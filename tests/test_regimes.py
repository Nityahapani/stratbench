"""
Tests for stratbench.regimes: RegimeDetector, assign_regime_names,
relabel_array, and regime_summary.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from stratbench.regimes.detector import RegimeDetector
from stratbench.regimes.labels import assign_regime_names, relabel_array, regime_summary


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_returns(n: int = 504, mu: float = 0.0005, sigma: float = 0.01) -> NDArray[np.float64]:
    return np.random.default_rng(7).normal(mu, sigma, n).astype(np.float64)


# ---------------------------------------------------------------------------
# RegimeDetector — fitting
# ---------------------------------------------------------------------------

class TestRegimeDetectorFit:
    def test_labels_same_length_as_returns(self) -> None:
        r = _make_returns(504)
        det = RegimeDetector(n_regimes=3, random_state=0)
        det.fit(r)
        assert len(det.labels_) == len(r)

    def test_labels_integers_in_range(self) -> None:
        r = _make_returns(504)
        det = RegimeDetector(n_regimes=3, random_state=0)
        det.fit(r)
        unique = set(det.labels_.tolist())
        assert unique.issubset({0, 1, 2})

    def test_fit_returns_self(self) -> None:
        r = _make_returns(504)
        det = RegimeDetector(n_regimes=2, random_state=0)
        result = det.fit(r)
        assert result is det

    def test_model_is_set_after_fit(self) -> None:
        r = _make_returns(504)
        det = RegimeDetector(n_regimes=3, random_state=0)
        assert det.model_ is None
        det.fit(r)
        assert det.model_ is not None

    def test_raises_when_too_few_periods(self) -> None:
        r = _make_returns(4)
        det = RegimeDetector(n_regimes=3)
        with pytest.raises(ValueError, match="periods"):
            det.fit(r)

    def test_raises_on_invalid_n_regimes(self) -> None:
        with pytest.raises(ValueError, match="n_regimes"):
            RegimeDetector(n_regimes=1)

    def test_raises_on_invalid_covariance_type(self) -> None:
        with pytest.raises(ValueError, match="covariance_type"):
            RegimeDetector(covariance_type="bad")

    def test_transition_matrix_shape(self) -> None:
        n = 3
        r = _make_returns(504)
        det = RegimeDetector(n_regimes=n, random_state=0)
        det.fit(r)
        tm = det.transition_matrix
        assert tm.shape == (n, n)

    def test_regime_means_shape(self) -> None:
        n = 3
        r = _make_returns(504)
        det = RegimeDetector(n_regimes=n, random_state=0)
        det.fit(r)
        means = det.regime_means
        assert means.shape[0] == n
        assert means.shape[1] == 3  # 3 features

    def test_transition_matrix_rows_sum_to_one(self) -> None:
        r = _make_returns(504)
        det = RegimeDetector(n_regimes=3, random_state=0)
        det.fit(r)
        row_sums = det.transition_matrix.sum(axis=1)
        np.testing.assert_allclose(row_sums, np.ones(3), atol=1e-6)

    def test_different_n_regimes_give_different_labels(self) -> None:
        # Use clearly bimodal data so HMM can cleanly separate regimes
        rng = np.random.default_rng(99)
        r = np.concatenate([
            rng.normal(0.003, 0.004, 300),   # strong bull
            rng.normal(-0.003, 0.02, 300),   # strong bear
        ])
        det2 = RegimeDetector(n_regimes=2, random_state=0).fit(r)
        assert len(set(det2.labels_.tolist())) == 2


# ---------------------------------------------------------------------------
# RegimeDetector — predict
# ---------------------------------------------------------------------------

class TestRegimeDetectorPredict:
    def test_predict_before_fit_raises(self) -> None:
        det = RegimeDetector(n_regimes=3)
        with pytest.raises(RuntimeError, match="fit"):
            det.predict(np.zeros(100))

    def test_predict_output_length_matches_input(self) -> None:
        r = _make_returns(504)
        det = RegimeDetector(n_regimes=3, random_state=0).fit(r)
        new_r = _make_returns(100)
        preds = det.predict(new_r)
        assert len(preds) == 100

    def test_predict_labels_in_valid_range(self) -> None:
        r = _make_returns(504)
        det = RegimeDetector(n_regimes=3, random_state=0).fit(r)
        new_r = _make_returns(252)
        preds = det.predict(new_r)
        assert set(preds.tolist()).issubset({0, 1, 2})


# ---------------------------------------------------------------------------
# assign_regime_names
# ---------------------------------------------------------------------------

class TestAssignRegimeNames:
    def test_returns_dict_with_correct_keys(self) -> None:
        means = np.array([[0.001, 0.005, 0.01], [-0.001, 0.02, -0.02], [0.0, 0.008, 0.0]])
        name_map = assign_regime_names(means)
        assert set(name_map.keys()) == {0, 1, 2}

    def test_all_values_are_strings(self) -> None:
        means = np.array([[0.001, 0.005, 0.01], [-0.001, 0.02, -0.02]])
        name_map = assign_regime_names(means)
        assert all(isinstance(v, str) for v in name_map.values())

    def test_no_duplicate_names(self) -> None:
        means = np.array([
            [0.001, 0.005, 0.01],
            [-0.001, 0.02, -0.02],
            [0.0, 0.008, 0.0],
        ])
        name_map = assign_regime_names(means)
        assert len(set(name_map.values())) == len(name_map)

    def test_falls_back_gracefully_for_single_feature(self) -> None:
        means = np.array([[0.001], [-0.001]])
        name_map = assign_regime_names(means)
        assert 0 in name_map and 1 in name_map

    def test_bull_gets_highest_return_label(self) -> None:
        # Regime 0: high return, low vol — should be "Bull / Trending"
        means = np.array([
            [0.002, 0.003, 0.04],   # high return, low vol
            [-0.002, 0.025, -0.04], # low return, high vol
        ])
        name_map = assign_regime_names(means)
        assert "Bull" in name_map[0]

    def test_bear_gets_lowest_return_label(self) -> None:
        means = np.array([
            [0.002, 0.003, 0.04],
            [-0.002, 0.025, -0.04],
        ])
        name_map = assign_regime_names(means)
        assert "Bear" in name_map[1]


# ---------------------------------------------------------------------------
# relabel_array
# ---------------------------------------------------------------------------

class TestRelabelArray:
    def test_output_length_matches_input(self) -> None:
        labels = np.array([0, 1, 2, 0, 1], dtype=np.int32)
        name_map = {0: "Bull", 1: "Bear", 2: "Drift"}
        result = relabel_array(labels, name_map)
        assert len(result) == len(labels)

    def test_known_mapping(self) -> None:
        labels = np.array([0, 1, 0], dtype=np.int32)
        name_map = {0: "Bull", 1: "Bear"}
        assert relabel_array(labels, name_map) == ["Bull", "Bear", "Bull"]

    def test_unknown_label_falls_back(self) -> None:
        labels = np.array([99], dtype=np.int32)
        result = relabel_array(labels, {})
        assert "Unknown" in result[0]


# ---------------------------------------------------------------------------
# regime_summary
# ---------------------------------------------------------------------------

class TestRegimeSummary:
    def test_empty_input_returns_empty(self) -> None:
        assert regime_summary(np.array([], dtype=np.int32), {}) == []

    def test_single_run_produces_one_segment(self) -> None:
        labels = np.array([1, 1, 1], dtype=np.int32)
        result = regime_summary(labels, {1: "Bull"})
        assert len(result) == 1
        assert result[0]["length"] == 3

    def test_two_runs_produces_two_segments(self) -> None:
        labels = np.array([0, 0, 1, 1], dtype=np.int32)
        result = regime_summary(labels, {0: "Bull", 1: "Bear"})
        assert len(result) == 2

    def test_segment_start_end_consistency(self) -> None:
        labels = np.array([0, 0, 0, 1, 1], dtype=np.int32)
        result = regime_summary(labels, {0: "A", 1: "B"})
        for seg in result:
            assert seg["end"] - seg["start"] + 1 == seg["length"]

    def test_total_length_equals_input_length(self) -> None:
        labels = np.array([0, 1, 0, 1, 0, 0], dtype=np.int32)
        result = regime_summary(labels, {0: "A", 1: "B"})
        total = sum(seg["length"] for seg in result)
        assert total == len(labels)
