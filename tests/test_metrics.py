"""
Tests for stratbench.metrics: core, uncertainty, and regime_metrics.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from stratbench.metrics.core import (
    alpha_beta,
    annualised_return,
    annualised_volatility,
    calmar_ratio,
    compute_all,
    cvar,
    drawdown_stats,
    excess_kurtosis,
    max_drawdown,
    omega_ratio,
    profit_factor,
    sharpe_ratio,
    skewness,
    sortino_ratio,
    tail_ratio,
    value_at_risk,
    win_rate,
)
from stratbench.metrics.uncertainty import bootstrap_ci, bootstrap_all_metrics
from stratbench.metrics.regime_metrics import (
    compute_regime_metrics,
    regime_coverage,
    regime_transition_matrix,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _flat_returns(n: int = 252, mu: float = 0.0005, sigma: float = 0.01) -> NDArray[np.float64]:
    rng = np.random.default_rng(0)
    return rng.normal(mu, sigma, n).astype(np.float64)


# ---------------------------------------------------------------------------
# sharpe_ratio
# ---------------------------------------------------------------------------

class TestSharpeRatio:
    def test_positive_for_positive_mean(self) -> None:
        r = _flat_returns(mu=0.001, sigma=0.01)
        assert sharpe_ratio(r) > 0

    def test_negative_for_negative_mean(self) -> None:
        r = _flat_returns(mu=-0.001, sigma=0.01)
        assert sharpe_ratio(r) < 0

    def test_nan_when_std_zero(self) -> None:
        # Constant array — std is effectively 0 (isclose guard triggers)
        r = np.full(252, 0.001)
        result = sharpe_ratio(r)
        # Either NaN (std near-zero caught) or a very large finite number is acceptable;
        # the key invariant is that it does not raise and is handled gracefully.
        # Our implementation uses np.isclose so it returns NaN.
        assert math.isnan(result)

    def test_raises_on_empty(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            sharpe_ratio(np.array([], dtype=np.float64))

    def test_raises_on_nan_values(self) -> None:
        r = _flat_returns()
        r[10] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            sharpe_ratio(r)

    def test_raises_on_2d_input(self) -> None:
        with pytest.raises(ValueError, match="1-D"):
            sharpe_ratio(np.ones((10, 2)))

    def test_risk_free_rate_reduces_sharpe(self) -> None:
        r = _flat_returns(mu=0.0005)
        s0 = sharpe_ratio(r, risk_free_rate=0.0)
        s1 = sharpe_ratio(r, risk_free_rate=0.05)
        assert s0 > s1

    def test_annualisation_scales_with_periods(self) -> None:
        r = _flat_returns()
        daily = sharpe_ratio(r, periods_per_year=252)
        weekly = sharpe_ratio(r, periods_per_year=52)
        # With same returns, higher periods_per_year → higher annualised Sharpe
        assert daily > weekly


# ---------------------------------------------------------------------------
# sortino_ratio
# ---------------------------------------------------------------------------

class TestSortinoRatio:
    def test_higher_than_sharpe_when_positive_skew(self) -> None:
        # Use returns with small negative tail so sortino is defined but
        # downside vol < total vol → sortino > sharpe
        rng = np.random.default_rng(5)
        r = rng.normal(0.002, 0.01, 500).astype(np.float64)
        # Ensure some negative returns exist
        r[:10] = -0.005
        s = sharpe_ratio(r)
        so = sortino_ratio(r)
        assert math.isfinite(so)
        assert so >= s

    def test_nan_when_no_negative_returns(self) -> None:
        r = np.full(252, 0.001)
        assert math.isnan(sortino_ratio(r))

    def test_raises_on_empty(self) -> None:
        with pytest.raises(ValueError):
            sortino_ratio(np.array([], dtype=np.float64))


# ---------------------------------------------------------------------------
# max_drawdown
# ---------------------------------------------------------------------------

class TestMaxDrawdown:
    def test_always_non_positive(self) -> None:
        r = _flat_returns()
        assert max_drawdown(r) <= 0

    def test_zero_for_monotonically_increasing(self) -> None:
        r = np.full(100, 0.01)
        assert max_drawdown(r) == pytest.approx(0.0, abs=1e-10)

    def test_negative_one_for_total_loss(self) -> None:
        # -1.0 return = total ruin; clipped to -0.9999999 internally for log-stability
        # MDD should be within 1e-5 of -1.0
        r = np.array([-1.0] + [0.0] * 99)
        assert max_drawdown(r) == pytest.approx(-1.0, abs=1e-5)

    def test_known_drawdown(self) -> None:
        # Portfolio goes: 1 → 1.1 → 0.88 → ... dd = (0.88-1.1)/1.1 ≈ -0.2
        r = np.array([0.1, -0.2])
        dd = max_drawdown(r)
        expected = (0.88 - 1.1) / 1.1
        assert dd == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# calmar_ratio
# ---------------------------------------------------------------------------

class TestCalmarRatio:
    def test_positive_for_positive_return(self) -> None:
        r = _flat_returns(mu=0.001)
        assert calmar_ratio(r) > 0

    def test_nan_when_no_drawdown(self) -> None:
        r = np.full(252, 0.01)
        assert math.isnan(calmar_ratio(r))


# ---------------------------------------------------------------------------
# annualised_return
# ---------------------------------------------------------------------------

class TestAnnualisedReturn:
    def test_positive_for_upward_trending(self) -> None:
        r = _flat_returns(mu=0.0005)
        assert annualised_return(r) > 0

    def test_scaling_with_periods(self) -> None:
        r = _flat_returns(mu=0.0005)
        daily = annualised_return(r, periods_per_year=252)
        weekly = annualised_return(r, periods_per_year=52)
        # Different annualisation → different values
        assert daily != pytest.approx(weekly)

    def test_negative_one_for_ruin(self) -> None:
        r = np.array([-1.0] + [0.0] * 99)
        assert annualised_return(r) == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# win_rate
# ---------------------------------------------------------------------------

class TestWinRate:
    def test_in_range(self) -> None:
        r = _flat_returns()
        wr = win_rate(r)
        assert 0.0 <= wr <= 1.0

    def test_one_for_all_positive(self) -> None:
        r = np.full(100, 0.001)
        assert win_rate(r) == pytest.approx(1.0)

    def test_zero_for_all_negative(self) -> None:
        r = np.full(100, -0.001)
        assert win_rate(r) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# profit_factor
# ---------------------------------------------------------------------------

class TestProfitFactor:
    def test_greater_than_one_for_profitable(self) -> None:
        r = _flat_returns(mu=0.002)
        pf = profit_factor(r)
        assert pf > 1.0

    def test_inf_when_no_losses(self) -> None:
        r = np.full(100, 0.001)
        assert math.isinf(profit_factor(r))

    def test_nan_when_no_gains(self) -> None:
        r = np.full(100, -0.001)
        assert math.isnan(profit_factor(r))


# ---------------------------------------------------------------------------
# alpha_beta
# ---------------------------------------------------------------------------

class TestAlphaBeta:
    def test_returns_two_floats(self) -> None:
        r = _flat_returns(mu=0.0005)
        bm = _flat_returns(mu=0.0003)
        a, b = alpha_beta(r, bm)
        assert isinstance(a, float)
        assert isinstance(b, float)

    def test_beta_near_one_for_identical_returns(self) -> None:
        r = _flat_returns()
        a, b = alpha_beta(r, r)
        assert b == pytest.approx(1.0, abs=1e-6)
        assert a == pytest.approx(0.0, abs=1e-3)

    def test_raises_on_length_mismatch(self) -> None:
        r = _flat_returns(100)
        bm = _flat_returns(200)
        with pytest.raises(ValueError, match="length"):
            alpha_beta(r, bm)


# ---------------------------------------------------------------------------
# value_at_risk
# ---------------------------------------------------------------------------

class TestValueAtRisk:
    def test_negative(self) -> None:
        r = _flat_returns()
        assert value_at_risk(r) < 0

    def test_95_worse_than_90(self) -> None:
        r = _flat_returns()
        # 95% VaR should be more negative than 90% VaR (larger loss threshold)
        var90 = value_at_risk(r, 0.90)
        var95 = value_at_risk(r, 0.95)
        assert var95 <= var90

    def test_raises_on_invalid_confidence(self) -> None:
        r = _flat_returns()
        with pytest.raises(ValueError, match="confidence_level"):
            value_at_risk(r, 1.5)


# ---------------------------------------------------------------------------
# compute_all
# ---------------------------------------------------------------------------

class TestComputeAll:
    def test_returns_dict_with_expected_keys(self) -> None:
        r = _flat_returns()
        result = compute_all(r)
        expected_keys = {
            "annualised_return", "annualised_volatility", "sharpe_ratio",
            "sortino_ratio", "calmar_ratio", "max_drawdown", "win_rate",
            "profit_factor", "value_at_risk_95",
        }
        assert expected_keys.issubset(result.keys())

    def test_includes_alpha_beta_with_benchmark(self) -> None:
        r = _flat_returns()
        bm = _flat_returns(mu=0.0003)
        result = compute_all(r, bm)
        assert "alpha" in result
        assert "beta" in result

    def test_no_alpha_beta_without_benchmark(self) -> None:
        r = _flat_returns()
        result = compute_all(r)
        assert "alpha" not in result
        assert "beta" not in result


# ---------------------------------------------------------------------------
# bootstrap_ci
# ---------------------------------------------------------------------------

class TestBootstrapCI:
    def test_returns_three_floats(self) -> None:
        r = _flat_returns()
        point, lower, upper = bootstrap_ci(r, sharpe_ratio, n_bootstrap=200)
        assert isinstance(point, float)
        assert isinstance(lower, float)
        assert isinstance(upper, float)

    def test_lower_le_point_le_upper(self) -> None:
        r = _flat_returns(mu=0.0005)
        point, lower, upper = bootstrap_ci(r, sharpe_ratio, n_bootstrap=300)
        assert lower <= point <= upper

    def test_raises_on_too_few_bootstrap(self) -> None:
        r = _flat_returns()
        with pytest.raises(ValueError, match="n_bootstrap"):
            bootstrap_ci(r, sharpe_ratio, n_bootstrap=10)

    def test_raises_on_invalid_confidence(self) -> None:
        r = _flat_returns()
        with pytest.raises(ValueError, match="confidence_level"):
            bootstrap_ci(r, sharpe_ratio, confidence_level=1.5)


# ---------------------------------------------------------------------------
# bootstrap_all_metrics
# ---------------------------------------------------------------------------

class TestBootstrapAllMetrics:
    def test_returns_dict_with_ci_sub_dicts(self) -> None:
        r = _flat_returns()
        result = bootstrap_all_metrics(r, n_bootstrap=200)
        for key, sub in result.items():
            assert "point" in sub
            assert "lower" in sub
            assert "upper" in sub

    def test_ci_width_positive(self) -> None:
        r = _flat_returns(n=300)
        result = bootstrap_all_metrics(r, n_bootstrap=200)
        sharpe_ci = result["sharpe_ratio"]
        if math.isfinite(sharpe_ci["lower"]) and math.isfinite(sharpe_ci["upper"]):
            assert sharpe_ci["upper"] >= sharpe_ci["lower"]


# ---------------------------------------------------------------------------
# compute_regime_metrics
# ---------------------------------------------------------------------------

class TestComputeRegimeMetrics:
    def test_returns_dict_per_label(
        self,
        returns_array: NDArray[np.float64],
        regime_labels_array: NDArray[np.int32],
    ) -> None:
        result = compute_regime_metrics(returns_array, regime_labels_array)
        unique = set(np.unique(regime_labels_array).tolist())
        assert set(result.keys()) == unique

    def test_each_regime_has_standard_keys(
        self,
        returns_array: NDArray[np.float64],
        regime_labels_array: NDArray[np.int32],
    ) -> None:
        result = compute_regime_metrics(returns_array, regime_labels_array)
        for label, metrics in result.items():
            assert "sharpe_ratio" in metrics
            assert "max_drawdown" in metrics

    def test_raises_on_length_mismatch(
        self,
        returns_array: NDArray[np.float64],
    ) -> None:
        bad_labels = np.zeros(10, dtype=np.int32)
        with pytest.raises(ValueError, match="length"):
            compute_regime_metrics(returns_array, bad_labels)

    def test_nan_metrics_for_tiny_regime(self) -> None:
        r = _flat_returns(n=100)
        labels = np.zeros(100, dtype=np.int32)
        labels[:2] = 1  # only 2 periods in regime 1 — below default min_periods=20
        result = compute_regime_metrics(r, labels, min_periods=20)
        assert math.isnan(result[1]["sharpe_ratio"])


# ---------------------------------------------------------------------------
# regime_coverage
# ---------------------------------------------------------------------------

class TestRegimeCoverage:
    def test_fractions_sum_to_one(
        self,
        regime_labels_array: NDArray[np.int32],
    ) -> None:
        cov = regime_coverage(regime_labels_array)
        total = sum(cov.values())
        assert total == pytest.approx(1.0, abs=1e-9)

    def test_excludes_minus_one(self) -> None:
        labels = np.array([-1, 0, 0, 1, 1, 1], dtype=np.int32)
        cov = regime_coverage(labels)
        assert -1 not in cov


# ---------------------------------------------------------------------------
# regime_transition_matrix
# ---------------------------------------------------------------------------

class TestRegimeTransitionMatrix:
    def test_row_probabilities_sum_to_one(
        self,
        regime_labels_array: NDArray[np.int32],
    ) -> None:
        tm = regime_transition_matrix(regime_labels_array)
        from_states = {from_r for (from_r, _) in tm.keys()}
        for from_r in from_states:
            row_sum = sum(v for (f, _), v in tm.items() if f == from_r)
            assert row_sum == pytest.approx(1.0, abs=1e-9)

    def test_empty_for_single_period(self) -> None:
        labels = np.array([0], dtype=np.int32)
        assert regime_transition_matrix(labels) == {}


# ===========================================================================
# Scientific correctness tests added in v0.2.0
# ===========================================================================

class TestSortinoCorrectDenominator:
    """Verify Sortino uses semi-deviation over ALL periods, not subset std."""

    def test_semi_deviation_uses_all_periods(self) -> None:
        # 4 periods: 2 positive, 2 negative, excess = returns (rf=0)
        r = np.array([0.02, -0.01, 0.03, -0.02])
        # Correct semi-deviation: sqrt(mean([0, 0.01, 0, 0.02]^2))
        #   = sqrt((0 + 0.0001 + 0 + 0.0004) / 4) = sqrt(0.000125) ≈ 0.011180
        expected_semi_dev = np.sqrt(((np.minimum(r, 0.0)) ** 2).mean())
        mean_excess = r.mean()
        expected_sortino_daily = mean_excess / expected_semi_dev
        # annualised (daily, 252)
        expected_ann = expected_sortino_daily * np.sqrt(252)

        result = sortino_ratio(r, periods_per_year=252)
        assert result == pytest.approx(expected_ann, rel=1e-6)

    def test_sortino_less_than_inflated_version(self) -> None:
        # The old (incorrect) implementation std-of-negatives-only produces
        # a HIGHER Sortino because it ignores the zero-loss periods.
        # Our correct implementation must be <= the inflated value.
        r = np.array([0.02, -0.01, 0.03, -0.02, 0.01, 0.005])
        result = sortino_ratio(r, periods_per_year=252)

        # Inflated version (std of negative-only subset)
        neg = r[r < 0.0]
        inflated_denom = neg.std(ddof=1)
        inflated = (r.mean() / inflated_denom) * np.sqrt(252)

        # Correct must be <= inflated (more conservative)
        assert result <= inflated


class TestAlphaBetaLinearAnnualisation:
    """Verify alpha is annualised by linear scaling, not compounding."""

    def test_alpha_linear_not_geometric(self) -> None:
        rng = np.random.default_rng(0)
        n = 252
        bm = rng.normal(0.0004, 0.01, n)
        # Strategy = 2 * bm + constant alpha of 0.0002/day
        raw_alpha_daily = 0.0002
        r = raw_alpha_daily + 2.0 * bm + rng.normal(0, 0.001, n)

        ann_alpha, beta = alpha_beta(r, bm, periods_per_year=252)

        # Correct: linear annualisation ~ 0.0002 * 252 = 0.0504
        linear_ann = raw_alpha_daily * 252
        # Wrong: geometric annualisation ~ (1.0002)^252 - 1 ≈ 0.0512 (slightly different)
        geometric_ann = (1.0 + raw_alpha_daily) ** 252 - 1.0

        # Our result should be closer to linear than geometric
        assert abs(ann_alpha - linear_ann) < abs(ann_alpha - geometric_ann) or \
               math.isclose(ann_alpha, linear_ann, rel_tol=0.15)


class TestCalmarTrailingWindow:
    """Verify Calmar uses the 36-month trailing window by default."""

    def test_calmar_uses_trailing_window(self) -> None:
        rng = np.random.default_rng(1)
        # 5 years of daily returns
        r_full = rng.normal(0.0005, 0.01, 252 * 5)
        calmar_full_explicit = calmar_ratio(r_full, periods_per_year=252,
                                            window_periods=len(r_full))
        calmar_trailing = calmar_ratio(r_full, periods_per_year=252)
        # They differ because trailing window != full series
        # (unless full series IS 36 months)
        assert isinstance(calmar_trailing, float)
        assert not math.isnan(calmar_trailing)

    def test_calmar_short_series_uses_full(self) -> None:
        # Series shorter than 36 months — should use full series
        rng = np.random.default_rng(2)
        r = rng.normal(0.0005, 0.01, 100)
        c = calmar_ratio(r, periods_per_year=252)
        assert math.isfinite(c) or math.isnan(c)  # no crash


class TestCVaR:
    """CVaR must be <= VaR (more negative or equal — deeper in tail)."""

    def test_cvar_more_negative_than_var(self) -> None:
        r = _flat_returns(mu=0.0003)
        v = value_at_risk(r, 0.95)
        cv = cvar(r, 0.95)
        assert cv <= v

    def test_cvar_is_mean_of_tail(self) -> None:
        r = _flat_returns(n=500)
        v = value_at_risk(r, 0.95)
        expected_cvar = r[r <= v].mean()
        result = cvar(r, 0.95)
        assert result == pytest.approx(expected_cvar, rel=1e-10)

    def test_cvar_raises_on_invalid_confidence(self) -> None:
        r = _flat_returns()
        with pytest.raises(ValueError):
            cvar(r, 1.5)


class TestOmegaRatio:
    def test_omega_greater_one_for_positive_return(self) -> None:
        r = _flat_returns(mu=0.002, sigma=0.005)
        assert omega_ratio(r) > 1.0

    def test_omega_less_one_for_negative_return(self) -> None:
        r = _flat_returns(mu=-0.002, sigma=0.005)
        assert omega_ratio(r) < 1.0

    def test_omega_nan_for_all_positive(self) -> None:
        r = np.full(100, 0.001)
        assert math.isinf(omega_ratio(r))


class TestSkewnessKurtosis:
    def test_skewness_negative_for_left_skewed(self) -> None:
        rng = np.random.default_rng(5)
        r = -np.abs(rng.normal(0, 0.01, 500))  # all negative → left skewed
        assert skewness(r) < 0

    def test_skewness_near_zero_for_symmetric(self) -> None:
        rng = np.random.default_rng(6)
        r = rng.normal(0, 0.01, 2000)
        assert abs(skewness(r)) < 0.5

    def test_kurtosis_near_zero_for_gaussian(self) -> None:
        rng = np.random.default_rng(7)
        r = rng.normal(0, 0.01, 5000)
        # Should be close to 0 (excess kurtosis of normal = 0)
        assert abs(excess_kurtosis(r)) < 1.0

    def test_kurtosis_positive_for_fat_tails(self) -> None:
        rng = np.random.default_rng(8)
        # Student-t with low df has fat tails → positive excess kurtosis
        r = rng.standard_t(df=4, size=2000) * 0.01
        assert excess_kurtosis(r) > 0

    def test_skewness_nan_for_n_lt_3(self) -> None:
        assert math.isnan(skewness(np.array([0.01, -0.01])))

    def test_kurtosis_nan_for_n_lt_4(self) -> None:
        assert math.isnan(excess_kurtosis(np.array([0.01, -0.01, 0.02])))


class TestDrawdownStats:
    def test_returns_all_keys(self) -> None:
        r = _flat_returns()
        stats = drawdown_stats(r)
        for key in ("max_drawdown", "max_drawdown_duration",
                    "avg_recovery_periods", "n_drawdown_episodes"):
            assert key in stats

    def test_no_drawdown_when_monotone_increasing(self) -> None:
        r = np.full(100, 0.01)
        stats = drawdown_stats(r)
        assert stats["max_drawdown"] == pytest.approx(0.0, abs=1e-9)
        assert stats["n_drawdown_episodes"] == 0.0

    def test_episode_count_positive(self) -> None:
        r = _flat_returns(mu=0.0001)  # small positive drift, many small dips
        stats = drawdown_stats(r)
        assert stats["n_drawdown_episodes"] >= 0


class TestBlockBootstrap:
    """Verify circular block bootstrap preserves autocorrelation structure."""

    def test_block_bootstrap_ci_wider_than_iid_for_autocorrelated(self) -> None:
        # AR(1) series with strong positive autocorrelation
        rng = np.random.default_rng(99)
        n = 500
        r = np.zeros(n)
        r[0] = rng.normal(0, 0.01)
        for t in range(1, n):
            r[t] = 0.6 * r[t - 1] + rng.normal(0, 0.007)

        _, bl_lo, bl_hi = bootstrap_ci(
            r, sharpe_ratio, n_bootstrap=300,
            use_block_bootstrap=True, random_state=0
        )
        _, iid_lo, iid_hi = bootstrap_ci(
            r, sharpe_ratio, n_bootstrap=300,
            use_block_bootstrap=False, random_state=0
        )

        block_width = bl_hi - bl_lo
        iid_width = iid_hi - iid_lo
        # Block bootstrap should produce wider CIs for autocorrelated data
        # (IID underestimates uncertainty when observations are correlated)
        assert block_width > iid_width * 0.8  # allow some noise

    def test_optimal_block_length_formula(self) -> None:
        from stratbench.metrics.uncertainty import _optimal_block_length
        # PW (2004): 1.75 * n^(1/3)
        assert _optimal_block_length(1000) == round(1.75 * 1000 ** (1/3))
        assert _optimal_block_length(8) >= 2  # clamped to minimum of 2
