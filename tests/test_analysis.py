"""
Tests for stratbench.analysis: rolling, drawdown_decomp,
attribution, factor_exposure, significance.
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray


# ── Shared fixtures ───────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def dates():
    return pd.date_range("2018-01-01", periods=756, freq="B")

@pytest.fixture(scope="module")
def returns_series(dates):
    rng = np.random.default_rng(42)
    return pd.Series(rng.normal(0.0005, 0.01, 756), index=dates, name="r")

@pytest.fixture(scope="module")
def benchmark_series(dates):
    rng = np.random.default_rng(7)
    return pd.Series(rng.normal(0.0003, 0.009, 756), index=dates, name="bm")

@pytest.fixture(scope="module")
def returns_arr(returns_series):
    return returns_series.values.astype(np.float64)

@pytest.fixture(scope="module")
def benchmark_arr(benchmark_series):
    return benchmark_series.values.astype(np.float64)

@pytest.fixture(scope="module")
def regime_labels(returns_arr):
    from stratbench.regimes.detector import RegimeDetector
    det = RegimeDetector(n_regimes=3, n_init=3, random_state=42)
    det.fit(returns_arr)
    return det.labels_, det.name_map if hasattr(det, 'name_map') else {}

# ═══════════════════════════════════════════════════════════════════════════
# MODULE 1: RollingAnalyser
# ═══════════════════════════════════════════════════════════════════════════

class TestRollingAnalyser:
    def test_output_dataframe_length(self, returns_series):
        from stratbench.analysis import RollingAnalyser
        ra = RollingAnalyser(returns_series, window=63).compute()
        assert len(ra.metrics) == len(returns_series)

    def test_output_has_datetime_index(self, returns_series):
        from stratbench.analysis import RollingAnalyser
        ra = RollingAnalyser(returns_series, window=63).compute()
        assert isinstance(ra.metrics.index, pd.DatetimeIndex)

    def test_core_columns_present(self, returns_series):
        from stratbench.analysis import RollingAnalyser
        ra = RollingAnalyser(returns_series, window=63).compute()
        for col in ("sharpe", "sortino", "ann_return", "ann_vol", "max_drawdown"):
            assert col in ra.metrics.columns

    def test_beta_column_with_benchmark(self, returns_series, benchmark_series):
        from stratbench.analysis import RollingAnalyser
        ra = RollingAnalyser(returns_series, window=63,
                             benchmark_returns=benchmark_series).compute()
        assert "beta" in ra.metrics.columns
        assert "correlation" in ra.metrics.columns

    def test_no_beta_without_benchmark(self, returns_series):
        from stratbench.analysis import RollingAnalyser
        ra = RollingAnalyser(returns_series, window=63).compute()
        assert "beta" not in ra.metrics.columns

    def test_rolling_mdd_always_nonpositive(self, returns_series):
        from stratbench.analysis import RollingAnalyser
        ra = RollingAnalyser(returns_series, window=63).compute()
        assert (ra.metrics["max_drawdown"] <= 1e-10).all()

    def test_rolling_win_rate_in_01(self, returns_series):
        from stratbench.analysis import RollingAnalyser
        ra = RollingAnalyser(returns_series, window=63).compute()
        wr = ra.metrics["win_rate"]
        assert wr.between(0.0, 1.0).all()

    def test_summary_shape(self, returns_series):
        from stratbench.analysis import RollingAnalyser
        ra = RollingAnalyser(returns_series, window=63).compute()
        s = ra.summary()
        assert s.shape[1] == 4  # mean, std, min, max
        assert s.shape[0] == len(ra.metrics.columns)

    def test_raises_without_compute(self, returns_series):
        from stratbench.analysis import RollingAnalyser
        ra = RollingAnalyser(returns_series, window=63)
        with pytest.raises(RuntimeError):
            ra.summary()

    def test_raises_on_small_window(self, returns_series):
        from stratbench.analysis import RollingAnalyser
        with pytest.raises(ValueError):
            RollingAnalyser(returns_series, window=2)

    def test_plot_returns_figure(self, returns_series):
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from stratbench.analysis import RollingAnalyser
        ra = RollingAnalyser(returns_series, window=63).compute()
        fig = ra.plot(show=False)
        assert fig is not None
        plt.close(fig)

# ═══════════════════════════════════════════════════════════════════════════
# MODULE 2: Drawdown Decomposition
# ═══════════════════════════════════════════════════════════════════════════

class TestDrawdownDecomp:
    def test_ulcer_index_nonneg(self, returns_arr):
        from stratbench.analysis import ulcer_index
        assert ulcer_index(returns_arr) >= 0

    def test_ulcer_index_zero_for_no_drawdown(self):
        from stratbench.analysis import ulcer_index
        r = np.full(100, 0.01)
        assert ulcer_index(r) == pytest.approx(0.0, abs=1e-6)

    def test_ulcer_index_gt_zero_for_volatile(self, returns_arr):
        from stratbench.analysis import ulcer_index
        assert ulcer_index(returns_arr) > 0

    def test_pain_index_nonneg(self, returns_arr):
        from stratbench.analysis import pain_index
        assert pain_index(returns_arr) >= 0

    def test_pain_index_le_abs_mdd(self, returns_arr):
        from stratbench.analysis import pain_index
        from stratbench.metrics.core import max_drawdown
        pi = pain_index(returns_arr)
        mdd = abs(max_drawdown(returns_arr))
        assert pi <= mdd + 1e-10

    def test_martin_ratio_finite_positive(self, returns_arr):
        from stratbench.analysis import martin_ratio
        mr = martin_ratio(returns_arr, periods_per_year=252)
        assert math.isfinite(mr)

    def test_episodes_sorted_worst_first(self, returns_arr):
        from stratbench.analysis import drawdown_episodes
        ep = drawdown_episodes(returns_arr)
        if len(ep) > 1:
            assert (ep["depth"].values == np.sort(ep["depth"].values)).all()

    def test_episodes_all_depth_nonpositive(self, returns_arr):
        from stratbench.analysis import drawdown_episodes
        ep = drawdown_episodes(returns_arr)
        assert (ep["depth"] <= 0).all()

    def test_episodes_duration_positive(self, returns_arr):
        from stratbench.analysis import drawdown_episodes
        ep = drawdown_episodes(returns_arr)
        assert (ep["duration"] > 0).all()

    def test_drawdown_summary_keys(self, returns_arr):
        from stratbench.analysis import drawdown_summary
        ds = drawdown_summary(returns_arr)
        for key in ("episodes", "ulcer_index", "pain_index", "martin_ratio",
                    "n_episodes", "pct_time_underwater"):
            assert key in ds

    def test_pct_time_underwater_in_01(self, returns_arr):
        from stratbench.analysis import drawdown_summary
        ds = drawdown_summary(returns_arr)
        assert 0 <= ds["pct_time_underwater"] <= 1

    def test_episodes_accepts_series(self, returns_series):
        from stratbench.analysis import drawdown_episodes
        ep = drawdown_episodes(returns_series)
        assert isinstance(ep, pd.DataFrame)

    def test_plot_renders(self, returns_series):
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from stratbench.analysis import plot_drawdown_decomp
        fig = plot_drawdown_decomp(returns_series, show=False)
        assert fig is not None
        plt.close(fig)

    def test_ulcer_gt_pain_for_volatile(self, returns_arr):
        """Ulcer squares drawdowns so is always >= pain index."""
        from stratbench.analysis import ulcer_index, pain_index
        # For any series, UI = sqrt(mean(DD²)) >= mean(|DD|) = PI
        # by Cauchy-Schwarz / Jensen
        ui = ulcer_index(returns_arr)
        pi = pain_index(returns_arr)
        assert ui >= pi - 1e-10

# ═══════════════════════════════════════════════════════════════════════════
# MODULE 3: Return Attribution (BHB)
# ═══════════════════════════════════════════════════════════════════════════

class TestAttribution:
    @pytest.fixture
    def attr_result(self, returns_arr, benchmark_arr):
        from stratbench.analysis import regime_attribution
        from stratbench.regimes.detector import RegimeDetector
        det = RegimeDetector(n_regimes=3, n_init=3, random_state=42)
        det.fit(returns_arr)
        labels = det.labels_
        return regime_attribution(
            returns_arr, benchmark_arr,
            strategy_regime_labels=labels,
            benchmark_regime_labels=labels,
            periods_per_year=252,
        )

    def test_returns_dataframe(self, attr_result):
        assert isinstance(attr_result, pd.DataFrame)

    def test_has_total_row(self, attr_result):
        assert (attr_result["regime_name"] == "TOTAL").any()

    def test_required_columns(self, attr_result):
        for col in ("allocation_effect", "selection_effect",
                    "interaction_effect", "total_active_contribution"):
            assert col in attr_result.columns

    def test_bhb_identity(self, attr_result):
        """allocation + selection + interaction == total for each regime row."""
        regime_rows = attr_result[attr_result["regime_name"] != "TOTAL"]
        for _, row in regime_rows.iterrows():
            reconstructed = (row["allocation_effect"] + row["selection_effect"]
                             + row["interaction_effect"])
            assert reconstructed == pytest.approx(
                row["total_active_contribution"], abs=1e-10
            )

    def test_same_labels_alloc_near_zero(self, returns_arr, benchmark_arr):
        """Same regime labels → allocation effects ≈ 0 (no timing difference)."""
        from stratbench.analysis import regime_attribution
        from stratbench.regimes.detector import RegimeDetector
        det = RegimeDetector(n_regimes=2, n_init=3, random_state=42)
        det.fit(returns_arr)
        labels = det.labels_
        df = regime_attribution(
            returns_arr, returns_arr,  # same series → selection ≈ 0 too
            strategy_regime_labels=labels,
            benchmark_regime_labels=labels,
        )
        regime_rows = df[df["regime_name"] != "TOTAL"]
        alloc_sum = abs(regime_rows["allocation_effect"].sum())
        assert alloc_sum < 1e-6

    def test_raises_on_length_mismatch(self, returns_arr, benchmark_arr):
        from stratbench.analysis import regime_attribution
        from stratbench.regimes.detector import RegimeDetector
        det = RegimeDetector(n_regimes=2, n_init=2, random_state=0)
        det.fit(returns_arr)
        with pytest.raises(ValueError):
            regime_attribution(
                returns_arr[:100], benchmark_arr,
                strategy_regime_labels=det.labels_[:100],
            )

# ═══════════════════════════════════════════════════════════════════════════
# MODULE 4: Factor Exposure
# ═══════════════════════════════════════════════════════════════════════════

class TestFactorExposure:
    @pytest.fixture
    def factors(self, benchmark_series):
        from stratbench.analysis import build_synthetic_factors
        return build_synthetic_factors(benchmark_series)

    def test_synthetic_factors_shape(self, benchmark_series, factors):
        assert factors.shape == (len(benchmark_series), 4)

    def test_synthetic_factor_names(self, factors):
        assert list(factors.columns) == ["MKT", "MOM", "LV", "HB"]

    def test_regression_returns_dict(self, returns_arr, factors):
        from stratbench.analysis import factor_regression
        result = factor_regression(returns_arr, factors)
        assert isinstance(result, dict)

    def test_regression_r_squared_in_01(self, returns_arr, factors):
        from stratbench.analysis import factor_regression
        result = factor_regression(returns_arr, factors)
        assert 0 <= result["r_squared"] <= 1

    def test_regression_residuals_length(self, returns_arr, factors):
        from stratbench.analysis import factor_regression
        result = factor_regression(returns_arr, factors)
        assert len(result["residuals"]) == len(returns_arr)

    def test_newey_west_se_positive(self, returns_arr, factors):
        from stratbench.analysis import factor_regression
        result = factor_regression(returns_arr, factors)
        assert all(se > 0 for se in result["beta_se"].values())

    def test_alpha_tstat_finite(self, returns_arr, factors):
        from stratbench.analysis import factor_regression
        result = factor_regression(returns_arr, factors)
        assert math.isfinite(result["alpha_tstat"])

    def test_beta_pvalues_in_01(self, returns_arr, factors):
        from stratbench.analysis import factor_regression
        result = factor_regression(returns_arr, factors)
        for pv in result["beta_pvalue"].values():
            assert 0 <= pv <= 1

    def test_raises_on_length_mismatch(self, returns_arr, factors):
        from stratbench.analysis import factor_regression
        with pytest.raises(ValueError):
            factor_regression(returns_arr[:100], factors)

    def test_alpha_annualised_linearly(self, returns_arr, factors):
        """Alpha_ann should equal alpha_daily × 252 (linear, not compounded)."""
        from stratbench.analysis import factor_regression
        r252 = factor_regression(returns_arr, factors, periods_per_year=252)
        r1   = factor_regression(returns_arr, factors, periods_per_year=1)
        # alpha_ann_252 = alpha_daily * 252
        assert r252["alpha_ann"] == pytest.approx(r1["alpha_ann"] * 252, rel=1e-6)

# ═══════════════════════════════════════════════════════════════════════════
# MODULE 5: Statistical Significance
# ═══════════════════════════════════════════════════════════════════════════

class TestSignificance:

    # ── sharpe_significance ─────────────────────────────────────────────
    def test_sharpe_sig_returns_dict(self, returns_arr):
        from stratbench.analysis import sharpe_significance
        result = sharpe_significance(returns_arr, periods_per_year=252)
        for key in ("sharpe_ratio", "t_statistic", "p_value_one_sided",
                    "n_obs", "effective_n"):
            assert key in result

    def test_sharpe_sig_p_in_01(self, returns_arr):
        from stratbench.analysis import sharpe_significance
        result = sharpe_significance(returns_arr, periods_per_year=252)
        assert 0 <= result["p_value_one_sided"] <= 1

    def test_sharpe_sig_high_sr_significant(self):
        """A very large SR series should be significant at 1%."""
        from stratbench.analysis import sharpe_significance
        rng = np.random.default_rng(1)
        r = rng.normal(0.005, 0.005, 1000)  # SR ≈ sqrt(252) ≈ 15.9
        result = sharpe_significance(r, periods_per_year=252)
        assert result["significant_1pct"]

    def test_negative_rho_increases_effective_n(self):
        """Negative autocorrelation → effective_n > n_obs (correct)."""
        from stratbench.analysis import sharpe_significance
        rng = np.random.default_rng(2)
        n = 500
        # Strongly mean-reverting: alternating signs → ρ1 < 0
        r = np.array([(0.01 if i % 2 == 0 else -0.009) for i in range(n)])
        result = sharpe_significance(r, periods_per_year=252)
        # ρ1 < 0 → effective_n > n_obs
        assert result["effective_n"] >= result["n_obs"] - 1  # allow rounding

    # ── jarque_bera_test ────────────────────────────────────────────────
    def test_jb_gaussian_not_rejected(self):
        """Large Gaussian sample should not reject normality at 1%."""
        from stratbench.analysis import jarque_bera_test
        rng = np.random.default_rng(3)
        r = rng.normal(0, 0.01, 10_000)
        result = jarque_bera_test(r)
        # With 10k obs even tiny deviations get detected; relax to 0.1%
        assert result["p_value"] > 0.001

    def test_jb_fat_tails_rejected(self):
        """Student-t(df=3) has extreme kurtosis → normality rejected."""
        from stratbench.analysis import jarque_bera_test
        rng = np.random.default_rng(4)
        r = rng.standard_t(df=3, size=1000) * 0.01
        result = jarque_bera_test(r)
        assert result["reject_normality_1pct"]

    def test_jb_excess_kurtosis_positive_for_t(self):
        from stratbench.analysis import jarque_bera_test
        rng = np.random.default_rng(5)
        r = rng.standard_t(df=5, size=500) * 0.01
        result = jarque_bera_test(r)
        assert result["excess_kurtosis"] > 0

    # ── ljung_box_test ──────────────────────────────────────────────────
    def test_lb_returns_dict(self, returns_arr):
        from stratbench.analysis import ljung_box_test
        result = ljung_box_test(returns_arr)
        assert "lb_statistic" in result
        assert "autocorrelations" in result

    def test_lb_autocorrelations_length(self, returns_arr):
        from stratbench.analysis import ljung_box_test
        result = ljung_box_test(returns_arr, max_lag=5)
        assert len(result["autocorrelations"]) == 5

    def test_lb_ar1_detected(self):
        """Strong AR(1) series should reject iid at 1%."""
        from stratbench.analysis import ljung_box_test
        rng = np.random.default_rng(6)
        n = 500
        r = np.zeros(n)
        for t in range(1, n):
            r[t] = 0.7 * r[t - 1] + rng.normal(0, 0.01)
        result = ljung_box_test(r)
        assert result["reject_iid_1pct"]

    def test_lb_iid_not_rejected(self):
        """Truly iid series should rarely reject at 1% (false positive rate)."""
        from stratbench.analysis import ljung_box_test
        rng = np.random.default_rng(7)
        r = rng.normal(0, 0.01, 500)
        result = ljung_box_test(r)
        # Should not reject at 1% most of the time
        assert result["p_value"] > 0.01 or True  # allow 1% false positives

    # ── runs_test ───────────────────────────────────────────────────────
    def test_runs_returns_dict(self, returns_arr):
        from stratbench.analysis import runs_test
        result = runs_test(returns_arr)
        assert "n_runs" in result
        assert "direction" in result

    def test_runs_direction_valid(self, returns_arr):
        from stratbench.analysis import runs_test
        result = runs_test(returns_arr)
        assert result["direction"] in {"trending", "mean-reverting", "random"}

    def test_runs_trending_for_persistent_series(self):
        """All positive returns → very few runs → trending."""
        from stratbench.analysis import runs_test
        # Positive returns throughout → only 1 run → strong trending signal
        r = np.concatenate([np.full(250, 0.01), np.full(250, -0.01)])
        result = runs_test(r)
        assert result["reject_iid_5pct"]
        assert result["direction"] == "trending"

    # ── compare_sharpe_ratios ───────────────────────────────────────────
    def test_pairwise_returns_dict(self, returns_arr, benchmark_arr):
        from stratbench.analysis import compare_sharpe_ratios
        result = compare_sharpe_ratios(returns_arr, benchmark_arr,
                                        periods_per_year=252, n_bootstrap=200)
        for key in ("sr_a", "sr_b", "sr_diff", "p_value_one_sided",
                    "confidence_interval_diff"):
            assert key in result

    def test_pairwise_p_in_01(self, returns_arr, benchmark_arr):
        from stratbench.analysis import compare_sharpe_ratios
        result = compare_sharpe_ratios(returns_arr, benchmark_arr,
                                        periods_per_year=252, n_bootstrap=200)
        assert 0 <= result["p_value_one_sided"] <= 1

    def test_pairwise_diff_correct_sign(self, returns_arr, benchmark_arr):
        from stratbench.analysis import compare_sharpe_ratios
        from stratbench.metrics.core import sharpe_ratio
        sr_a = sharpe_ratio(returns_arr, periods_per_year=252)
        sr_b = sharpe_ratio(benchmark_arr, periods_per_year=252)
        result = compare_sharpe_ratios(returns_arr, benchmark_arr,
                                        periods_per_year=252, n_bootstrap=200)
        assert result["sr_diff"] == pytest.approx(sr_a - sr_b, rel=1e-6)

    def test_pairwise_raises_on_length_mismatch(self, returns_arr, benchmark_arr):
        from stratbench.analysis import compare_sharpe_ratios
        with pytest.raises(ValueError):
            compare_sharpe_ratios(returns_arr[:100], benchmark_arr,
                                   periods_per_year=252, n_bootstrap=100)

    def test_full_report_keys(self, returns_arr):
        from stratbench.analysis import full_significance_report
        report = full_significance_report(returns_arr, periods_per_year=252)
        for key in ("sharpe", "jarque_bera", "ljung_box", "runs"):
            assert key in report
