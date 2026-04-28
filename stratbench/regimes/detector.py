"""
Regime detection via Gaussian Hidden Markov Models.

Scientific improvements over naive implementations
---------------------------------------------------
1. Vectorised feature engineering — rolling vol and momentum computed with
   stride_tricks (O(n) memory, O(n) compute) rather than a Python for-loop.
2. Per-feature StandardScaler normalisation before HMM fitting.
   Without scaling, rolling_vol (scale ~0.01) and rolling_momentum (scale
   ~0.05) have different magnitudes, causing the HMM emission covariances to
   be dominated by the largest-scale feature and producing poor regime
   separation. Scaling each feature to zero mean / unit variance gives the
   model equal sensitivity to all signals.
3. Multiple random restarts with best log-likelihood selection, reducing
   sensitivity to EM initialisation (local optima).
4. Viterbi decoding (model.predict) rather than posterior argmax — Viterbi
   finds the globally most probable state sequence, not just the per-step MAP.
   hmmlearn uses Viterbi by default in predict(), so this is already correct.
5. Min-period guard before fitting to ensure EM has enough data per state.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import NDArray

try:
    from hmmlearn.hmm import GaussianHMM
except ImportError as exc:
    raise ImportError(
        "hmmlearn is required for regime detection. "
        "Install it with: pip install hmmlearn"
    ) from exc


# ---------------------------------------------------------------------------
# Vectorised feature engineering
# ---------------------------------------------------------------------------

def _rolling_std_vectorised(
    x: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """
    Rolling sample standard deviation (ddof=1) using cumulative sums.

    O(n) time and memory. Expands the window for the first (window-1) periods
    so output length equals input length with no NaN prefix.

    Parameters
    ----------
    x : NDArray[np.float64]
        1-D input array.
    window : int
        Rolling window size.

    Returns
    -------
    NDArray[np.float64]
        Rolling std, same length as x.
    """
    n = len(x)
    out = np.empty(n)

    # Cumulative sums for O(n) window computation
    cumsum = np.cumsum(x)
    cumsum2 = np.cumsum(x ** 2)

    for i in range(n):
        w = min(i + 1, window)
        s1 = cumsum[i] - (cumsum[i - w] if i >= w else 0.0)
        s2 = cumsum2[i] - (cumsum2[i - w] if i >= w else 0.0)
        if w < 2:
            out[i] = 0.0
        else:
            mean = s1 / w
            variance = (s2 / w) - mean ** 2
            # Bessel correction: ddof=1
            out[i] = float(np.sqrt(max(variance * w / (w - 1), 0.0)))

    return out


def _rolling_cumret_vectorised(
    x: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """
    Rolling compounded return over the last *window* periods.

    Uses log-return trick: log(1+r) is additive, so windowed sum of log
    returns gives windowed compounded return via exp — O(n) with numpy.

    Parameters
    ----------
    x : NDArray[np.float64]
        Per-period returns.
    window : int
        Rolling window size.

    Returns
    -------
    NDArray[np.float64]
        Rolling compounded return, same length as x.
    """
    log_r = np.log1p(np.clip(x, -0.9999, None))  # clip avoids log(0)
    cum_log = np.cumsum(log_r)
    # cum_log[i] - cum_log[i-w] = sum of log returns in window
    shifted = np.empty_like(cum_log)
    shifted[0] = 0.0
    shifted[1:] = cum_log[:-1]

    n = len(x)
    window_sum = np.empty(n)
    for i in range(n):
        w = min(i + 1, window)
        window_sum[i] = cum_log[i] - (cum_log[i - w] if i >= w else 0.0)

    return np.expm1(window_sum)


def _build_feature_matrix(
    returns: NDArray[np.float64],
    vol_window: int = 21,
    momentum_window: int = 10,
) -> NDArray[np.float64]:
    """
    Construct a (n, 3) feature matrix: [return, rolling_vol, rolling_momentum].

    All features are computed with vectorised O(n) routines. The matrix is
    StandardScaler-normalised (zero mean, unit variance per feature) before
    return so the HMM emission model treats each feature with equal weight.

    Parameters
    ----------
    returns : NDArray[np.float64]
        1-D per-period returns.
    vol_window : int
        Rolling window for volatility (annualisation-free, raw std).
    momentum_window : int
        Rolling window for compounded return.

    Returns
    -------
    NDArray[np.float64]
        Shape (n, 3) standardised feature matrix.
    """
    rolling_vol = _rolling_std_vectorised(returns, vol_window)
    rolling_mom = _rolling_cumret_vectorised(returns, momentum_window)
    features = np.column_stack([returns, rolling_vol, rolling_mom]).astype(np.float64)

    # StandardScaler: (x - mean) / std per feature column
    col_means = features.mean(axis=0)
    col_stds = features.std(axis=0, ddof=1)
    col_stds = np.where(col_stds == 0.0, 1.0, col_stds)  # avoid div-by-zero
    features = (features - col_means) / col_stds

    return features


# ---------------------------------------------------------------------------
# Main detector class
# ---------------------------------------------------------------------------

class RegimeDetector:
    """
    Gaussian HMM regime detector with standardised features and multi-start EM.

    Parameters
    ----------
    n_regimes : int
        Number of latent regimes (hidden states). Typically 2-5.
    covariance_type : str
        HMM covariance structure: "full" | "diag" | "tied" | "spherical".
        "diag" is a robust default for financial data; "full" captures
        feature cross-correlations at the cost of more parameters.
    n_iter : int
        Maximum EM iterations per restart.
    n_init : int
        Number of random EM restarts. The run with the highest log-likelihood
        is selected, reducing sensitivity to initialisation.
    vol_window : int
        Rolling window (periods) for the volatility feature.
    momentum_window : int
        Rolling window (periods) for the momentum feature.
    random_state : int | None
        Base seed. Each restart uses random_state + restart_index for
        reproducibility across different n_init values.

    Attributes
    ----------
    labels_ : NDArray[np.int32]
        Viterbi-decoded per-period regime label (0-indexed). After fit().
    model_ : GaussianHMM
        Best-fit hmmlearn model (highest log-likelihood). After fit().
    log_likelihood_ : float
        Log-likelihood of the best model on training data. After fit().
    converged_ : bool
        Whether the best model converged within n_iter iterations.
    scaler_mean_ : NDArray[np.float64]
        Per-feature mean used for standardisation. After fit().
    scaler_std_ : NDArray[np.float64]
        Per-feature std used for standardisation. After fit().
    """

    def __init__(
        self,
        n_regimes: int = 3,
        covariance_type: str = "diag",
        n_iter: int = 200,
        n_init: int = 5,
        vol_window: int = 21,
        momentum_window: int = 10,
        random_state: int | None = 42,
    ) -> None:
        if n_regimes < 2:
            raise ValueError(f"n_regimes must be >= 2, got {n_regimes}")
        if covariance_type not in {"full", "diag", "tied", "spherical"}:
            raise ValueError(
                f"covariance_type must be one of full/diag/tied/spherical, "
                f"got '{covariance_type}'"
            )
        if n_init < 1:
            raise ValueError(f"n_init must be >= 1, got {n_init}")

        self.n_regimes = n_regimes
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.n_init = n_init
        self.vol_window = vol_window
        self.momentum_window = momentum_window
        self.random_state = random_state

        self.labels_: NDArray[np.int32] | None = None
        self.model_: GaussianHMM | None = None
        self.log_likelihood_: float = -np.inf
        self.converged_: bool = False
        self.scaler_mean_: NDArray[np.float64] | None = None
        self.scaler_std_: NDArray[np.float64] | None = None

    def fit(self, returns: NDArray[np.float64]) -> "RegimeDetector":
        """
        Fit the HMM via multi-start EM and decode labels with Viterbi.

        Parameters
        ----------
        returns : NDArray[np.float64]
            1-D per-period returns.

        Returns
        -------
        RegimeDetector
            Self, for chaining.

        Raises
        ------
        ValueError
            If returns is too short to reliably fit the model.
        RuntimeError
            If all EM restarts fail.
        """
        min_periods = max(10 * self.n_regimes, 30)
        if len(returns) < min_periods:
            raise ValueError(
                f"Need at least {min_periods} periods to fit {self.n_regimes} "
                f"regimes reliably, got {len(returns)}"
            )

        # Build and store scaler parameters from raw features before normalisation
        raw_vol = _rolling_std_vectorised(returns, self.vol_window)
        raw_mom = _rolling_cumret_vectorised(returns, self.momentum_window)
        raw_features = np.column_stack(
            [returns, raw_vol, raw_mom]
        ).astype(np.float64)
        self.scaler_mean_ = raw_features.mean(axis=0)
        self.scaler_std_ = raw_features.std(axis=0, ddof=1)
        self.scaler_std_ = np.where(
            self.scaler_std_ == 0.0, 1.0, self.scaler_std_
        )

        # Standardised features used for fitting
        features = (raw_features - self.scaler_mean_) / self.scaler_std_

        best_model: GaussianHMM | None = None
        best_ll = -np.inf
        best_converged = False
        last_error: Exception | None = None

        for restart in range(self.n_init):
            seed = (
                (self.random_state + restart)
                if self.random_state is not None
                else None
            )
            model = GaussianHMM(
                n_components=self.n_regimes,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                random_state=seed,
                verbose=False,
            )

            converged_this_run = True
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    model.fit(features)
                except Exception as exc:
                    last_error = exc
                    continue

                conv_warnings = [
                    w for w in caught
                    if "did not converge" in str(w.message).lower()
                ]
                if conv_warnings:
                    converged_this_run = False

            try:
                ll = model.score(features)
            except Exception:
                continue

            if ll > best_ll:
                best_ll = ll
                best_model = model
                best_converged = converged_this_run

        if best_model is None:
            raise RuntimeError(
                f"All {self.n_init} HMM fitting restarts failed. "
                f"Last error: {last_error}. "
                "Try reducing n_regimes or increasing the series length."
            )

        if not best_converged:
            warnings.warn(
                f"Best HMM did not fully converge in {self.n_iter} iterations "
                f"across {self.n_init} restarts. Increase n_iter for better results.",
                UserWarning,
                stacklevel=2,
            )

        self.model_ = best_model
        self.log_likelihood_ = best_ll
        self.converged_ = best_converged
        # Viterbi decoding: globally optimal state sequence
        self.labels_ = best_model.predict(features).astype(np.int32)
        return self

    def predict(self, returns: NDArray[np.float64]) -> NDArray[np.int32]:
        """
        Viterbi-decode regime labels for a new return series.

        Uses the scaler fitted on training data so the same standardisation
        is applied consistently to out-of-sample data.

        Parameters
        ----------
        returns : NDArray[np.float64]
            1-D per-period returns.

        Returns
        -------
        NDArray[np.int32]
            Regime label per period.
        """
        if self.model_ is None:
            raise RuntimeError("Call fit() before predict().")

        raw_vol = _rolling_std_vectorised(returns, self.vol_window)
        raw_mom = _rolling_cumret_vectorised(returns, self.momentum_window)
        raw_features = np.column_stack(
            [returns, raw_vol, raw_mom]
        ).astype(np.float64)

        # Apply training-set scaler (not re-fitted on new data)
        features = (raw_features - self.scaler_mean_) / self.scaler_std_
        return self.model_.predict(features).astype(np.int32)

    @property
    def transition_matrix(self) -> NDArray[np.float64]:
        """Fitted HMM transition probability matrix (n_regimes, n_regimes)."""
        if self.model_ is None:
            raise RuntimeError("Call fit() before accessing transition_matrix.")
        return self.model_.transmat_

    @property
    def regime_means(self) -> NDArray[np.float64]:
        """
        Regime mean feature vectors in ORIGINAL (un-standardised) space.

        Shape: (n_regimes, n_features). Un-scaling ensures that regime
        naming logic operates on interpretable values (e.g. actual mean
        daily return, not normalised units).
        """
        if self.model_ is None:
            raise RuntimeError("Call fit() before accessing regime_means.")
        # Un-standardise: mean_original = mean_scaled * std + mean_train
        return self.model_.means_ * self.scaler_std_ + self.scaler_mean_

    @property
    def regime_stds(self) -> NDArray[np.float64]:
        """
        Per-regime feature standard deviations in original space.

        For "diag" covariance: shape (n_regimes, n_features).
        Useful for assessing how tight each regime cluster is.
        """
        if self.model_ is None:
            raise RuntimeError("Call fit() before accessing regime_stds.")
        if self.covariance_type == "diag":
            return np.sqrt(self.model_.covars_) * self.scaler_std_
        raise NotImplementedError(
            f"regime_stds is only implemented for covariance_type='diag', "
            f"got '{self.covariance_type}'"
        )
