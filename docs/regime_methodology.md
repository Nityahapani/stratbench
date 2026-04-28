# Regime Detection Methodology

## Why regimes matter

Standard backtesting tools evaluate strategies over the full history and report a single Sharpe ratio, Calmar, and drawdown. This is misleading. A momentum strategy might have a Sharpe of 1.2 overall, but a Sharpe of 2.1 during trending markets and -0.4 during choppy, mean-reverting periods. The aggregate number hides both the real strength and the real weakness.

StratBench detects distinct market regimes and reports metrics separately for each one, letting you answer:

- Does this strategy work in all environments, or only in one?
- What fraction of future time can I expect to spend in each regime?
- How does the strategy transition between good and bad regimes?

## The model: Gaussian Hidden Markov Model

StratBench uses a **Gaussian Hidden Markov Model (HMM)** via `hmmlearn`. The key idea is:

- The market is modelled as a latent state machine with `n_regimes` hidden states
- Each state has a Gaussian emission distribution over a feature vector
- The model is fit via Expectation-Maximisation (EM / Baum-Welch algorithm)
- Once fit, the Viterbi algorithm labels each period with its most likely state

This is unsupervised — no manual labels required. The model learns the regimes directly from the data.

## Feature engineering

Rather than fitting the HMM on raw returns alone (too noisy), StratBench constructs a 3-dimensional feature vector per period:

| Feature | Description |
|---------|-------------|
| `return` | Raw per-period return |
| `rolling_vol` | Rolling 21-period standard deviation of returns |
| `rolling_momentum` | Rolling 10-period cumulative return |

This gives the model enough signal to distinguish between trending low-volatility environments, high-volatility drawdown periods, and choppy sideways markets.

Rolling windows use expanding windows for the first `max(vol_window, momentum_window) - 1` periods, so no data is dropped and output length always matches input length.

## Regime naming

After fitting, regimes are named based on their mean feature values:

| Condition | Name |
|-----------|------|
| Highest mean return + lowest vol | Bull / Trending |
| Lowest mean return + highest vol | Bear / Crisis |
| Low vol + not highest return | Low-vol Drift |
| High vol + not lowest return | High-vol Chop |
| Other | Mixed / Transitional |

If two regimes share the same characterisation, an index suffix is appended to disambiguate.

## Choosing `n_regimes`

There is no universally correct number. Practical guidance:

- **2 regimes**: Risk-on / Risk-off. Useful for macro-level strategy gating.
- **3 regimes** (default): Bull / Bear / Chop. Good balance for most strategies.
- **4–5 regimes**: Finer-grained. Useful if your strategy has distinct edge in more specific environments.

More regimes → shorter average regime duration → less data per regime → noisier per-regime metrics. Bootstrap CIs will widen to reflect this automatically.

## Convergence

The HMM is fit with EM, which can fail to converge in the configured number of iterations. StratBench:

1. Sets `n_iter=200` by default (generous)
2. Checks for convergence warnings after fitting
3. Emits a `UserWarning` if convergence was not achieved, with a suggestion to increase `n_iter`
4. Proceeds with the current (suboptimal) labels rather than crashing

If convergence warnings appear consistently, increase `n_iter` or reduce `n_regimes`.

## Bootstrap uncertainty

Every metric is reported with a 95% bootstrap confidence interval (percentile method, 1000 resamples by default). This answers the question: given the sampling variability in this return series, how wide is the range of plausible true metric values?

A Sharpe of 1.4 ± 0.1 is very different from 1.4 ± 0.9. The former is robust; the latter is noise-dominated and should be treated with scepticism regardless of the point estimate.
