# QuantTrading Project

> **A LightGBM-based quantitative research pipeline with triple-barrier labeling, Optuna hyperparameter search, ATR-driven risk management, and a unified backtesting pipeline for Crypto and US Tech equities.**

**Status: local research prototype — simulation only.** It runs from the command line on one machine, places no
orders, and connects to no broker or exchange. The dashboard binds `127.0.0.1:8015` and is not deployed. All
figures below are **simulated historical backtest results on a held-out window**, not investment outcomes and
not a prediction of future performance. Read
[Limitations & benchmark comparison](#limitations--benchmark-comparison) before interpreting them.

A full evidence package — independently reproduced metrics, a buy-and-hold benchmark, a 17-run ledger, and the
known-defect list — is in [`rework-proof/`](rework-proof/).

**Not investment advice.** This is a research and simulation tool. It produces historical backtest results, not
investment recommendations, and it places no real orders. Past simulated performance does not indicate future
results. Licensed under [MIT](LICENSE); use at your own risk.

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph DATA["Data Layer"]
        A1[yfinance API] -->|OHLCV daily| A2[(data/*.parquet)]
        A2 --> A3[Benchmarks\nSPY · BTC-USD]
    end

    subgraph FEATURES["Feature Engineering  —  feature_engineer.py"]
        B1[Price Features\nSMA 20/50/200 · ROC 10/20\nDrawdown from Peak] 
        B2[Momentum\nRSI-14 · MACD norm · ATR-14\nBollinger Bands · OBV z-score]
        B3[Regime Flags\nabove_200sma · above_50sma\nrs_vs_benchmark_20d]
        B4{asset_type?}
        B4 -->|crypto| B5[23 features\nNo oscillators]
        B4 -->|us_stock| B6[27 features\n+ Stoch · MFI · ADX\n+ price_vs_10sma]
        B1 --> B4
        B2 --> B4
        B3 --> B4
    end

    subgraph LABEL["Triple-Barrier Labeling"]
        C1["Entry price = Close[i]"]
        C2["TP = +2.0 × ATR-14\nSL = −1.5 × ATR-14\nTimeout = 20 bars"]
        C3{First hit?}
        C3 -->|Upper| C4[Buy = +1]
        C3 -->|Lower| C5[Sell = −1]
        C3 -->|Timeout| C6[Hold = 0]
        C1 --> C2 --> C3
    end

    subgraph TRAIN["Model Training  —  train_model.py"]
        D1[Train cut: 2023-09-01\nTimeSeriesSplit n=5 gap=5]
        D2[Optuna TPE Sampler\n50 trials · seed=42\nMinimise CV log-loss]
        D3[Best Params\nnum_leaves · lr · fractions\nλ_L1 · λ_L2 · min_child]
        D4[Final Refit\nAdaptive rounds\nfloor 600 · ceiling 3000\nAll training data]
        D5[Artifacts\nlgbm_model.pkl\nfeatures.json\nrun_config.json\nshap_buy_signals.png]
        D1 --> D2 --> D3 --> D4 --> D5
    end

    subgraph BACKTEST["Backtesting  —  backtest_engine.py"]
        E1[Test period: 2023-09-01 →]
        E2[Pre-compute signals\nbuy_conf · sell_conf\nabove_200sma]
        E3[MultiAssetDynamicStrategy\nBacktrader engine]
        E4[Position Mgmt\nSL = 2×ATR · TP = 4×ATR\nTrailing stop · Regime filter]
        E5[Portfolio Controls\nMax 25% per position\n20% circuit breaker\n60-day rolling peak]
        E6[Fee Schemes\nCrypto: 0.10%+0.10%slip\nUS: 0.02%+0.05%slip]
        E7[Results\nbacktest_stats.json\nportfolio_history.csv\ntransactions.csv]
        E1 --> E2 --> E3
        E3 --> E4
        E3 --> E5
        E3 --> E6
        E3 --> E7
    end

    subgraph PIPELINE["Orchestration  —  run_pipeline.py"]
        F1[python run_pipeline.py]
        F2[Train Crypto]
        F3[Backtest Crypto]
        F4[Train US_Tech]
        F5[Backtest US_Tech]
        F6[combined_latest.json\nSummary table]
        F1 --> F2 --> F3 --> F4 --> F5 --> F6
    end

    subgraph DASH["Dashboard  —  app.py"]
        G1[AlphaEdge UI\nDash + Plotly + Bootstrap]
        G2[Single Run View\nKPI cards · Equity curve\nCandlestick + signals]
        G3[Combined View\nCrypto vs US comparison\nDual equity overlay]
    end

    A2 --> FEATURES
    FEATURES --> LABEL --> TRAIN
    FEATURES --> BACKTEST
    TRAIN --> BACKTEST
    BACKTEST --> PIPELINE
    PIPELINE --> DASH
```

---

## Simulation Results

> Capital deployed: **₹1,00,00,000 (1 Crore)** per universe · Test period: **1 Sep 2023 → 30 Apr 2026 (31 months)**

### Performance Summary

| Metric | Crypto | US Tech |
|:---|---:|---:|
| **Universe** | BTC-USD · ETH-USD · SOL-USD · BNB-USD | NVDA · TSLA · PLTR · MSTR |
| **Starting Capital** | ₹1,00,00,000 | ₹1,00,00,000 |
| **Ending Capital** | ₹1,74,26,610 | ₹2,67,88,903 |
| **Net P&L** | **₹74,26,610** | **₹1,67,88,903** |
| **Return %** | **74.27%** | **167.89%** |
| **Total Trades** | 144 | 140 |
| **Win Rate** | 49.31% | 52.14% |
| **Profit Factor** | 1.47× | 1.67× |
| **Max Drawdown** | 22.18% | 23.07% |
| **Sharpe Ratio** | 0.49 | 0.49 |
| **Information Coefficient** | 0.0215 | −0.0163 |
| **Test Accuracy** | 41.66% | 43.70% |
| **Feature Count** | 23 | 27 |
| **Commission (round-trip)** | ~0.40% | ~0.14% |

### Combined Portfolio

| | Value |
|:---|---:|
| Total Deployed Capital | ₹2,00,00,000 |
| Total Net Profit | **₹2,42,15,513** |
| Combined Return | **121.08%** |
| Test Period | 31 months (Sep 2023 – Apr 2026) |

> Note on units: capital is labeled in rupees, but every instrument traded is USD-denominated and no FX
> conversion exists anywhere in the code. Percentages are unaffected; absolute figures should be read as
> "units of starting capital".

---

## Limitations & Benchmark Comparison

The returns above are meaningless without the comparison the pipeline itself never computed. It was computed
externally and is reproducible via
[`rework-proof/analysis/compute_evidence_metrics.py`](rework-proof/analysis/compute_evidence_metrics.py).

### The strategy underperformed buy-and-hold on absolute return

| | Crypto | US Tech |
|:---|---:|---:|
| Strategy return | 74.27% | 167.89% |
| **Equal-weight buy-and-hold, same window, zero fees** | **187.94%** | **388.65%** |
| Difference | **−113.67 pp** | **−220.77 pp** |
| Best single ticker held | SOL-USD +329.56% | PLTR +816.40% |

The test window covers a strong bull phase in both markets. A strategy that is out of the market 43.9% of days
(Crypto) cannot keep pace with a permanently-invested benchmark.

### On risk-adjusted terms it did better than buy-and-hold

| | Crypto strategy | Crypto B&H | US strategy | US B&H |
|:---|---:|---:|---:|---:|
| Annualised volatility | **19.30%** | 62.60% | **25.70%** | 55.52% |
| Max drawdown | **22.18%** | 59.13% | **23.07%** | 41.56% |
| Sharpe (rf = 0) | **1.179** | 0.948 | **1.572** | 1.351 |
| Beta to B&H | **0.194** | 1.00 | **0.335** | 1.00 |
| Annualised alpha | **+11.24%** | — | **+15.28%** | — |

Lower absolute return, better risk-adjusted return, roughly a fifth to a third of the market exposure. Which
profile is preferable depends on the risk mandate — this project does not claim one dominates.

Note the Sharpe of 0.49 in the table above uses Backtrader's `riskfreerate=0.065` (a rupee-style rate applied to
USD instruments). Recomputed from the same equity curve: **1.179** at rf=0, **0.842** at rf=6.5%.

### Known limitations

1. **Bull-market-only evaluation.** Benchmarks returned 188% and 389% over the test window; behaviour in a
   sustained bear market is untested.
2. **CV gap is smaller than the label horizon.** `TimeSeriesSplit(gap=5)` against a 20-bar triple barrier means
   cross-validation folds leak, so the tuning objective is optimistic.
3. **No purge or embargo at the split boundary** — labels are computed before the split, so training rows within
   20 bars of 2023-09-01 draw on test-period prices.
4. **Training is not reproducible.** No LightGBM seed is set while `bagging_fraction`/`feature_fraction` are
   tuned. Evaluating a *saved* model is exactly reproducible; retraining is not.
5. **Accuracy is at or below the majority-class baseline** (41.66% vs 41.50% Crypto; 43.70% vs 45.63% US), and
   the Hold class is effectively never predicted.
6. **Barrier touches are evaluated on Close only**, never intrabar High/Low, which understates both stops and
   targets. The first 13 rows per ticker also receive a fabricated `Hold` label.
7. **Results vary substantially across runs.** 17 run directories exist; Crypto returns range from 0.00% to
   86.11% (median 63.63%) and include two negative-Sharpe runs. The full ledger is in
   [`rework-proof/analysis/metrics.md`](rework-proof/analysis/metrics.md).
8. **Dashboard signal markers are not executed trades** — they use a 0.60/0.70 threshold and apply none of the
   position cap, regime filter, or circuit breaker that the backtest enforces at 0.55/0.65.
9. **No automated tests and no CI.**
10. **Not deployed, unauthenticated, `debug=True`.** Safe as a single-user local tool; not safe to expose.

Full known-defect list with `file:line` references:
[`rework-proof/08-security-privacy-and-limitations.md`](rework-proof/08-security-privacy-and-limitations.md).

---

## Dashboard Preview

![Quant Trading Project Dashboard](QuantTradingProject.png)

---

## How It Works — A Step-by-Step Story

### Act I — Building the Feature Universe

Every price series begins its journey in `feature_engineer.py`. The raw OHLCV data is pulled from `data/*.parquet` and transformed into a rich set of signals that the model can reason about.

The core set — **SMA ratios** (20/50/200 day), **RSI-14**, **normalised MACD** (all three lines divided by Close to remove price-scale dependency), **ATR-14**, **Bollinger Band width and percentile**, **OBV z-score**, three **candlestick patterns** (doji, engulfing, hammer), **20-day realised volatility**, **vol ratio** (5-day vs 60-day), **drawdown from 252-day peak**, **above-200SMA** and **above-50SMA** regime flags, **10-day and 20-day rate-of-change**, and **relative strength vs benchmark** — constitutes the shared 23-feature base used for Crypto.

For US equities, four additional mean-reversion oscillators are appended: **Stochastic %K**, **Money Flow Index**, **ADX**, and **price vs 10-SMA deviation**. This brings the US feature count to 27. The conditional block exists because these oscillators encode mean-reversion dynamics that are structurally incorrect in trending crypto bull markets — including them for crypto consistently degraded model performance.

The benchmark for relative-strength computation is asset-type specific: SPY for US stocks, BTC-USD for other crypto assets (none for BTC itself to avoid look-ahead contamination).

---

### Act II — Labeling with the Triple Barrier Method

Rather than predicting whether tomorrow's close will be up or down, the labeling engine asks a more realistic question: *"If I enter here, will price reach a 2×ATR profit target or a 1.5×ATR stop-loss first within the next 20 bars?"*

Each row in the dataset receives one of three labels: **Buy (+1)** if the upper barrier is hit first, **Sell (−1)** if the lower barrier fires, and **Hold (0)** if 20 bars elapse without a decisive outcome. This formulation naturally maps to real trade management and avoids the pathological imbalance of next-day-return labels, which tend to produce ~52% flat labels.

The resulting label distribution is approximately **41% Sell / 19% Hold / 40% Buy** — a mild sell bias that the class-weight schedule `{Sell: 2.0, Hold: 1.5, Buy: 2.0}` partially corrects during training.

---

### Act III — Finding the Best Model with Optuna

`train_model.py` splits data at **1 September 2023**: everything before is training data, everything after is the held-out test set that the model never sees during optimisation.

Fifty Optuna trials explore the LightGBM hyperparameter space using a **TPE sampler** (seed 42 for reproducibility) guided by 5-fold **TimeSeriesSplit cross-validation** (gap=5 bars to prevent leakage). Each trial trains and evaluates a full CV loop and returns the mean validation log-loss.

The best parameters found for each universe:

#### Crypto (output_0009)

| Parameter | Value |
|:---|---:|
| `num_leaves` | 139 |
| `learning_rate` | 0.03582 |
| `feature_fraction` | 0.605 |
| `bagging_fraction` | 0.590 |
| `bagging_freq` | 4 |
| `min_child_samples` | 90 |
| `lambda_l1` | 0.5238 |
| `lambda_l2` | 0.0726 |
| `num_boost_round` | **600** *(adaptive floor)* |

#### US Tech (output_0012)

| Parameter | Value |
|:---|---:|
| `num_leaves` | 150 |
| `learning_rate` | 0.01883 |
| `feature_fraction` | 0.564 |
| `bagging_fraction` | 0.561 |
| `bagging_freq` | 6 |
| `min_child_samples` | 88 |
| `lambda_l1` | 0.000384 |
| `lambda_l2` | 5.78 × 10⁻⁶ |
| `num_boost_round` | **800** *(per `training.log`)* |

The final model is trained on **all** training data (no holdout) using a round count derived from the formula:

```
final_rounds = max(600, min(3000, int(13.0 / learning_rate)))
```

This ensures that slower learning rates are compensated with more trees, keeping the effective learning mass (lr × rounds) in the range 13–22.

---

### Act IV — Capital Simulation with Backtrader

The trained model is loaded into `backtest_engine.py`, which runs a full event-driven simulation from **1 September 2023** onward using the Backtrader engine with an initial capital of **₹1 Crore**.

Before the simulation begins, the model scores every test-period row for all tickers in the universe, producing a `{date: {buy_conf, sell_conf, above_200sma}}` dictionary. The strategy reads from this pre-computed signal dictionary on each bar — no information leakage since signals are always generated one day in advance.

The `MultiAssetDynamicStrategy` applies the following decision rules on every trading day:

**Entry conditions (all must be true):**
1. `buy_conf ≥ 0.55` (model confident in Buy class)
2. Asset is above its 200-day SMA (regime filter)
3. Portfolio not in circuit-breaker lockout
4. Fewer than 4 simultaneous open positions

**Position sizing** is confidence- and profit-scaled:
```
conf_scale   = 0.5 + 0.5 × (buy_conf − 0.55) / 0.45   [clipped to 0.3–1.0]
profit_scale = 1.0 + cumulative_profit / 50000
weight       = profit_scale × conf_scale
alloc        = min(cash × weight_share, portfolio × 0.25)
size         = alloc × 0.95 / close_price
```

**Exit conditions** (checked every bar for open positions):
- Close ≤ `entry − 2×ATR` → hard stop-loss
- Close ≥ `entry + 4×ATR` → take-profit
- Stop-loss trails up as price moves favourably
- `sell_conf ≥ 0.65` → model-driven exit

**Portfolio-level circuit breaker:**
A rolling 60-bar deque tracks recent portfolio values. If the current value has fallen more than **20%** from the 60-bar rolling peak, all new entries are suspended until recovery. This uses a rolling window (not the all-time peak) to prevent permanent lockout after a single drawdown event.

**Fees applied per universe:**

| Scheme | Commission | Slippage | Round-trip |
|:---|---:|---:|---:|
| Crypto | 0.10% | 0.10% | **~0.40%** |
| US Stocks | 0.02% | 0.05% | **~0.14%** |

---

### Act V — Reading the Output

After the simulation completes, four artifacts are written into the run directory:

| File | Contents |
|:---|:---|
| `backtest_stats.json` | Return, Sharpe, drawdown, win rate, profit factor |
| `portfolio_history.csv` | Daily equity curve (cumulative returns × capital) |
| `transactions.csv` | Every fill: date, ticker, size, price, P&L |
| `shap_buy_signals.png` | SHAP summary plot for Buy class — top 20 features |

The **AlphaEdge** dashboard (`python src/app.py`) visualises all four artifacts simultaneously: KPI cards, equity curve, per-asset candlestick charts with model signals overlaid, and a side-by-side Crypto vs US comparison table in Combined View mode.

---

## Backtest Strategy Parameters

| Parameter | Value | Purpose |
|:---|:---|:---|
| `buy_threshold` | 0.55 | Minimum Buy-class probability to consider entry |
| `sell_threshold` | 0.65 | Minimum Sell-class probability to force exit |
| `max_positions` | 4 | Maximum simultaneous open positions |
| `stop_loss_atr_mult` | 2.0 | Hard stop placed 2×ATR below entry |
| `take_profit_atr_mult` | 4.0 | Take-profit placed 4×ATR above entry |
| `max_position_pct` | 0.25 | Maximum capital per single position (25%) |
| `circuit_breaker_dd` | 0.20 | Halt entries at 20% rolling drawdown |
| `cb_window` | 60 | Rolling bars for circuit-breaker peak calculation |
| `initial_capital` | ₹1,00,00,000 | Starting portfolio value per universe |

---

## Training Pipeline Parameters

| Parameter | Value |
|:---|:---|
| CV method | TimeSeriesSplit, n_splits=5, gap=5 |
| Optuna trials | 50, TPE sampler, seed=42, direction=minimize |
| Objective metric | Multi-class log-loss (mean across folds) |
| Class weights | `{Sell: 2.0, Hold: 1.5, Buy: 2.0}` |
| Train/test split | Hard cutoff at 2023-09-01 |
| Adaptive rounds | `max(600, min(3000, ⌊13.0 / lr⌋))` |
| Label method | Triple-barrier, tp_mult=2.0, sl_mult=1.5, max_bars=20 |
| Label classes | −1 → Sell(0), 0 → Hold(1), +1 → Buy(2) |

---

## Project Structure

```
QuantTrading/
├── src/
│   ├── app.py                  AlphaEdge dashboard (Dash + Plotly)
│   ├── backtest_engine.py      Backtrader simulation engine
│   ├── data_ingestion.py       yfinance downloader
│   ├── feature_engineer.py     Indicator computation + triple-barrier labeling
│   ├── logger.py               TeeLogger (console + file, UTF-8 safe)
│   ├── run_pipeline.py         End-to-end orchestrator
│   └── train_model.py          LightGBM training + Optuna HPO
├── data/                       OHLCV parquet files (gitignored)
├── runs/                       Model artifacts + backtest outputs (gitignored)
│   ├── output_XXXX/
│   │   ├── lgbm_model.pkl
│   │   ├── features.json
│   │   ├── run_config.json
│   │   ├── backtest_stats.json
│   │   ├── portfolio_history.csv
│   │   ├── transactions.csv
│   │   └── shap_buy_signals.png
│   └── combined_latest.json    Points to best Crypto + US_Tech run dirs
├── requirements.txt
└── README.md
```

---

## Dependencies

| Library | Role |
|:---|:---|
| `lightgbm` | Gradient boosted tree classifier |
| `optuna` | Bayesian hyperparameter optimisation |
| `backtrader` | Event-driven backtesting framework |
| `pandas-ta` | Technical indicator computation |
| `shap` | Model interpretability (TreeExplainer) |
| `dash` + `plotly` | Interactive dashboard |
| `dash-bootstrap-components` | UI theming |
| `yfinance` | Market data source |
| `joblib` | Model serialisation |
| `scipy` | Spearman IC calculation |
