# Nasdaq Quant ML Strategy — Research-Grade Machine Learning Trading Pipeline

<p align="center">
  <strong>Machine Learning research project for Nasdaq / QQQ directional trading.</strong><br>
  Signal research · Feature engineering · Walk-forward validation · Realistic backtesting · Statistical validation
</p>

<p align="center">
  <img alt="Status" src="https://img.shields.io/badge/status-research%20pipeline%20in%20progress-orange">
  <img alt="Python" src="https://img.shields.io/badge/Python-Quant%20ML-blue">
  <img alt="Model" src="https://img.shields.io/badge/Model-XGBoost%20%2F%20Boosting-green">
  <img alt="Validation" src="https://img.shields.io/badge/Validation-Walk--Forward-purple">
  <img alt="Backtest" src="https://img.shields.io/badge/Backtest-Fees%20%2B%20Slippage%20%2B%20Risk-red">
</p>

---

## Executive Summary

This repository is a **Quant ML research project** built around a long-only Nasdaq / QQQ strategy.

The objective is not to present a finished production trading system or a guaranteed profitable strategy.  
The objective is to demonstrate a serious end-to-end research workflow:

```text
Market hypothesis
  ↓
Data pipeline
  ↓
Feature engineering
  ↓
Leakage-aware target construction
  ↓
Model benchmarking
  ↓
Walk-forward validation
  ↓
Realistic execution backtest
  ↓
Risk management
  ↓
Stress testing
  ↓
Statistical validation
  ↓
Research report and limitations
```

The current strategy shows a **moderate but statistically defensible positive trade-level edge**.  
The final interpretation is deliberately conservative:

> This is a long-only, risk-managed Nasdaq machine learning strategy with reduced market beta, realistic execution assumptions, walk-forward out-of-sample validation, and statistically positive trade-level expectancy.

It is **not** presented as a market-neutral alpha strategy, and it does **not** consistently outperform buy-and-hold QQQ in strong bull markets.

---

## Why This Project Exists

Many ML trading repositories fail because they rely on:

- random train/test splits on time series;
- look-ahead bias;
- same-day execution assumptions;
- no fees or slippage;
- no risk management;
- no validation threshold discipline;
- no walk-forward testing;
- no trade-level statistics;
- no stress testing;
- no honest discussion of limitations.

This project was built to avoid those mistakes.

The focus is on **research quality**, not only on the final equity curve.

---

## Market Hypothesis

The working hypothesis is:

> Short-term Nasdaq direction contains weak but exploitable information when modeled through relative price, volatility, momentum, and price-zone features, then filtered through a risk-managed execution engine.

The model does not use raw absolute price levels as the main predictive signal.  
Instead, it uses relative and stationary-style features such as:

- returns;
- lagged returns;
- momentum;
- volatility;
- ATR percentage;
- distance to moving averages;
- distance to recent highs and lows.

This is important because raw price levels change over time and can create unstable learning.  
Relative features are more defensible for a financial time-series ML project.

---

## Data

The project uses daily OHLCV data for QQQ as a Nasdaq proxy.

Expected columns:

```text
open
high
low
close
volume
```

The project is currently built on daily data.  
This means intraday concepts such as FVG, order blocks, liquidity sweeps, or 5-minute execution logic are intentionally left for the future roadmap.

---

## Target Definition

The current target is a binary directional classification label:

```text
target = 1 if close(t + 5) > close(t), else 0
```

So the model estimates the probability that QQQ will be higher five trading days later.

The selected current target is:

```text
target horizon = 5 trading days
target threshold = 0%
```

Several target and horizon variants were tested, including:

- 5-day horizon;
- 10-day horizon;
- 0% future return threshold;
- 0.5% future return threshold;
- 1% future return threshold.

The 5-day directional target remains the current baseline because it produced the best balance between signal, robustness, and number of observations.

---

## Feature Engineering

Multiple feature families were tested:

### Base Features

- returns;
- lagged returns;
- momentum;
- rolling volatility;
- ATR percentage;
- candle range and body;
- relative volume.

### Zone Features

- distance to recent highs;
- distance to recent lows;
- breakout / breakdown indicators.

### Regime Features

- distance to long-term moving averages;
- drawdown from yearly highs;
- bull regime flags.

### Setup Features

- pullback in uptrend;
- breakout with volume;
- bullish reaction near lows;
- setup score.

### Advanced Quant Features

- return z-score;
- risk-adjusted momentum;
- volatility regime;
- volume z-score;
- gap return;
- candle wicks;
- breakout strength;
- trend slopes.

After ablation and pruning, the best current feature set is a compact set of **11 stable important features**:

```text
atr_pct
dist_ma_10
dist_to_high_55
volatility_20
dist_to_low_20
momentum_20
momentum_5
dist_to_low_55
dist_ma_50
volatility_10
dist_ma_20
```

These features are financially coherent: they mostly describe volatility, trend/momentum, distance to moving averages, and proximity to recent price zones.

---

## Model Benchmarking

The project benchmarks several model families inside the same walk-forward backtesting framework:

| Family | Models |
|---|---|
| Linear / statistical | Logistic Regression, LDA |
| Nonlinear statistical | QDA |
| Probabilistic | Gaussian Naive Bayes |
| Tree ensemble | Random Forest |
| Boosting | Gradient Boosting, XGBoost |
| Neural baseline | Small MLP |

The strongest family was the **tree-based / boosting family**, especially XGBoost and Gradient Boosting.

The small neural network baseline did not outperform the boosting models.  
Therefore, deep learning is not used in the current version.

This is intentional: on a relatively small daily dataset, a clean XGBoost / boosting pipeline is more interpretable and less likely to overfit than a premature LSTM or Transformer model.

---

## Validation Methodology

The project uses a leakage-aware validation approach.

For each walk-forward fold:

```text
past data → training
recent past → validation / threshold selection
next unseen year → out-of-sample test
```

The model is trained only on past data.  
The probability threshold is selected on validation data.  
The final result is measured on unseen test data.

Thresholds tested:

```text
0.45
0.50
0.52
0.55
0.57
0.60
0.65
```

The goal is to avoid optimizing directly on the final test set.

---

## Execution and Backtesting Logic

The main backtest is a risk-aware ATR backtest.

It includes:

- long-only entries;
- entry at the next open after signal;
- ATR-based stop-loss;
- ATR-based take-profit;
- max holding period;
- transaction fees;
- slippage;
- risk per trade;
- gap-aware stop/take-profit execution;
- trade ledger;
- exit reason tracking.

Current baseline execution configuration:

```text
risk_per_trade = 1%
stop_loss = 1.0 ATR
take_profit = 2.0 ATR
max_hold_days = 5
fee_bps = 1.0
slippage_bps = 2.0
```

If both stop-loss and take-profit are touched on the same day, the backtest uses a conservative assumption.

---

## Research Charts

### Out-of-Sample Equity Curve

![Out-of-sample equity curve](reports/figures/equity_curve.png)

The strategy grows more smoothly than buy-and-hold but captures less upside in strong bull markets.

### Drawdown Curve

![Strategy drawdown curve](reports/figures/drawdown_curve.png)

The drawdown analysis shows that the strategy still experiences real periods of stress.  
This is important because the strategy must be evaluated as a risk-managed system, not only by final return.

### Returns by Year

![Out-of-sample returns by year](reports/figures/returns_by_year.png)

The strategy is positive in most years but does not consistently beat buy-and-hold QQQ during strong bull markets.

### Feature Importance

![Feature importance](reports/figures/feature_importance.png)

The most important features are related to ATR/volatility, momentum, moving-average distance, and distance to recent highs/lows.

### Probability Buckets

![Probability bins expectancy](reports/figures/probability_bins_expectancy.png)

The highest probability bucket shows stronger trade expectancy, suggesting that XGBoost probabilities contain useful ranking information, even if they are not perfectly calibrated.

### Trade Return Distribution

![Trade return distribution](reports/figures/trade_return_distribution.png)

The trade distribution shows a positive expectancy system driven more by payoff asymmetry than by a high win rate.

### Exit Reasons

![Exit reason counts](reports/figures/exit_reason_counts.png)

Exit reason analysis helps verify whether the execution engine behaves as expected.

---

## Main Results

### Yearly Out-of-Sample Validation

Across 11 out-of-sample years:

```text
Average yearly return: ~5.9%
Yearly standard deviation: ~10.6%
95% confidence interval for yearly mean return: [-1.2%, +13.1%]
One-sided p-value for yearly mean return > 0: ~0.047
Positive years: 8 / 11
```

Interpretation:

- yearly performance is encouraging;
- statistical evidence is moderate;
- the number of yearly observations is still limited.

### Market Exposure

The strategy remains correlated with QQQ:

```text
Yearly correlation vs QQQ: ~0.76
Estimated beta vs QQQ: ~0.33
```

Interpretation:

- the strategy is not market-neutral;
- it behaves like a reduced-beta long-only strategy;
- it should not be presented as pure alpha.

### Trade-Level Bootstrap

Baseline strategy:

```text
Number of out-of-sample trades: 636
Expectancy per trade: +0.121%
Average R-multiple: +0.12R
Profit factor: ~1.24
Observed daily Sharpe: ~0.72
```

Bootstrap confidence interval for trade expectancy:

```text
95% CI: [+0.023%, +0.220%]
```

Bootstrap probabilities:

```text
Probability expectancy is positive: ~99.2%
Probability compounded return is positive: ~98.7%
Probability profit factor > 1: ~99.2%
Probability daily Sharpe > 1: ~18.2%
```

Interpretation:

> The trade-level edge is statistically positive, but moderate. The Sharpe ratio uncertainty remains wide and should not be overstated.

### Hypothesis Testing

Trade-level t-test:

```text
H0: expectancy <= 0
t-statistic: ~2.41
one-sided p-value: ~0.008
two-sided p-value: ~0.016
```

Wilcoxon test:

```text
p-value: ~0.005
```

Win-rate test:

```text
win rate: ~47.8%
binomial test does not support win_rate > 50%
```

Interpretation:

> This is not a high-win-rate strategy. The edge comes from payoff asymmetry: average winning trades are larger than average losing trades.

---

## Probability Calibration

Calibration improved the quality of the probability estimates:

```text
Brier score: 0.247 → 0.241
Log loss: 0.690 → 0.676
```

Interpretation:

- calibrated probabilities are more statistically interpretable;
- raw XGBoost probabilities remain useful as ranking scores;
- the highest-confidence bucket contains stronger expectancy.

---

## Stress Testing

The strategy was stress-tested under:

- higher fees;
- higher slippage;
- tighter stops;
- wider stops;
- lower and higher take-profit levels;
- shorter and longer max holding periods.

Key conclusion:

> The strategy remains positive under moderate cost assumptions but becomes fragile under very high transaction costs.

This confirms that the edge exists but is not large enough to ignore execution friction.

---

## Baseline vs Longer Holding Challenger

A longer holding-period version was tested:

```text
baseline: max_hold_days = 5
challenger: max_hold_days = 10
```

The challenger had slightly higher trade expectancy, but bootstrap comparison did not prove it was statistically superior.

```text
Probability challenger expectancy > baseline: ~61%
Probability challenger Sharpe > baseline: ~43.5%
```

Decision:

> Keep max_hold_days = 5 as the official champion for now because it has stronger Sharpe stability.

---

## Project Structure

```text
Nasdaq_Quant_ML_Strategy/
  main.py

  src/
    data/
      load_data.py

    features/
      build_features.py
      feature_sets.py

    models/
      train_model.py
      feature_importance.py

    backtest/
      backtest.py
      risk_backtest.py
      metrics.py
      trade_metrics.py
      threshold_analysis.py

    validation/
      walk_forward.py
      walk_forward_yearly.py
      walk_forward_predictions.py

  reports/
    figures/
      equity_curve.png
      drawdown_curve.png
      returns_by_year.png
      feature_importance.png
      probability_bins_expectancy.png
      trade_return_distribution.png
      exit_reason_counts.png

    statistics/
      baseline_max_hold_5_oos_trades.csv
      baseline_max_hold_5_daily_equity.csv
      bootstrap_comparison_summary.csv

  main_target_horizon_grid.py
  main_feature_ablation.py
  main_feature_importance_stability.py
  main_feature_pruning_test.py
  main_probability_diagnostics.py
  main_probability_calibration.py
  main_model_benchmark.py
  main_model_benchmark_extended.py
  main_regime_analysis.py
  main_regime_deep_dive.py
  main_regime_filter_grid.py
  main_stress_test.py
  main_trade_bootstrap_advanced.py
  main_advanced_stat_tests.py
  main_generate_research_charts.py
```

---

## How to Run

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the main pipeline:

```bash
python main.py
```

Run the main research experiments:

```bash
python main_feature_ablation.py
python main_feature_importance_stability.py
python main_feature_pruning_test.py
python main_model_benchmark_extended.py
python main_probability_calibration.py
python main_stress_test.py
python main_trade_bootstrap_advanced.py
python main_advanced_stat_tests.py
python main_generate_research_charts.py
```

---

## What This Project Demonstrates

This project demonstrates:

- Python for financial data research;
- time-series-aware ML validation;
- leakage-aware feature selection;
- feature engineering for market data;
- supervised learning with XGBoost;
- model benchmarking across statistical, probabilistic, tree-based, boosting, and neural baselines;
- walk-forward validation;
- realistic backtesting;
- fees and slippage modeling;
- ATR-based risk management;
- trade-level expectancy analysis;
- bootstrap confidence intervals;
- hypothesis testing;
- probability calibration;
- stress testing;
- honest interpretation of limits.

---

## Quantitative Learning Track

Alongside this project, I am actively studying the mathematical foundations needed for Quant Research and ML Finance:

### Probability

- expected value;
- conditional probability;
- normal distribution;
- binomial distribution;
- Bayes theorem;
- probabilistic interpretation of predictive models.

### Statistics

- mean and variance estimation;
- hypothesis testing;
- confidence intervals;
- correlations;
- statistical validation of trading strategies;
- bootstrap methods;
- distribution analysis.

### Mathematics for Quant ML

- linear algebra and vector spaces;
- differential and integral calculus;
- optimization;
- stochastic processes;
- time series;
- mathematical machine learning;
- differential equations;
- conservation laws.

The purpose is to connect theory directly to the project: expectancy, variance, confidence intervals, Sharpe uncertainty, signal stability, and model validation.

---

## Role Alignment

This project was designed to demonstrate skills relevant to junior roles in:

- Quant Research;
- Quant ML;
- ML Engineer Finance;
- Quant Developer;
- systematic trading research;
- financial machine learning.

It is aligned with workflows commonly seen in quant research roles:

- signal idea generation;
- data processing;
- feature engineering;
- modeling;
- strategy backtesting;
- statistical validation;
- risk analysis;
- research reporting.

References:

- Point72 describes quant research work around signal research, large raw data manipulation, feature engineering, and modeling.
- Citadel / Citadel Securities roles highlight probability, statistics, machine learning, time-series analysis, data-driven research, and programming.
- Jane Street describes quantitative research as analyzing large datasets, using machine learning, building/testing models, and creating trading strategies.
- Two Sigma describes Quantitative Researcher ML work around statistical techniques, machine learning, and data analysis.

---

## Current Limitations

The current version is intentionally honest about its limits:

- the strategy is long-only;
- it does not consistently beat buy-and-hold QQQ in bull markets;
- it is not market-neutral;
- the edge is statistically positive but moderate;
- Sharpe uncertainty remains wide;
- the signal is still meaningfully correlated with QQQ;
- daily data limits the ability to model intraday setups;
- no short-side research is included yet;
- no multi-asset robustness test has been completed yet;
- no production trading infrastructure is included.

---

## Roadmap

This project is considered a completed V0 research pipeline.

The objective is not to overfit the same Nasdaq / QQQ signal further.  
The next step is to extend the same research discipline to harder and more realistic quantitative research problems.

### Follow-Up Research Project

This roadmap led to a second research project:

**Market-Neutral Quant ML Alpha Research**  
Repository: [market-neutral-quant-ml-alpha-research](https://github.com/remy-rm511/market-neutral-quant-ml-alpha-research)

The goal of the second project is to move beyond a single-asset long-only Nasdaq strategy toward:

- cross-sectional residual alpha research;
- multi-asset ETF ranking;
- residual return modeling;
- long/short portfolio construction;
- beta control;
- transaction costs and turnover;
- walk-forward / OOS validation;
- advanced statistical testing;
- regime analysis;
- PCA / covariance risk diagnostics.

The second project does not replace this Nasdaq project.  
It extends the same disciplined research methodology to a harder alpha research problem.

---

## Project Continuity

The research roadmap is now structured as:

```text
Project 1: Nasdaq Quant ML Research
  → single-asset directional Quant ML research;
  → XGBoost, walk-forward validation, realistic backtesting, risk management and bootstrap.

Project 2: Market-Neutral Quant ML Alpha Research
  → cross-sectional residual alpha research;
  → ETF ranking, portfolio construction, beta control, costs, OOS validation, regime analysis and PCA risk diagnostics.

Project 2 V1: Regime-Aware Portfolio Overlay
  → continuation of Project 2 after publication;
  → test whether ex-ante regime filters can reduce exposure in unfavorable regimes.

Project 3: C++ Quant Research Infrastructure
  → separate future project;
  → build a faster backtesting engine, portfolio optimizer or risk engine in C++;
  → connect C++ infrastructure with Python research workflows.
```

---

## Future Research Directions

Future work will focus on three directions.

### 1. Regime-Aware Portfolio Research

- use ex-ante regime information;
- reduce exposure in unfavorable regimes;
- test whether dispersion, breadth, volatility or correlation regimes improve robustness.

### 2. Cross-Sectional Alpha Research Expansion

- test larger universes;
- evaluate whether the research pipeline generalizes beyond QQQ and ETFs;
- consider survivorship-aware single-name equity data for future research.

### 3. C++ Quantitative Research Infrastructure

- build a C++ backtesting engine or portfolio optimizer;
- improve execution speed and research engineering quality;
- connect C++ components to Python for experimentation and analysis.

The long-term goal is to keep the same research discipline:

```text
hypothesis → clean data → anti-bias protocol → validation → portfolio construction → risk controls → honest conclusion
```

The next projects are not cosmetic extensions.  
They are designed to make the research process more realistic, more scalable and more defensible in a Quant Research interview.

---

## Interview Summary

A concise way to explain the project:

> I built a research-grade Quant ML pipeline for QQQ directional trading. I started with a clean temporal data pipeline, engineered relative financial features, benchmarked several model families, selected a compact stable feature set, used yearly walk-forward validation, implemented realistic execution with fees, slippage, ATR stops, take-profits and max holding periods, then stress-tested and statistically validated the strategy using bootstrap confidence intervals and hypothesis tests. The current edge is positive but moderate, so I present it honestly as a reduced-beta long-only research strategy, not as a finished production alpha.

---

## Disclaimer

This repository is for educational and research purposes only.

It is not financial advice, not an investment recommendation, and not a production trading system.  
Past performance does not guarantee future results.

---

## Author

**Rémy MEYER**

Python / Machine Learning developer building applied AI, SaaS, and quantitative finance research projects.

Current focus:

- Quant ML research;
- statistical validation of trading strategies;
- financial time-series modeling;
- production-oriented ML pipelines;
- applied AI SaaS systems.
