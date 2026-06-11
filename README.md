# Nasdaq Quant ML Strategy — Machine Learning Research Project

<p align="center">
  <strong>Machine Learning research project for Nasdaq / QQQ directional trading.</strong><br>
  Feature engineering · Temporal split · XGBoost · Threshold selection · Risk-based backtesting · Trade metrics
</p>

<p align="center">
  <img alt="Project status" src="https://img.shields.io/badge/status-in%20progress-orange">
  <img alt="Python" src="https://img.shields.io/badge/Python-ML%20Research-blue">
  <img alt="Machine Learning" src="https://img.shields.io/badge/Model-XGBoost-green">
  <img alt="Finance" src="https://img.shields.io/badge/Domain-Quant%20Research-purple">
  <img alt="Backtesting" src="https://img.shields.io/badge/Backtesting-Risk%20Aware-red">
</p>

> **Status: Work in progress.**  
> This project is not presented as a finished trading system. It is a research-oriented Machine Learning project focused on financial time series, realistic validation logic, risk-aware backtesting and progressive robustness improvements.

---

## Overview

This project explores whether a Machine Learning model can help predict short-term directional movement on Nasdaq / QQQ-style market data.

The goal is not to build a toy notebook with random train/test splitting.  
The goal is to progressively structure a more serious quant ML workflow:

```text
Market data
  ↓
Feature engineering
  ↓
Target construction
  ↓
Temporal train / validation / test split
  ↓
XGBoost classification model
  ↓
Threshold selection on validation data
  ↓
Final test backtest
  ↓
Risk-aware trade analysis
```

The project currently focuses on a **long-only directional strategy** with probability-based entries, ATR-based stop-loss / take-profit logic, transaction costs, slippage assumptions and trade-level metrics.

---

## Why This Project Matters

Many beginner trading ML projects suffer from major problems:

- random train/test splits on time series;
- look-ahead bias;
- no validation set;
- no out-of-sample test discipline;
- unrealistic same-day execution;
- no slippage or fees;
- no risk management;
- no trade-level analysis;
- overfitting to one backtest result.

This project is built specifically to move away from that.

It is still evolving, but the architecture is already designed around more serious research principles:

- chronological data split;
- validation threshold search;
- final test evaluation only after validation;
- shifted execution logic;
- risk per trade;
- ATR-based stop-loss and take-profit;
- conservative intraday assumption when stop-loss and take-profit are both touched;
- transaction costs and slippage;
- trade-level expectancy and R-multiple analysis.

---

## Current Research Pipeline

### 1. Data Loading

The project loads market data through a dedicated data module.

Expected data columns include:

```text
open
high
low
close
volume
```

---

### 2. Feature Engineering

The feature engineering pipeline builds several groups of market features:

- daily returns;
- lagged returns;
- short-term momentum;
- moving averages;
- distance to moving averages;
- rolling volatility;
- daily range and candle body;
- distance to rolling highs and lows;
- breakout / breakdown features;
- volume ratio;
- ATR-based risk features.

The target is currently defined as:

```text
target = 1 if close(t+5) > close(t), else 0
```

This means the model tries to predict whether the market will be higher five trading days later.

---

### 3. Model Training

The dataset is split chronologically:

```text
60% train
20% validation
20% test
```

This is important because financial time series must not be randomly shuffled like standard tabular datasets.

The model currently used is:

```text
XGBClassifier
```

Main model parameters:

```text
n_estimators = 100
max_depth = 3
learning_rate = 0.05
subsample = 0.8
colsample_bytree = 0.8
eval_metric = logloss
```

The feature selection deliberately removes absolute price levels and intermediate technical columns to reduce obvious sources of leakage or unstable learning.

---

## Backtesting Logic

The project includes two backtesting approaches.

### Simple Probability Backtest

The simple backtest:

- predicts the probability of a positive target;
- enters long when probability is above a threshold;
- shifts position by one day to avoid using today's signal on today's close;
- calculates strategy returns;
- builds an equity curve.

### Risk-Aware ATR Backtest

The more advanced backtest includes:

- probability-based long entries;
- entry on next open after signal;
- ATR-based stop-loss;
- ATR-based take-profit;
- max holding period;
- risk per trade;
- maximum exposure;
- transaction fees;
- slippage;
- mark-to-market equity;
- trade logs;
- exit reason tracking.

Current risk configuration used in `main.py`:

```text
risk_per_trade = 0.01
stop_loss = 1.0 ATR
take_profit = 2.0 ATR
max_hold_days = 5
fee_bps = 1.0
slippage_bps = 2.0
```

When stop-loss and take-profit are both touched on the same day, the backtest uses a conservative assumption: stop-loss first.

---

## Validation and Final Test

The project searches thresholds on validation data:

```text
0.45
0.50
0.52
0.55
0.57
0.60
0.65
```

The best threshold is selected using validation Sharpe, with a minimum number of trades required.

Only after that, the selected threshold is evaluated on the final test set.

This separation is important because the test set should represent unseen data.

---

## Metrics

The project computes portfolio-level metrics:

- final equity;
- total return;
- Sharpe ratio;
- maximum drawdown;
- profit factor;
- CAGR;
- buy-and-hold comparison;
- number of trades.

It also computes trade-level metrics:

- number of trades;
- win rate;
- average win;
- average loss;
- expectancy per trade;
- average R multiple;
- median R multiple;
- best R;
- worst R;
- trade-level profit factor;
- average holding period.

These metrics are useful because a trading strategy should not be judged only by one final equity curve.

---

## Project Structure

```text
Nasdaq_Quant_ML_Strategy/
  main.py
  requirements.txt

  src/
    data/
      load_data.py

    features/
      build_features.py

    models/
      train_model.py
      feature_importance.py

    backtest/
      backtest.py
      risk_backtest.py
      metrics.py
      trade_metrics.py
      threshold_analysis.py
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/remy-rm511/nasdaq-quant-ml-strategy.git
cd nasdaq-quant-ml-strategy
```

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

---

## Main Dependencies

- pandas
- numpy
- scikit-learn
- xgboost
- yfinance
- requests

---

## Current Limitations

This project is still under development.

Current limitations and future work include:

- improve data pipeline and data quality checks;
- add more robust walk-forward validation;
- compare multiple models;
- add feature importance review;
- test different market regimes;
- improve transaction cost modeling;
- test robustness across assets;
- reduce overfitting risk;
- improve reporting and visualizations;
- add clearer experiment tracking;
- add unit tests for backtest logic.

The objective is to keep improving the project toward a more serious quant research workflow.

---

## What This Project Demonstrates

This project demonstrates:

- Python development for financial data;
- Machine Learning applied to time series;
- feature engineering for market data;
- classification model training;
- chronological train / validation / test discipline;
- basic quant research structure;
- risk-aware backtesting;
- trade-level performance analysis;
- awareness of common ML trading pitfalls.

---

## Disclaimer

This project is for educational and research purposes only.

It is not financial advice, not an investment recommendation and not a production trading system.

No result in this repository should be interpreted as a guarantee of future performance.

---

## Author

**Rémy MEYER**  
Python developer oriented toward AI / Machine Learning, building end-to-end applied ML, SaaS and automation projects.
