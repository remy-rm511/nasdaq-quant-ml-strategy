import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from xgboost import XGBClassifier

from src.data.load_data import load_data
from src.features.build_features import build_features
from src.features.feature_sets import CHAMPION_FEATURES
from src.backtest.risk_backtest import backtest_long_atr


# =========================
# Config
# =========================

RANDOM_SEED = 42
N_BOOTSTRAP = 5000
RISK_PER_TRADE = 0.01

THRESHOLDS = [0.45, 0.50, 0.52, 0.55, 0.57, 0.60, 0.65]

TRAIN_YEARS = 8
VAL_YEARS = 2
TEST_YEARS = 1
START_YEAR = 2015

OUTPUT_DIR = Path("reports/statistics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# Helpers
# =========================

def annualized_sharpe(daily_returns, periods_per_year=252):
    daily_returns = pd.Series(daily_returns).dropna()

    if len(daily_returns) < 2:
        return np.nan

    std = daily_returns.std(ddof=1)

    if std == 0:
        return np.nan

    return (daily_returns.mean() / std) * np.sqrt(periods_per_year)


def profit_factor(returns):
    returns = pd.Series(returns).dropna()

    gross_profit = returns[returns > 0].sum()
    gross_loss = -returns[returns < 0].sum()

    if gross_loss == 0:
        return np.inf

    return gross_profit / gross_loss


def max_drawdown(equity):
    equity = pd.Series(equity).dropna()
    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    return drawdown.min()


def percentile_ci(values, low=2.5, high=97.5):
    return np.percentile(values, [low, 50, high])


def build_model():
    return XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=RANDOM_SEED,
    )


def select_threshold_on_validation(val_df, model, features, config):
    validation_rows = []

    for threshold in THRESHOLDS:
        equity_df, trades_df = backtest_long_atr(
            val_df,
            model,
            features,
            threshold=threshold,
            risk_per_trade=RISK_PER_TRADE,
            sl_atr=config["sl_atr"],
            tp_atr=config["tp_atr"],
            max_hold_days=config["max_hold_days"],
            fee_bps=config["fee_bps"],
            slippage_bps=config["slippage_bps"],
        )

        val_sharpe = annualized_sharpe(equity_df["strategy_return"])
        val_return = equity_df["equity"].iloc[-1] - 1
        val_drawdown = max_drawdown(equity_df["equity"])

        validation_rows.append({
            "threshold": threshold,
            "val_sharpe": val_sharpe,
            "val_return": val_return,
            "val_drawdown": val_drawdown,
            "n_trades": len(trades_df),
        })

    validation_df = pd.DataFrame(validation_rows)

    validation_df = validation_df.sort_values(
        ["val_sharpe", "val_return"],
        ascending=False,
    )

    return validation_df.iloc[0]["threshold"]


def collect_walk_forward_trades(df, features, config):
    end_year = df.index.max().year - TEST_YEARS

    all_daily = []
    all_trades = []
    fold_rows = []

    for test_year in range(START_YEAR, end_year + 1):
        train_start = pd.Timestamp(f"{test_year - TRAIN_YEARS - VAL_YEARS}-01-01")
        train_end = pd.Timestamp(f"{test_year - VAL_YEARS}-01-01")

        val_start = train_end
        val_end = pd.Timestamp(f"{test_year}-01-01")

        test_start = val_end
        test_end = pd.Timestamp(f"{test_year + TEST_YEARS}-01-01")

        train = df[(df.index >= train_start) & (df.index < train_end)].copy()
        val = df[(df.index >= val_start) & (df.index < val_end)].copy()
        test = df[(df.index >= test_start) & (df.index < test_end)].copy()

        if len(train) < 500 or len(val) < 100 or len(test) < 100:
            continue

        model = build_model()
        model.fit(train[features], train["target"])

        best_threshold = select_threshold_on_validation(
            val,
            model,
            features,
            config,
        )

        equity_df, trades_df = backtest_long_atr(
            test,
            model,
            features,
            threshold=best_threshold,
            risk_per_trade=RISK_PER_TRADE,
            sl_atr=config["sl_atr"],
            tp_atr=config["tp_atr"],
            max_hold_days=config["max_hold_days"],
            fee_bps=config["fee_bps"],
            slippage_bps=config["slippage_bps"],
        )

        equity_df = equity_df.copy()
        equity_df["test_year"] = test_year
        equity_df["experiment"] = config["name"]
        equity_df["best_threshold"] = best_threshold

        all_daily.append(equity_df)

        if len(trades_df) > 0:
            trades_df = trades_df.copy()
            trades_df["test_year"] = test_year
            trades_df["experiment"] = config["name"]
            trades_df["best_threshold"] = best_threshold
            trades_df["r_multiple"] = trades_df["return"] / RISK_PER_TRADE

            all_trades.append(trades_df)

        fold_rows.append({
            "experiment": config["name"],
            "test_year": test_year,
            "best_threshold": best_threshold,
            "test_return": equity_df["equity"].iloc[-1] - 1,
            "test_sharpe": annualized_sharpe(equity_df["strategy_return"]),
            "test_drawdown": max_drawdown(equity_df["equity"]),
            "n_trades": len(trades_df),
        })

    daily_df = pd.concat(all_daily) if all_daily else pd.DataFrame()
    trades_df = pd.concat(all_trades) if all_trades else pd.DataFrame()
    folds_df = pd.DataFrame(fold_rows)

    return daily_df, trades_df, folds_df


def analyze_trade_bootstrap(trades_df, daily_df, experiment_name):
    rng = np.random.default_rng(RANDOM_SEED)

    trade_returns = trades_df["return"].dropna().to_numpy()
    r_multiples = trades_df["r_multiple"].dropna().to_numpy()
    daily_returns = daily_df["strategy_return"].dropna().to_numpy()

    n_trades = len(trade_returns)

    if n_trades < 30:
        print(f"\nNot enough trades for robust bootstrap: {experiment_name}")
        return None

    # =========================
    # Observed trade metrics
    # =========================

    expectancy = trade_returns.mean()
    variance = trade_returns.var(ddof=1)
    std = trade_returns.std(ddof=1)
    win_rate = (trade_returns > 0).mean()
    loss_rate = (trade_returns < 0).mean()
    avg_win = trade_returns[trade_returns > 0].mean()
    avg_loss = trade_returns[trade_returns < 0].mean()
    pf = profit_factor(trade_returns)

    r_expectancy = r_multiples.mean()
    r_std = r_multiples.std(ddof=1)

    trade_t_stat, trade_t_p_two_sided = stats.ttest_1samp(
        trade_returns,
        popmean=0.0,
    )

    trade_t_p_one_sided = trade_t_p_two_sided / 2 if trade_t_stat > 0 else 1 - trade_t_p_two_sided / 2

    binom_test = stats.binomtest(
        k=int((trade_returns > 0).sum()),
        n=n_trades,
        p=0.5,
        alternative="greater",
    )

    observed_daily_sharpe = annualized_sharpe(daily_returns)

    # =========================
    # Bootstrap trade-level
    # =========================

    boot_trade_samples = rng.choice(
        trade_returns,
        size=(N_BOOTSTRAP, n_trades),
        replace=True,
    )

    boot_expectancy = boot_trade_samples.mean(axis=1)
    boot_variance = boot_trade_samples.var(axis=1, ddof=1)
    boot_win_rate = (boot_trade_samples > 0).mean(axis=1)
    boot_compounded_return = np.prod(1 + boot_trade_samples, axis=1) - 1

    boot_gross_profit = np.where(
        boot_trade_samples > 0,
        boot_trade_samples,
        0,
    ).sum(axis=1)

    boot_gross_loss = -np.where(
        boot_trade_samples < 0,
        boot_trade_samples,
        0,
    ).sum(axis=1)

    boot_profit_factor = np.divide(
        boot_gross_profit,
        boot_gross_loss,
        out=np.full_like(boot_gross_profit, np.inf),
        where=boot_gross_loss != 0,
    )

    # =========================
    # Bootstrap daily Sharpe
    # =========================

    n_days = len(daily_returns)

    boot_daily_samples = rng.choice(
        daily_returns,
        size=(N_BOOTSTRAP, n_days),
        replace=True,
    )

    boot_daily_std = boot_daily_samples.std(axis=1, ddof=1)

    boot_sharpe = np.divide(
        boot_daily_samples.mean(axis=1),
        boot_daily_std,
        out=np.full(N_BOOTSTRAP, np.nan),
        where=boot_daily_std != 0,
    ) * np.sqrt(252)

    boot_sharpe = boot_sharpe[~np.isnan(boot_sharpe)]

    # =========================
    # Conditional loss probabilities
    # =========================

    conditional_rows = []

    for threshold in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
        subset = trades_df[trades_df["signal_proba"] >= threshold].copy()

        if len(subset) == 0:
            continue

        conditional_rows.append({
            "condition": f"signal_proba >= {threshold}",
            "n_trades": len(subset),
            "prob_loss": (subset["return"] < 0).mean(),
            "prob_win": (subset["return"] > 0).mean(),
            "expectancy": subset["return"].mean(),
            "avg_r_multiple": subset["r_multiple"].mean(),
            "profit_factor": profit_factor(subset["return"]),
            "avg_holding_days": subset["holding_days"].mean(),
        })

    conditional_df = pd.DataFrame(conditional_rows)

    # =========================
    # Probability bins
    # =========================

    proba_bin_df = trades_df.copy()
    proba_bin_df["proba_bin"] = pd.qcut(
        proba_bin_df["signal_proba"],
        q=5,
        duplicates="drop",
    )

    proba_bin_summary = proba_bin_df.groupby("proba_bin", observed=False).agg(
        n_trades=("return", "size"),
        avg_signal_proba=("signal_proba", "mean"),
        prob_loss=("return", lambda x: (x < 0).mean()),
        prob_win=("return", lambda x: (x > 0).mean()),
        expectancy=("return", "mean"),
        avg_r_multiple=("r_multiple", "mean"),
        profit_factor=("return", profit_factor),
        avg_holding_days=("holding_days", "mean"),
    )

    # =========================
    # Expectancy stability by year
    # =========================

    yearly_expectancy = trades_df.groupby("test_year").agg(
        n_trades=("return", "size"),
        expectancy=("return", "mean"),
        variance=("return", "var"),
        win_rate=("return", lambda x: (x > 0).mean()),
        profit_factor=("return", profit_factor),
        avg_r_multiple=("r_multiple", "mean"),
    )

    # =========================
    # Exit reason analysis
    # =========================

    exit_reason_summary = trades_df.groupby("exit_reason").agg(
        n_trades=("return", "size"),
        expectancy=("return", "mean"),
        win_rate=("return", lambda x: (x > 0).mean()),
        avg_r_multiple=("r_multiple", "mean"),
        avg_holding_days=("holding_days", "mean"),
    )

    # =========================
    # Print results
    # =========================

    print("\n" + "=" * 80)
    print(f"ADVANCED TRADE BOOTSTRAP — {experiment_name}")
    print("=" * 80)

    print("\n=== OBSERVED TRADE METRICS ===")
    print("n_trades:", n_trades)
    print("expectancy_per_trade:", expectancy)
    print("variance_per_trade:", variance)
    print("std_per_trade:", std)
    print("win_rate:", win_rate)
    print("loss_rate:", loss_rate)
    print("avg_win:", avg_win)
    print("avg_loss:", avg_loss)
    print("profit_factor:", pf)
    print("r_expectancy:", r_expectancy)
    print("r_std:", r_std)
    print("observed_daily_sharpe:", observed_daily_sharpe)

    print("\n=== HYPOTHESIS TESTS ===")
    print("H0: expectancy <= 0")
    print("t_stat_expectancy:", trade_t_stat)
    print("p_value_one_sided_expectancy_gt_0:", trade_t_p_one_sided)
    print("p_value_two_sided_expectancy_not_0:", trade_t_p_two_sided)

    print("\nH0: win_rate <= 50%")
    print("binomial_p_value_win_rate_gt_50pct:", binom_test.pvalue)

    print("\n=== BOOTSTRAP CONFIDENCE INTERVALS ===")
    exp_ci = percentile_ci(boot_expectancy)
    var_ci = percentile_ci(boot_variance)
    win_ci = percentile_ci(boot_win_rate)
    comp_ci = percentile_ci(boot_compounded_return)
    pf_ci = percentile_ci(boot_profit_factor[np.isfinite(boot_profit_factor)])
    sharpe_ci = percentile_ci(boot_sharpe)

    print("expectancy_ci_95_low_median_high:", exp_ci)
    print("variance_ci_95_low_median_high:", var_ci)
    print("win_rate_ci_95_low_median_high:", win_ci)
    print("compounded_return_ci_95_low_median_high:", comp_ci)
    print("profit_factor_ci_95_low_median_high:", pf_ci)
    print("daily_sharpe_ci_95_low_median_high:", sharpe_ci)

    print("\n=== BOOTSTRAP PROBABILITIES ===")
    print("prob_expectancy_positive:", (boot_expectancy > 0).mean())
    print("prob_compounded_return_positive:", (boot_compounded_return > 0).mean())
    print("prob_profit_factor_above_1:", (boot_profit_factor > 1).mean())
    print("prob_daily_sharpe_above_0:", (boot_sharpe > 0).mean())
    print("prob_daily_sharpe_above_1:", (boot_sharpe > 1).mean())

    print("\n=== CONDITIONAL LOSS PROBABILITY ===")
    print(conditional_df)

    print("\n=== PROBA BIN TRADE ANALYSIS ===")
    print(proba_bin_summary)

    print("\n=== EXPECTANCY STABILITY BY YEAR ===")
    print(yearly_expectancy)

    print("\n=== EXIT REASON ANALYSIS ===")
    print(exit_reason_summary)

    # =========================
    # Save files
    # =========================

    prefix = OUTPUT_DIR / experiment_name

    trades_df.to_csv(f"{prefix}_oos_trades.csv", index=False)
    daily_df.to_csv(f"{prefix}_daily_equity.csv")
    conditional_df.to_csv(f"{prefix}_conditional_loss.csv", index=False)
    proba_bin_summary.to_csv(f"{prefix}_proba_bins.csv")
    yearly_expectancy.to_csv(f"{prefix}_yearly_expectancy.csv")
    exit_reason_summary.to_csv(f"{prefix}_exit_reason_summary.csv")

    summary_row = {
        "experiment": experiment_name,
        "n_trades": n_trades,
        "expectancy_per_trade": expectancy,
        "variance_per_trade": variance,
        "std_per_trade": std,
        "win_rate": win_rate,
        "loss_rate": loss_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": pf,
        "r_expectancy": r_expectancy,
        "observed_daily_sharpe": observed_daily_sharpe,
        "expectancy_ci_low": exp_ci[0],
        "expectancy_ci_median": exp_ci[1],
        "expectancy_ci_high": exp_ci[2],
        "daily_sharpe_ci_low": sharpe_ci[0],
        "daily_sharpe_ci_median": sharpe_ci[1],
        "daily_sharpe_ci_high": sharpe_ci[2],
        "prob_expectancy_positive": (boot_expectancy > 0).mean(),
        "prob_compounded_return_positive": (boot_compounded_return > 0).mean(),
        "prob_profit_factor_above_1": (boot_profit_factor > 1).mean(),
        "prob_daily_sharpe_above_1": (boot_sharpe > 1).mean(),
        "t_stat_expectancy": trade_t_stat,
        "p_value_one_sided_expectancy_gt_0": trade_t_p_one_sided,
        "binomial_p_value_win_rate_gt_50pct": binom_test.pvalue,
    }

    return summary_row


# =========================
# Main
# =========================

raw_df = load_data()

df = build_features(
    raw_df,
    target_horizon=5,
    target_threshold=0.0,
)

features = [f for f in CHAMPION_FEATURES if f in df.columns]

experiments = [
    {
        "name": "baseline_max_hold_5",
        "fee_bps": 1.0,
        "slippage_bps": 2.0,
        "sl_atr": 1.0,
        "tp_atr": 2.0,
        "max_hold_days": 5,
    },
    {
        "name": "challenger_max_hold_10",
        "fee_bps": 1.0,
        "slippage_bps": 2.0,
        "sl_atr": 1.0,
        "tp_atr": 2.0,
        "max_hold_days": 10,
    },
]

summary_rows = []

for config in experiments:
    daily_df, trades_df, folds_df = collect_walk_forward_trades(
        df,
        features,
        config,
    )

    folds_df.to_csv(
        OUTPUT_DIR / f"{config['name']}_folds.csv",
        index=False,
    )

    if len(trades_df) == 0:
        print(f"No trades for {config['name']}")
        continue

    summary_row = analyze_trade_bootstrap(
        trades_df,
        daily_df,
        config["name"],
    )

    if summary_row is not None:
        summary_rows.append(summary_row)


summary_df = pd.DataFrame(summary_rows)

print("\n" + "=" * 80)
print("FINAL BOOTSTRAP COMPARISON SUMMARY")
print("=" * 80)
print(summary_df)

summary_df.to_csv(
    OUTPUT_DIR / "bootstrap_comparison_summary.csv",
    index=False,
)