import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path


RANDOM_SEED = 42
N_BOOTSTRAP = 10000
REPORT_DIR = Path("reports/statistics")


def annualized_sharpe(returns, periods_per_year=252):
    returns = pd.Series(returns).dropna()

    if len(returns) < 2:
        return np.nan

    std = returns.std(ddof=1)

    if std == 0:
        return np.nan

    return returns.mean() / std * np.sqrt(periods_per_year)


def bootstrap_mean_ci(values, n_bootstrap=N_BOOTSTRAP):
    rng = np.random.default_rng(RANDOM_SEED)
    values = pd.Series(values).dropna().to_numpy()

    samples = rng.choice(
        values,
        size=(n_bootstrap, len(values)),
        replace=True,
    )

    boot_means = samples.mean(axis=1)

    return {
        "ci_low": np.percentile(boot_means, 2.5),
        "ci_median": np.percentile(boot_means, 50),
        "ci_high": np.percentile(boot_means, 97.5),
        "prob_mean_positive": (boot_means > 0).mean(),
    }


def bootstrap_sharpe_ci(values, n_bootstrap=N_BOOTSTRAP):
    rng = np.random.default_rng(RANDOM_SEED)
    values = pd.Series(values).dropna().to_numpy()

    samples = rng.choice(
        values,
        size=(n_bootstrap, len(values)),
        replace=True,
    )

    std = samples.std(axis=1, ddof=1)

    boot_sharpe = np.divide(
        samples.mean(axis=1),
        std,
        out=np.full(n_bootstrap, np.nan),
        where=std != 0,
    ) * np.sqrt(252)

    boot_sharpe = boot_sharpe[~np.isnan(boot_sharpe)]

    return {
        "ci_low": np.percentile(boot_sharpe, 2.5),
        "ci_median": np.percentile(boot_sharpe, 50),
        "ci_high": np.percentile(boot_sharpe, 97.5),
        "prob_sharpe_positive": (boot_sharpe > 0).mean(),
        "prob_sharpe_above_1": (boot_sharpe > 1).mean(),
    }


def analyze_experiment(name):
    trades = pd.read_csv(REPORT_DIR / f"{name}_oos_trades.csv")
    daily = pd.read_csv(REPORT_DIR / f"{name}_daily_equity.csv")

    trade_returns = trades["return"].dropna()
    daily_returns = daily["strategy_return"].dropna()

    print("\n" + "=" * 80)
    print(f"ADVANCED STATISTICAL TESTS — {name}")
    print("=" * 80)

    print("\n=== DISTRIBUTION SHAPE ===")
    print("n_trades:", len(trade_returns))
    print("mean:", trade_returns.mean())
    print("variance:", trade_returns.var(ddof=1))
    print("std:", trade_returns.std(ddof=1))
    print("skewness:", stats.skew(trade_returns))
    print("kurtosis:", stats.kurtosis(trade_returns))

    jb_stat, jb_p = stats.jarque_bera(trade_returns)
    print("jarque_bera_stat:", jb_stat)
    print("jarque_bera_p_value_normality:", jb_p)

    print("\n=== EXPECTANCY TESTS ===")
    t_stat, p_two = stats.ttest_1samp(trade_returns, popmean=0.0)
    p_one = p_two / 2 if t_stat > 0 else 1 - p_two / 2

    print("t_stat_mean_return_gt_0:", t_stat)
    print("p_value_one_sided_mean_gt_0:", p_one)
    print("p_value_two_sided_mean_not_0:", p_two)

    try:
        wilcoxon = stats.wilcoxon(
            trade_returns,
            alternative="greater",
            zero_method="wilcox",
        )
        print("wilcoxon_stat_median_gt_0:", wilcoxon.statistic)
        print("wilcoxon_p_value_median_gt_0:", wilcoxon.pvalue)
    except ValueError as e:
        print("wilcoxon_error:", e)

    win_count = int((trade_returns > 0).sum())

    binom = stats.binomtest(
        k=win_count,
        n=len(trade_returns),
        p=0.5,
        alternative="greater",
    )

    print("\n=== WIN RATE TEST ===")
    print("win_rate:", (trade_returns > 0).mean())
    print("binomial_p_value_win_rate_gt_50pct:", binom.pvalue)

    print("\n=== BOOTSTRAP MEAN CI ===")
    print(bootstrap_mean_ci(trade_returns))

    print("\n=== BOOTSTRAP DAILY SHARPE CI ===")
    print("observed_daily_sharpe:", annualized_sharpe(daily_returns))
    print(bootstrap_sharpe_ci(daily_returns))

    print("\n=== SIGNAL QUALITY TESTS ===")
    pearson = stats.pearsonr(trades["signal_proba"], trades["return"])
    spearman = stats.spearmanr(trades["signal_proba"], trades["return"])

    print("pearson_corr_signal_proba_return:", pearson.statistic)
    print("pearson_p_value:", pearson.pvalue)
    print("spearman_corr_signal_proba_return:", spearman.statistic)
    print("spearman_p_value:", spearman.pvalue)

    high_proba = trades[trades["signal_proba"] >= 0.75]
    low_proba = trades[trades["signal_proba"] < 0.60]

    print("\n=== CONDITIONAL EXPECTANCY ===")
    print("low_proba_n:", len(low_proba))
    print("low_proba_expectancy:", low_proba["return"].mean())
    print("high_proba_n:", len(high_proba))
    print("high_proba_expectancy:", high_proba["return"].mean())

    if len(high_proba) > 5 and len(low_proba) > 5:
        t_compare = stats.ttest_ind(
            high_proba["return"],
            low_proba["return"],
            equal_var=False,
            alternative="greater",
        )

        print("t_test_high_proba_expectancy_gt_low_proba:", t_compare.statistic)
        print("p_value_high_proba_gt_low_proba:", t_compare.pvalue)

    print("\n=== TIME SERIES / MARKET RELATION ===")
    print("daily_return_autocorr_lag1:", daily_returns.autocorr(lag=1))

    if "market_return" in daily.columns:
        market_returns = daily["market_return"].dropna()
        aligned = pd.DataFrame({
            "strategy": daily_returns,
            "market": market_returns,
        }).dropna()

        beta, alpha = np.polyfit(aligned["market"], aligned["strategy"], 1)

        predicted = alpha + beta * aligned["market"]
        residuals = aligned["strategy"] - predicted

        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((aligned["strategy"] - aligned["strategy"].mean()) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

        print("daily_corr_with_market:", aligned["strategy"].corr(aligned["market"]))
        print("daily_alpha:", alpha)
        print("annualized_alpha_approx:", alpha * 252)
        print("daily_beta:", beta)
        print("r_squared_vs_market:", r_squared)

    return trades, daily


def compare_experiments(
    baseline_name="baseline_max_hold_5",
    challenger_name="challenger_max_hold_10",
):
    rng = np.random.default_rng(RANDOM_SEED)

    baseline_trades = pd.read_csv(REPORT_DIR / f"{baseline_name}_oos_trades.csv")
    challenger_trades = pd.read_csv(REPORT_DIR / f"{challenger_name}_oos_trades.csv")

    baseline_daily = pd.read_csv(REPORT_DIR / f"{baseline_name}_daily_equity.csv")
    challenger_daily = pd.read_csv(REPORT_DIR / f"{challenger_name}_daily_equity.csv")

    b_trade = baseline_trades["return"].dropna().to_numpy()
    c_trade = challenger_trades["return"].dropna().to_numpy()

    b_daily = baseline_daily["strategy_return"].dropna().to_numpy()
    c_daily = challenger_daily["strategy_return"].dropna().to_numpy()

    b_mean_samples = rng.choice(
        b_trade,
        size=(N_BOOTSTRAP, len(b_trade)),
        replace=True,
    ).mean(axis=1)

    c_mean_samples = rng.choice(
        c_trade,
        size=(N_BOOTSTRAP, len(c_trade)),
        replace=True,
    ).mean(axis=1)

    diff_expectancy = c_mean_samples - b_mean_samples

    b_daily_samples = rng.choice(
        b_daily,
        size=(N_BOOTSTRAP, len(b_daily)),
        replace=True,
    )

    c_daily_samples = rng.choice(
        c_daily,
        size=(N_BOOTSTRAP, len(c_daily)),
        replace=True,
    )

    def batch_sharpe(samples):
        std = samples.std(axis=1, ddof=1)
        return np.divide(
            samples.mean(axis=1),
            std,
            out=np.full(samples.shape[0], np.nan),
            where=std != 0,
        ) * np.sqrt(252)

    b_sharpe = batch_sharpe(b_daily_samples)
    c_sharpe = batch_sharpe(c_daily_samples)

    diff_sharpe = c_sharpe - b_sharpe
    diff_sharpe = diff_sharpe[~np.isnan(diff_sharpe)]

    print("\n" + "=" * 80)
    print("BOOTSTRAP COMPARISON — CHALLENGER VS BASELINE")
    print("=" * 80)

    print("\n=== EXPECTANCY DIFFERENCE ===")
    print("observed_baseline_expectancy:", b_trade.mean())
    print("observed_challenger_expectancy:", c_trade.mean())
    print("observed_difference_challenger_minus_baseline:", c_trade.mean() - b_trade.mean())
    print("diff_expectancy_ci_95:", np.percentile(diff_expectancy, [2.5, 50, 97.5]))
    print("prob_challenger_expectancy_gt_baseline:", (diff_expectancy > 0).mean())

    print("\n=== SHARPE DIFFERENCE ===")
    print("observed_baseline_sharpe:", annualized_sharpe(b_daily))
    print("observed_challenger_sharpe:", annualized_sharpe(c_daily))
    print("observed_difference_challenger_minus_baseline:", annualized_sharpe(c_daily) - annualized_sharpe(b_daily))
    print("diff_sharpe_ci_95:", np.percentile(diff_sharpe, [2.5, 50, 97.5]))
    print("prob_challenger_sharpe_gt_baseline:", (diff_sharpe > 0).mean())


baseline_trades, baseline_daily = analyze_experiment("baseline_max_hold_5")
challenger_trades, challenger_daily = analyze_experiment("challenger_max_hold_10")

compare_experiments()