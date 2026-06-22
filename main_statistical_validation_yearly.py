import numpy as np
from scipy import stats

from src.data.load_data import load_data
from src.features.build_features import build_features
from src.features.feature_sets import CHAMPION_FEATURES
from src.validation.walk_forward_yearly import walk_forward_yearly


raw_df = load_data()

df = build_features(
    raw_df,
    target_horizon=5,
    target_threshold=0.0,
)

features = [f for f in CHAMPION_FEATURES if f in df.columns]

thresholds = [0.45, 0.50, 0.52, 0.55, 0.57, 0.60, 0.65]

yearly_results = walk_forward_yearly(
    df=df,
    features=features,
    thresholds=thresholds,
    train_years=8,
    val_years=2,
    test_years=1,
    start_year=2015,
    sl_atr=1.0,
    tp_atr=2.0,
    max_hold_days=5,
    fee_bps=1.0,
    slippage_bps=2.0,
)

returns = yearly_results["test_return"].dropna()
buy_hold = yearly_results["buy_hold_return"].dropna()

n = len(returns)

mean_return = returns.mean()
std_return = returns.std(ddof=1)
variance_return = returns.var(ddof=1)
standard_error = std_return / np.sqrt(n)

t_stat = mean_return / standard_error
p_value_one_sided = 1 - stats.t.cdf(t_stat, df=n - 1)
p_value_two_sided = 2 * (1 - stats.t.cdf(abs(t_stat), df=n - 1))

ci_low, ci_high = stats.t.interval(
    confidence=0.95,
    df=n - 1,
    loc=mean_return,
    scale=standard_error,
)

positive_years = (returns > 0).sum()
positive_years_ratio = positive_years / n

binom_test = stats.binomtest(
    k=positive_years,
    n=n,
    p=0.5,
    alternative="greater",
)

correlation_with_buy_hold = returns.corr(buy_hold)

# Linear regression: strategy_return = alpha + beta * buy_hold_return
beta, alpha = np.polyfit(buy_hold, returns, 1)

predicted = alpha + beta * buy_hold
residuals = returns - predicted

ss_res = np.sum(residuals ** 2)
ss_tot = np.sum((returns - mean_return) ** 2)
r_squared = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

print("\n=== YEARLY STATISTICAL VALIDATION ===")
print("n_years:", n)

print("\n--- Expected Return / Variance ---")
print("mean_return:", mean_return)
print("variance_return:", variance_return)
print("std_return:", std_return)
print("standard_error:", standard_error)

print("\n--- 95% Confidence Interval ---")
print("ci_95_low:", ci_low)
print("ci_95_high:", ci_high)

print("\n--- Hypothesis Test: mean_return > 0 ---")
print("t_stat:", t_stat)
print("p_value_one_sided:", p_value_one_sided)
print("p_value_two_sided:", p_value_two_sided)

print("\n--- Positive Years Test ---")
print("positive_years:", positive_years)
print("positive_years_ratio:", positive_years_ratio)
print("binomial_p_value_positive_years_gt_50pct:", binom_test.pvalue)

print("\n--- Relationship vs Buy & Hold ---")
print("correlation_with_buy_hold:", correlation_with_buy_hold)
print("alpha_vs_buy_hold:", alpha)
print("beta_vs_buy_hold:", beta)
print("r_squared_vs_buy_hold:", r_squared)

print("\n=== YEARLY RETURNS DETAIL ===")
print(yearly_results[[
    "test_year",
    "test_return",
    "test_sharpe",
    "test_drawdown",
    "test_profit_factor",
    "buy_hold_return",
    "n_trades",
    "time_in_market",
]])