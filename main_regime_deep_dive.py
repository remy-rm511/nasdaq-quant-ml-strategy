from src.data.load_data import load_data
from src.features.build_features import build_features
from src.features.feature_sets import CANDIDATE_FEATURES
from src.validation.walk_forward_yearly import walk_forward_yearly

raw_df = load_data()

df = build_features(
    raw_df,
    target_horizon=5,
    target_threshold=0.0,
)

features = [f for f in CANDIDATE_FEATURES if f in df.columns]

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

# Régimes simples à partir du buy & hold annuel
yearly_results["market_regime"] = yearly_results["buy_hold_return"].apply(
    lambda x: "bull" if x > 0 else "bear"
)

yearly_results["strategy_positive"] = yearly_results["test_return"] > 0
yearly_results["beats_buy_hold"] = yearly_results["test_return"] > yearly_results["buy_hold_return"]

print("\n=== REGIME ANALYSIS: BULL VS BEAR ===")
print(yearly_results.groupby("market_regime")[[
    "test_return",
    "test_sharpe",
    "test_drawdown",
    "test_profit_factor",
    "buy_hold_return",
    "n_trades",
    "time_in_market",
]].mean())

print("\n=== POSITIVE YEARS BY REGIME ===")
print(yearly_results.groupby("market_regime")["strategy_positive"].mean())

print("\n=== BEATING BUY & HOLD BY REGIME ===")
print(yearly_results.groupby("market_regime")["beats_buy_hold"].mean())

print("\n=== YEARLY DETAIL ===")
print(yearly_results[[
    "test_year",
    "market_regime",
    "test_return",
    "test_sharpe",
    "test_drawdown",
    "test_profit_factor",
    "buy_hold_return",
    "n_trades",
    "time_in_market",
]])