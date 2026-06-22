from src.data.load_data import load_data
from src.features.build_features import build_features
from src.models.train_model import get_feature_columns
from src.validation.walk_forward_yearly import walk_forward_yearly

raw_df = load_data()

df = build_features(
    raw_df,
    target_horizon=5,
    target_threshold=0.005,
)

all_features = get_feature_columns(df)

thresholds = [0.45, 0.50, 0.52, 0.55, 0.57, 0.60, 0.65]

base_features = [
    "return",
    "return_lag_1",
    "return_lag_2",
    "return_lag_3",
    "return_lag_4",
    "return_lag_5",
    "momentum_5",
    "momentum_10",
    "momentum_20",
    "dist_ma_10",
    "dist_ma_20",
    "dist_ma_50",
    "volatility_10",
    "volatility_20",
    "daily_range",
    "body",
    "volume_ratio",
    "atr_pct",
]

zone_features = [
    "dist_to_high_20",
    "dist_to_low_20",
    "breakout_20",
    "breakdown_20",
    "dist_to_high_55",
    "dist_to_low_55",
    "breakout_55",
    "breakdown_55",
]

regime_features = [
    "dist_ma_100",
    "dist_ma_200",
    "trend_strength_50_200",
    "drawdown_from_high_252",
    "bull_regime",
]

setup_features = [
    "range_expansion",
    "close_position_in_range",
    "bullish_reaction",
    "bearish_reaction",
    "pullback_in_uptrend",
    "breakout_with_volume",
    "reaction_near_low_20",
    "setup_score",
]

experiments = [
    {
        "name": "base_only",
        "features": base_features,
    },
    {
        "name": "base_plus_zones",
        "features": base_features + zone_features,
    },
    {
        "name": "base_plus_regime",
        "features": base_features + regime_features,
    },
    {
        "name": "base_plus_setup",
        "features": base_features + setup_features,
    },
    {
        "name": "full_features",
        "features": all_features,
    },
]

results = []

for exp in experiments:
    feature_list = [f for f in exp["features"] if f in df.columns]

    print("\n==============================")
    print("FEATURE SET:", exp["name"])
    print("N FEATURES:", len(feature_list))
    print("==============================")

    yearly_results = walk_forward_yearly(
        df=df,
        features=feature_list,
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

    if yearly_results.empty:
        print("No valid yearly results. Skipping.")
        continue

    summary = yearly_results[[
        "test_return",
        "test_sharpe",
        "test_drawdown",
        "test_profit_factor",
        "buy_hold_return",
        "n_trades",
        "time_in_market",
    ]].mean()

    positive_years = (yearly_results["test_return"] > 0).mean()
    beating_buy_hold = (
        yearly_results["test_return"] > yearly_results["buy_hold_return"]
    ).mean()

    row = {
        "feature_set": exp["name"],
        "n_features": len(feature_list),
        "avg_return": summary["test_return"],
        "avg_sharpe": summary["test_sharpe"],
        "avg_drawdown": summary["test_drawdown"],
        "avg_profit_factor": summary["test_profit_factor"],
        "avg_trades": summary["n_trades"],
        "time_in_market": summary["time_in_market"],
        "positive_years": positive_years,
        "beating_buy_hold": beating_buy_hold,
    }

    results.append(row)

print("\n=== FEATURE ABLATION RESULTS ===")
for r in results:
    print(r)