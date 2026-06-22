from src.data.load_data import load_data
from src.features.build_features import build_features
from src.features.feature_sets import (
    CANDIDATE_FEATURES,
    STABLE_IMPORTANT_FEATURES,
    TOP_15_IMPORTANT_FEATURES,
)
from src.validation.walk_forward_yearly import walk_forward_yearly


raw_df = load_data()

df = build_features(
    raw_df,
    target_horizon=5,
    target_threshold=0.0,
)

thresholds = [0.45, 0.50, 0.52, 0.55, 0.57, 0.60, 0.65]

experiments = [
    {
        "name": "candidate_features_base_plus_zones",
        "features": CANDIDATE_FEATURES,
    },
    {
        "name": "stable_important_11",
        "features": STABLE_IMPORTANT_FEATURES,
    },
    {
        "name": "top_15_important",
        "features": TOP_15_IMPORTANT_FEATURES,
    },
]

results = []

for exp in experiments:
    features = [f for f in exp["features"] if f in df.columns]

    print("\n==============================")
    print("FEATURE PRUNING TEST:", exp["name"])
    print("N FEATURES:", len(features))
    print("==============================")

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

    if yearly_results.empty:
        print("No valid results. Skipping.")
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
        "n_features": len(features),
        "n_years_evaluated": len(yearly_results),
        "avg_return": summary["test_return"],
        "avg_sharpe": summary["test_sharpe"],
        "avg_drawdown": summary["test_drawdown"],
        "avg_profit_factor": summary["test_profit_factor"],
        "avg_buy_hold_return": summary["buy_hold_return"],
        "avg_trades": summary["n_trades"],
        "time_in_market": summary["time_in_market"],
        "positive_years": positive_years,
        "beating_buy_hold": beating_buy_hold,
    }

    results.append(row)

print("\n=== FEATURE PRUNING RESULTS ===")
for r in results:
    print(r)