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

fixed_thresholds = [0.60, 0.65, 0.68, 0.70, 0.72, 0.75, 0.80]

results = []

for threshold in fixed_thresholds:
    print("\n==============================")
    print("FIXED THRESHOLD:", threshold)
    print("==============================")

    yearly_results = walk_forward_yearly(
        df=df,
        features=features,
        thresholds=[threshold],  # seuil fixe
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
        "fixed_threshold": threshold,
        "avg_return": summary["test_return"],
        "avg_sharpe": summary["test_sharpe"],
        "avg_drawdown": summary["test_drawdown"],
        "avg_profit_factor": summary["test_profit_factor"],
        "avg_buy_hold_return": summary["buy_hold_return"],
        "avg_trades": summary["n_trades"],
        "time_in_market": summary["time_in_market"],
        "positive_years": positive_years,
        "beating_buy_hold": beating_buy_hold,
        "n_years_evaluated": len(yearly_results),
    }

    results.append(row)

print("\n=== HIGH CONFIDENCE THRESHOLD RESULTS ===")
for r in results:
    print(r)