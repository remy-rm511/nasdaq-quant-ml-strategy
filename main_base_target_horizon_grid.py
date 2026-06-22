from src.data.load_data import load_data
from src.features.build_features import build_features
from src.features.feature_sets import BASE_FEATURES
from src.validation.walk_forward_yearly import walk_forward_yearly

raw_df = load_data()

thresholds = [0.45, 0.50, 0.52, 0.55, 0.57, 0.60, 0.65]

experiments = [
    {"horizon": 5, "target_threshold": 0.000},
    {"horizon": 5, "target_threshold": 0.005},
    {"horizon": 5, "target_threshold": 0.010},
    {"horizon": 10, "target_threshold": 0.000},
    {"horizon": 10, "target_threshold": 0.005},
    {"horizon": 10, "target_threshold": 0.010},
]

results = []

for exp in experiments:
    print("\n==============================")
    print("BASE FEATURE TARGET/HORIZON:", exp)
    print("==============================")

    df = build_features(
        raw_df,
        target_horizon=exp["horizon"],
        target_threshold=exp["target_threshold"],
    )

    features = [f for f in BASE_FEATURES if f in df.columns]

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
        "horizon": exp["horizon"],
        "target_threshold": exp["target_threshold"],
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

print("\n=== BASE FEATURE TARGET/HORIZON RESULTS ===")
for r in results:
    print(r)