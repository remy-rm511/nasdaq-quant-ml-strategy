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

stress_experiments = [
    {
        "name": "baseline",
        "fee_bps": 1.0,
        "slippage_bps": 2.0,
        "sl_atr": 1.0,
        "tp_atr": 2.0,
        "max_hold_days": 5,
    },
    {
        "name": "higher_costs",
        "fee_bps": 2.0,
        "slippage_bps": 5.0,
        "sl_atr": 1.0,
        "tp_atr": 2.0,
        "max_hold_days": 5,
    },
    {
        "name": "very_high_costs",
        "fee_bps": 5.0,
        "slippage_bps": 10.0,
        "sl_atr": 1.0,
        "tp_atr": 2.0,
        "max_hold_days": 5,
    },
    {
        "name": "tighter_stop",
        "fee_bps": 1.0,
        "slippage_bps": 2.0,
        "sl_atr": 0.75,
        "tp_atr": 2.0,
        "max_hold_days": 5,
    },
    {
        "name": "wider_stop",
        "fee_bps": 1.0,
        "slippage_bps": 2.0,
        "sl_atr": 1.5,
        "tp_atr": 2.0,
        "max_hold_days": 5,
    },
    {
        "name": "lower_take_profit",
        "fee_bps": 1.0,
        "slippage_bps": 2.0,
        "sl_atr": 1.0,
        "tp_atr": 1.5,
        "max_hold_days": 5,
    },
    {
        "name": "higher_take_profit",
        "fee_bps": 1.0,
        "slippage_bps": 2.0,
        "sl_atr": 1.0,
        "tp_atr": 3.0,
        "max_hold_days": 5,
    },
    {
        "name": "shorter_holding",
        "fee_bps": 1.0,
        "slippage_bps": 2.0,
        "sl_atr": 1.0,
        "tp_atr": 2.0,
        "max_hold_days": 3,
    },
    {
        "name": "longer_holding",
        "fee_bps": 1.0,
        "slippage_bps": 2.0,
        "sl_atr": 1.0,
        "tp_atr": 2.0,
        "max_hold_days": 10,
    },
]

results = []

for exp in stress_experiments:
    print("\n==============================")
    print("STRESS TEST:", exp["name"])
    print("==============================")

    yearly_results = walk_forward_yearly(
        df=df,
        features=features,
        thresholds=thresholds,
        train_years=8,
        val_years=2,
        test_years=1,
        start_year=2015,
        sl_atr=exp["sl_atr"],
        tp_atr=exp["tp_atr"],
        max_hold_days=exp["max_hold_days"],
        fee_bps=exp["fee_bps"],
        slippage_bps=exp["slippage_bps"],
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
        "stress_test": exp["name"],
        "fee_bps": exp["fee_bps"],
        "slippage_bps": exp["slippage_bps"],
        "sl_atr": exp["sl_atr"],
        "tp_atr": exp["tp_atr"],
        "max_hold_days": exp["max_hold_days"],
        "n_years_evaluated": len(yearly_results),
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

print("\n=== STRESS TEST RESULTS ===")
for r in results:
    print(r)