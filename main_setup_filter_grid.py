from src.data.load_data import load_data
from src.features.build_features import build_features
from src.models.train_model import train_model
from src.validation.walk_forward_yearly import walk_forward_yearly

raw_df = load_data()

thresholds = [0.45, 0.50, 0.52, 0.55, 0.57, 0.60, 0.65]

# Meilleur compromis actuel d'après target/horizon grid
df = build_features(
    raw_df,
    target_horizon=5,
    target_threshold=0.005,
)

model, train, val, test, X_train, X_val, X_test, y_train, y_val, y_test, features = train_model(df)

setup_experiments = [
    {"setup_filter_col": None, "setup_filter_min_value": None, "name": "no_filter"},
    {"setup_filter_col": "setup_score", "setup_filter_min_value": 1, "name": "setup_score_1"},
    {"setup_filter_col": "setup_score", "setup_filter_min_value": 2, "name": "setup_score_2"},
    {"setup_filter_col": "bull_regime", "setup_filter_min_value": 1, "name": "bull_regime"},
    {"setup_filter_col": "pullback_in_uptrend", "setup_filter_min_value": 1, "name": "pullback"},
    {"setup_filter_col": "breakout_with_volume", "setup_filter_min_value": 1, "name": "breakout_volume"},
    {"setup_filter_col": "reaction_near_low_20", "setup_filter_min_value": 1, "name": "reaction_low"},
]

results = []

for exp in setup_experiments:
    print("\n==============================")
    print("SETUP FILTER:", exp["name"])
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
        setup_filter_col=exp["setup_filter_col"],
        setup_filter_min_value=exp["setup_filter_min_value"],
    )

    if yearly_results.empty:
        print("No valid yearly results for this setup filter. Skipping.")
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
        "setup": exp["name"],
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

print("\n=== SETUP FILTER GRID RESULTS ===")
for r in results:
    print(r)