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

# =========================
# Ex-ante regime filters
# =========================

df["filter_bull_regime"] = (df["dist_ma_200"] > 0).astype(int)

df["filter_low_vol"] = (df["vol_regime_20_100"] < 1.10).astype(int)

df["filter_not_deep_drawdown"] = (
    df["drawdown_from_high_252"] > -0.15
).astype(int)

df["filter_bull_low_vol"] = (
    (df["filter_bull_regime"] == 1)
    & (df["filter_low_vol"] == 1)
).astype(int)

df["filter_bull_not_deep_drawdown"] = (
    (df["filter_bull_regime"] == 1)
    & (df["filter_not_deep_drawdown"] == 1)
).astype(int)

df["filter_near_high_55"] = (
    df["dist_to_high_55"] > -0.05
).astype(int)

thresholds = [0.45, 0.50, 0.52, 0.55, 0.57, 0.60, 0.65]

regime_experiments = [
    {"name": "no_filter", "col": None},
    {"name": "bull_regime", "col": "filter_bull_regime"},
    {"name": "low_vol", "col": "filter_low_vol"},
    {"name": "not_deep_drawdown", "col": "filter_not_deep_drawdown"},
    {"name": "bull_low_vol", "col": "filter_bull_low_vol"},
    {"name": "bull_not_deep_drawdown", "col": "filter_bull_not_deep_drawdown"},
    {"name": "near_high_55", "col": "filter_near_high_55"},
]

results = []

for exp in regime_experiments:
    print("\n==============================")
    print("REGIME FILTER:", exp["name"])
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
        setup_filter_col=exp["col"],
        setup_filter_min_value=1 if exp["col"] is not None else None,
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
        "regime_filter": exp["name"],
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

print("\n=== REGIME FILTER GRID RESULTS ===")
for r in results:
    print(r)