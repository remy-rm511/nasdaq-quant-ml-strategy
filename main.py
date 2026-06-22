from src.data.load_data import load_data
from src.features.build_features import build_features
from src.models.train_model import train_model

from src.backtest.risk_backtest import backtest_long_atr
from src.backtest.metrics import compute_metrics
from src.backtest.trade_metrics import compute_trade_metrics


# === DATA ===
df = load_data()
df = build_features(df)

model, train, val, test, X_train, X_val, X_test, y_train, y_val, y_test, features = train_model(df)


# === VALIDATION ===
thresholds = [0.45, 0.50, 0.52, 0.55, 0.57, 0.60, 0.65]

best_threshold = None
best_sharpe = -999

print("\n=== VALIDATION RISK BACKTEST ===")

for threshold in thresholds:
    bt_val, trades_val = backtest_long_atr(
        val,
        model,
        features,
        threshold=threshold,
        risk_per_trade=0.01,
        sl_atr=1.0,
        tp_atr=2.0,
        max_hold_days=5,
        fee_bps=1.0,
        slippage_bps=2.0,
    )

    metrics = compute_metrics(bt_val)
    trade_count = len(trades_val)

    print(
        threshold,
        "sharpe:", round(metrics["sharpe"], 4),
        "return:", round(metrics["total_return"], 4),
        "drawdown:", round(metrics["max_drawdown"], 4),
        "profit_factor:", round(metrics["profit_factor"], 4),
        "trades:", trade_count,
    )

    if trade_count >= 10 and metrics["sharpe"] > best_sharpe:
        best_sharpe = metrics["sharpe"]
        best_threshold = threshold

print("\nBest threshold:", best_threshold)


# === FINAL TEST RISK BACKTEST ===
print("\n=== FINAL TEST RISK BACKTEST ===")

bt_test, trades_test = backtest_long_atr(
    test,
    model,
    features,
    threshold=best_threshold,
    risk_per_trade=0.01,
    sl_atr=1.0,
    tp_atr=2.0,
    max_hold_days=5,
    fee_bps=1.0,
    slippage_bps=2.0,
)

metrics = compute_metrics(bt_test)

for key, value in metrics.items():
    print(f"{key}: {value:.4f}")

print("\n=== TRADES TEST ===")
print(trades_test.tail(20))

print("\nNombre de trades test:", len(trades_test))
print("Temps en marché:", bt_test["position"].mean())


# === TRADE METRICS ===
trade_metrics = compute_trade_metrics(trades_test, risk_per_trade=0.01)

print("\n=== TRADE METRICS ===")
for key, value in trade_metrics.items():
    print(f"{key}: {value:.4f}")

print("\n=== EXIT REASON COUNTS ===")
print(trades_test["exit_reason"].value_counts())

print("\n=== EXIT REASON % ===")
print(trades_test["exit_reason"].value_counts(normalize=True))

print("\n=== R MULTIPLE DESCRIBE ===")
print(
    trades_test.assign(
        equity_before_trade=trades_test["equity_after_trade"] - trades_test["pnl"]
    ).assign(
        R_multiple=lambda x: x["pnl"] / (x["equity_before_trade"] * 0.01)
    )["R_multiple"].describe()
)

from src.validation.walk_forward import walk_forward_validation

thresholds = [0.45, 0.50, 0.52, 0.55, 0.57, 0.60, 0.65]

wf_results = walk_forward_validation(
    df=df,
    features=features,
    thresholds=thresholds,
)

print("\n=== WALK FORWARD RESULTS ===")
print(wf_results)

print("\n=== WALK FORWARD SUMMARY ===")
print(wf_results[[
    "test_return",
    "test_sharpe",
    "test_drawdown",
    "test_profit_factor",
    "buy_hold_return",
    "n_trades",
    "time_in_market"
]].mean())

from src.validation.walk_forward_yearly import walk_forward_yearly

thresholds = [0.45, 0.50, 0.52, 0.55, 0.57, 0.60, 0.65]

yearly_results = walk_forward_yearly(
    df=df,
    features=features,
    thresholds=thresholds,
    train_years=8,
    val_years=2,
    test_years=1,
    start_year=2015,
)

print("\n=== YEARLY WALK FORWARD RESULTS ===")
print(yearly_results)

print("\n=== YEARLY WALK FORWARD SUMMARY ===")
print(yearly_results[[
    "test_return",
    "test_sharpe",
    "test_drawdown",
    "test_profit_factor",
    "buy_hold_return",
    "n_trades",
    "time_in_market"
]].mean())

print("\n=== POSITIVE YEARS ===")
print((yearly_results["test_return"] > 0).mean())

print("\n=== YEARS BEATING BUY & HOLD ===")
print((yearly_results["test_return"] > yearly_results["buy_hold_return"]).mean())