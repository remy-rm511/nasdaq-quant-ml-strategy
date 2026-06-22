import pandas as pd
from xgboost import XGBClassifier

from src.backtest.risk_backtest import backtest_long_atr
from src.backtest.metrics import compute_metrics


def walk_forward_yearly(
    df,
    features,
    thresholds,
    train_years=8,
    val_years=2,
    test_years=1,
    start_year=2015,
    end_year=None,
    risk_per_trade=0.01,
    sl_atr=1.0,
    tp_atr=2.0,
    max_hold_days=5,
    fee_bps=1.0,
    slippage_bps=2.0,
    setup_filter_col=None,
    setup_filter_min_value=None,
    model_factory=None,
):
    results = []

    if end_year is None:
        end_year = df.index.max().year - test_years

    fold = 1

    for test_start_year in range(start_year, end_year + 1):
        train_start = f"{test_start_year - train_years - val_years}-01-01"
        train_end = f"{test_start_year - val_years}-01-01"

        val_start = train_end
        val_end = f"{test_start_year}-01-01"

        test_start = val_end
        test_end = f"{test_start_year + test_years}-01-01"

        train = df.loc[train_start:train_end].copy()
        val = df.loc[val_start:val_end].copy()
        test = df.loc[test_start:test_end].copy()

        if len(train) < 500 or len(val) < 100 or len(test) < 100:
            continue

        if model_factory is None:
            model = XGBClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=42,
            )
        else:
            model = model_factory()

        model.fit(train[features], train["target"])

        best_threshold = None
        best_score = -999

        for threshold in thresholds:
            bt_val, trades_val = backtest_long_atr(
                val,
                model,
                features,
                threshold=threshold,
                risk_per_trade=risk_per_trade,
                sl_atr=sl_atr,
                tp_atr=tp_atr,
                max_hold_days=max_hold_days,
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
                setup_filter_col=setup_filter_col,
                setup_filter_min_value=setup_filter_min_value,
            )

            metrics_val = compute_metrics(bt_val)

            if len(trades_val) < 10:
                continue

            # Score plus robuste que Sharpe seul
            score = (
                metrics_val["sharpe"]
                + metrics_val["profit_factor"]
                + metrics_val["total_return"]
                + metrics_val["max_drawdown"]
            )

            if score > best_score:
                best_score = score
                best_threshold = threshold

        if best_threshold is None:
            continue

        bt_test, trades_test = backtest_long_atr(
            test,
            model,
            features,
            threshold=best_threshold,
            risk_per_trade=risk_per_trade,
            sl_atr=sl_atr,
            tp_atr=tp_atr,
            max_hold_days=max_hold_days,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            setup_filter_col=setup_filter_col,
            setup_filter_min_value=setup_filter_min_value,
        )

        metrics_test = compute_metrics(bt_test)

        results.append({
            "fold": fold,
            "test_year": test_start_year,
            "start_date": test.index[0],
            "end_date": test.index[-1],
            "best_threshold": best_threshold,
            "test_return": metrics_test["total_return"],
            "test_sharpe": metrics_test["sharpe"],
            "test_drawdown": metrics_test["max_drawdown"],
            "test_profit_factor": metrics_test["profit_factor"],
            "test_cagr": metrics_test["cagr"],
            "buy_hold_return": metrics_test["buy_hold_return"],
            "n_trades": len(trades_test),
            "time_in_market": bt_test["position"].mean(),
        })

        fold += 1

    return pd.DataFrame(results)