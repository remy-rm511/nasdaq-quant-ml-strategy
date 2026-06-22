def walk_forward_validation(
    df,
    features,
    thresholds,
    train_size=0.45,
    val_size=0.10,
    test_size=0.10,
):
    results = []

    n = len(df)
    train_len = int(n * train_size)
    val_len = int(n * val_size)
    test_len = int(n * test_size)

    start = 0
    fold = 1

    while start + train_len + val_len + test_len <= n:
        train = df.iloc[start:start + train_len].copy()
        val = df.iloc[start + train_len:start + train_len + val_len].copy()
        test = df.iloc[start + train_len + val_len:start + train_len + val_len + test_len].copy()

        from xgboost import XGBClassifier
        from src.backtest.risk_backtest import backtest_long_atr
        from src.backtest.metrics import compute_metrics

        model = XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
        )

        model.fit(train[features], train["target"])

        best_threshold = None
        best_sharpe = -999

        for threshold in thresholds:
            bt_val, trades_val = backtest_long_atr(
                val, model, features,
                threshold=threshold,
                risk_per_trade=0.01,
                sl_atr=1.0,
                tp_atr=2.0,
                max_hold_days=5,
                fee_bps=1.0,
                slippage_bps=2.0,
            )

            metrics_val = compute_metrics(bt_val)

            if len(trades_val) >= 10 and metrics_val["sharpe"] > best_sharpe:
                best_sharpe = metrics_val["sharpe"]
                best_threshold = threshold

        bt_test, trades_test = backtest_long_atr(
            test, model, features,
            threshold=best_threshold,
            risk_per_trade=0.01,
            sl_atr=1.0,
            tp_atr=2.0,
            max_hold_days=5,
            fee_bps=1.0,
            slippage_bps=2.0,
        )

        metrics_test = compute_metrics(bt_test)

        results.append({
            "fold": fold,
            "start_date": test.index[0],
            "end_date": test.index[-1],
            "best_threshold": best_threshold,
            "test_return": metrics_test["total_return"],
            "test_sharpe": metrics_test["sharpe"],
            "test_drawdown": metrics_test["max_drawdown"],
            "test_profit_factor": metrics_test["profit_factor"],
            "test_cagr": metrics_test["test_cagr"] if "test_cagr" in metrics_test else metrics_test["cagr"],
            "buy_hold_return": metrics_test["buy_hold_return"],
            "n_trades": len(trades_test),
            "time_in_market": bt_test["position"].mean(),
        })

        start += test_len
        fold += 1

    import pandas as pd
    return pd.DataFrame(results)