from src.backtest.backtest import backtest
from src.backtest.metrics import compute_metrics


def threshold_analysis(test, model, features, thresholds):
    results = []

    for threshold in thresholds:
        bt = backtest(test, model, features, threshold=threshold)
        metrics = compute_metrics(bt)

        results.append({
            "threshold": threshold,
            "final_equity": metrics["final_equity"],
            "total_return": metrics["total_return"],
            "sharpe": metrics["sharpe"],
            "max_drawdown": metrics["max_drawdown"],
            "profit_factor": metrics["profit_factor"],
            "cagr": metrics["cagr"],
            "trades": metrics["trades"],
            "buy_hold_return": metrics["buy_hold_return"],
        })

    return results
