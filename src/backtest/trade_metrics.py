import numpy as np


def compute_trade_metrics(trades_df, risk_per_trade=0.01):
    df = trades_df.copy()

    if df.empty:
        return {}

    df["equity_before_trade"] = df["equity_after_trade"] - df["pnl"]
    df["return_on_equity"] = df["pnl"] / df["equity_before_trade"]
    df["R_multiple"] = df["pnl"] / (df["equity_before_trade"] * risk_per_trade)

    wins = df[df["pnl"] > 0]
    losses = df[df["pnl"] < 0]

    total_profit = wins["pnl"].sum()
    total_loss = losses["pnl"].sum()

    win_rate = len(wins) / len(df)

    avg_win = wins["return_on_equity"].mean() if len(wins) > 0 else 0
    avg_loss = losses["return_on_equity"].mean() if len(losses) > 0 else 0

    expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)

    profit_factor = (
        total_profit / abs(total_loss)
        if total_loss != 0
        else np.inf
    )

    return {
        "n_trades": len(df),
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "expectancy_per_trade": expectancy,
        "avg_R": df["R_multiple"].mean(),
        "median_R": df["R_multiple"].median(),
        "best_R": df["R_multiple"].max(),
        "worst_R": df["R_multiple"].min(),
        "profit_factor_trades": profit_factor,
        "avg_holding_days": df["holding_days"].mean(),
    }