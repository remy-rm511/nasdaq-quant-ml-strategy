import numpy as np


def compute_metrics(bt):
    df = bt.copy()

    strategy_returns = df["strategy_return"].dropna()
    market_returns = df["market_return"].dropna()

    # Equity strategy
    final_equity = df["equity"].iloc[-1]
    total_return = final_equity - 1

    # Buy & Hold
    buy_hold_equity = (1 + market_returns).cumprod()
    buy_hold_final = buy_hold_equity.iloc[-1]
    buy_hold_return = buy_hold_final - 1

    # Sharpe ratio annualisé
    if strategy_returns.std() != 0:
        sharpe = (strategy_returns.mean() / strategy_returns.std()) * np.sqrt(252)
    else:
        sharpe = 0

    # Max drawdown
    running_max = df["equity"].cummax()
    drawdown = df["equity"] / running_max - 1
    max_drawdown = drawdown.min()

    # Profit factor
    gains = strategy_returns[strategy_returns > 0].sum()
    losses = strategy_returns[strategy_returns < 0].sum()

    if losses != 0:
        profit_factor = gains / abs(losses)
    else:
        profit_factor = np.inf

    # CAGR
    days = (df.index[-1] - df.index[0]).days
    years = days / 365.25

    if years > 0:
        cagr = final_equity ** (1 / years) - 1
        buy_hold_cagr = buy_hold_final ** (1 / years) - 1
    else:
        cagr = 0
        buy_hold_cagr = 0

    # Nombre de trades
    trades = df["position"].diff().abs().sum()

    return {
        "final_equity": final_equity,
        "total_return": total_return,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "profit_factor": profit_factor,
        "cagr": cagr,
        "buy_hold_final": buy_hold_final,
        "buy_hold_return": buy_hold_return,
        "buy_hold_cagr": buy_hold_cagr,
        "trades": trades,
    }