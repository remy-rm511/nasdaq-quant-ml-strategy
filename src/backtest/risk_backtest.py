import pandas as pd
import numpy as np


def backtest_long_atr(
    df_test,
    model,
    features,
    threshold=0.55,
    initial_capital=1.0,
    risk_per_trade=0.01,
    max_exposure=1.0,
    sl_atr=1.0,
    tp_atr=2.0,
    max_hold_days=5,
    fee_bps=1.0,
    slippage_bps=2.0,
    setup_filter_col=None,
    setup_filter_min_value=None,
):
    df = df_test.copy()

    df["proba"] = model.predict_proba(df[features])[:, 1]

    fee = fee_bps / 10_000
    slippage = slippage_bps / 10_000

    equity = initial_capital
    position = None
    pending_entry = None

    equity_rows = []
    trades = []

    for i in range(len(df)):
        date = df.index[i]
        row = df.iloc[i]

        # =========================
        # 1. Entrée au prochain open
        # =========================
        if pending_entry is not None and position is None:
            entry_price = row["open"] * (1 + slippage)
            atr = pending_entry["atr"]
            signal_proba = pending_entry["proba"]

            stop_price = entry_price - sl_atr * atr
            take_profit = entry_price + tp_atr * atr

            risk_per_share = entry_price - stop_price

            if risk_per_share > 0:
                capital_risk = equity * risk_per_trade

                shares_risk = capital_risk / risk_per_share
                shares_exposure = (equity * max_exposure) / entry_price

                shares = min(shares_risk, shares_exposure)

                entry_fee = shares * entry_price * fee

                position = {
                    "entry_i": i,
                    "entry_date": date,
                    "entry_price": entry_price,
                    "shares": shares,
                    "stop_price": stop_price,
                    "take_profit": take_profit,
                    "entry_fee": entry_fee,
                    "signal_proba": signal_proba,
                }

            pending_entry = None

        # =========================
        # 2. Gestion de position
        # =========================
        if position is not None:
            holding_days = i - position["entry_i"] + 1

            exit_price = None
            exit_reason = None

            # Gap risk réaliste :
            # si le marché ouvre sous le stop, on sort à l'open, pas au stop théorique
            if row["open"] <= position["stop_price"]:
                exit_price = row["open"] * (1 - slippage)
                exit_reason = "gap_stop_loss"

            # si le marché ouvre au-dessus du take profit, on sort à l'open
            elif row["open"] >= position["take_profit"]:
                exit_price = row["open"] * (1 - slippage)
                exit_reason = "gap_take_profit"

            else:
                hit_stop = row["low"] <= position["stop_price"]
                hit_tp = row["high"] >= position["take_profit"]

                # Hypothèse conservatrice : si TP et SL touchés le même jour, SL d'abord
                if hit_stop and hit_tp:
                    exit_price = position["stop_price"] * (1 - slippage)
                    exit_reason = "stop_and_tp_same_day_conservative_stop"

                elif hit_stop:
                    exit_price = position["stop_price"] * (1 - slippage)
                    exit_reason = "stop_loss"

                elif hit_tp:
                    exit_price = position["take_profit"] * (1 - slippage)
                    exit_reason = "take_profit"

                elif holding_days >= max_hold_days:
                    exit_price = row["close"] * (1 - slippage)
                    exit_reason = "max_holding"

            if exit_price is not None:
                shares = position["shares"]
                entry_price = position["entry_price"]

                exit_fee = shares * exit_price * fee

                pnl = shares * (exit_price - entry_price)
                pnl -= position["entry_fee"]
                pnl -= exit_fee

                equity += pnl

                trades.append({
                    "entry_date": position["entry_date"],
                    "exit_date": date,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "pnl": pnl,
                    "return": pnl / initial_capital,
                    "exit_reason": exit_reason,
                    "holding_days": holding_days,
                    "signal_proba": position["signal_proba"],
                    "equity_after_trade": equity,
                })

                position = None

        # =========================
        # 3. Equity mark-to-market
        # =========================
        if position is not None:
            unrealized_pnl = position["shares"] * (row["close"] - position["entry_price"])
            mtm_equity = equity + unrealized_pnl - position["entry_fee"]
            in_position = 1
        else:
            mtm_equity = equity
            in_position = 0

        equity_rows.append({
            "date": date,
            "equity": mtm_equity,
            "position": in_position,
            "proba": row["proba"],
        })

        # =========================
        # 4. Signal après clôture → entrée demain
        # =========================
        if position is None and i < len(df) - 1:
            setup_ok = True

            if setup_filter_col is not None:
                setup_ok = row[setup_filter_col] >= setup_filter_min_value

            if row["proba"] > threshold and setup_ok and not np.isnan(row["atr_14"]):
                pending_entry = {
                    "signal_date": date,
                    "proba": row["proba"],
                    "atr": row["atr_14"],
                }

    bt = pd.DataFrame(equity_rows).set_index("date")
    bt["strategy_return"] = bt["equity"].pct_change().fillna(0)
    bt["market_return"] = df.loc[bt.index, "close"].pct_change().fillna(0)

    trades_df = pd.DataFrame(trades)

    return bt, trades_df