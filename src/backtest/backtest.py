def backtest(df_test, model, features, threshold=0.55):
    df = df_test.copy()

    # Probabilité que target = 1
    df["proba"] = model.predict_proba(df[features])[:, 1]

    # Signal long-only
    df["position"] = (df["proba"] > threshold).astype(int)

    # Rendement du marché
    df["market_return"] = df["close"].pct_change()

    # Position shiftée pour éviter d'utiliser le signal du jour sur le même close
    df["strategy_return"] = df["position"].shift(1) * df["market_return"]

    df = df.dropna()

    # Courbe de capital
    df["equity"] = (1 + df["strategy_return"]).cumprod()

    return df


