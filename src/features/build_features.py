import pandas as pd
import numpy as np


def build_features(df):
    df = df.copy()

    # =========================
    # 1. Returns
    # =========================
    df["return"] = df["close"].pct_change()

    for i in range(1, 6):
        df[f"return_lag_{i}"] = df["return"].shift(i)

    # =========================
    # 2. Momentum
    # =========================
    df["momentum_5"] = df["close"].pct_change(5)
    df["momentum_10"] = df["close"].pct_change(10)
    df["momentum_20"] = df["close"].pct_change(20)

    # =========================
    # 3. Moving averages
    # =========================
    df["ma_10"] = df["close"].rolling(10).mean()
    df["ma_20"] = df["close"].rolling(20).mean()
    df["ma_50"] = df["close"].rolling(50).mean()

    # Distance relative aux moyennes mobiles
    df["dist_ma_10"] = df["close"] / df["ma_10"] - 1
    df["dist_ma_20"] = df["close"] / df["ma_20"] - 1
    df["dist_ma_50"] = df["close"] / df["ma_50"] - 1

    # =========================
    # 4. Volatility
    # =========================
    df["volatility_10"] = df["return"].rolling(10).std()
    df["volatility_20"] = df["return"].rolling(20).std()

    # =========================
    # 5. Range / réaction du prix
    # =========================
    df["daily_range"] = (df["high"] - df["low"]) / df["close"]
    df["body"] = (df["close"] - df["open"]) / df["open"]

    # =========================
    # 6. Zones : rolling high / rolling low
    # =========================
    df["rolling_high_20"] = df["high"].rolling(20).max()
    df["rolling_low_20"] = df["low"].rolling(20).min()

    df["dist_to_high_20"] = df["close"] / df["rolling_high_20"] - 1
    df["dist_to_low_20"] = df["close"] / df["rolling_low_20"] - 1

    # Breakout / breakdown
    df["breakout_20"] = (df["close"] > df["rolling_high_20"].shift(1)).astype(int)
    df["breakdown_20"] = (df["close"] < df["rolling_low_20"].shift(1)).astype(int)

    # =========================
    # 7. Volume relatif
    # =========================
    df["volume_ma_20"] = df["volume"].rolling(20).mean()
    df["volume_ratio"] = df["volume"] / df["volume_ma_20"]

    # =========================
    # 8. Target t+5
    # =========================
    df["future_return_5"] = df["close"].shift(-5) / df["close"] - 1
    df["target"] = (df["future_return_5"] > 0).astype(int)

    # =========================
    # ATR / Risk features
    # =========================
    df["prev_close"] = df["close"].shift(1)

    df["tr_1"] = df["high"] - df["low"]
    df["tr_2"] = (df["high"] - df["prev_close"]).abs()
    df["tr_3"] = (df["low"] - df["prev_close"]).abs()

    df["true_range"] = df[["tr_1", "tr_2", "tr_3"]].max(axis=1)

    df["atr_14"] = df["true_range"].rolling(14).mean()
    df["atr_pct"] = df["atr_14"] / df["close"]

    df = df.dropna()

    return df
