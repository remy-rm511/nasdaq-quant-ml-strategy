import pandas as pd
import numpy as np


def build_features(df, target_horizon=5, target_threshold=0.0):
    df = df.copy()

    # returns
    df["return"] = df["close"].pct_change()

    for i in range(1, 6):
        df[f"return_lag_{i}"] = df["return"].shift(i)

    # momentum
    df["momentum_5"] = df["close"].pct_change(5)
    df["momentum_10"] = df["close"].pct_change(10)
    df["momentum_20"] = df["close"].pct_change(20)

    # moving averages
    df["ma_10"] = df["close"].rolling(10).mean()
    df["ma_20"] = df["close"].rolling(20).mean()
    df["ma_50"] = df["close"].rolling(50).mean()

    df["dist_ma_10"] = df["close"] / df["ma_10"] - 1
    df["dist_ma_20"] = df["close"] / df["ma_20"] - 1
    df["dist_ma_50"] = df["close"] / df["ma_50"] - 1

    # volatility
    df["volatility_10"] = df["return"].rolling(10).std()
    df["volatility_20"] = df["return"].rolling(20).std()

    # price action
    df["daily_range"] = (df["high"] - df["low"]) / df["close"]
    df["body"] = (df["close"] - df["open"]) / df["open"]

    # zones
    df["rolling_high_20"] = df["high"].rolling(20).max()
    df["rolling_low_20"] = df["low"].rolling(20).min()

    df["dist_to_high_20"] = df["close"] / df["rolling_high_20"] - 1
    df["dist_to_low_20"] = df["close"] / df["rolling_low_20"] - 1

    df["breakout_20"] = (df["close"] > df["rolling_high_20"].shift(1)).astype(int)
    df["breakdown_20"] = (df["close"] < df["rolling_low_20"].shift(1)).astype(int)

    # volume
    df["volume_ma_20"] = df["volume"].rolling(20).mean()
    df["volume_ratio"] = df["volume"] / df["volume_ma_20"]

    # ATR
    df["prev_close"] = df["close"].shift(1)
    df["tr_1"] = df["high"] - df["low"]
    df["tr_2"] = (df["high"] - df["prev_close"]).abs()
    df["tr_3"] = (df["low"] - df["prev_close"]).abs()
    df["true_range"] = df[["tr_1", "tr_2", "tr_3"]].max(axis=1)
    df["atr_14"] = df["true_range"].rolling(14).mean()
    df["atr_pct"] = df["atr_14"] / df["close"]

    # =========================
    # Market regime features
    # =========================
    df["ma_100"] = df["close"].rolling(100).mean()
    df["ma_200"] = df["close"].rolling(200).mean()

    df["dist_ma_100"] = df["close"] / df["ma_100"] - 1
    df["dist_ma_200"] = df["close"] / df["ma_200"] - 1

    df["trend_strength_50_200"] = df["ma_50"] / df["ma_200"] - 1

    df["rolling_high_252"] = df["high"].rolling(252).max()
    df["drawdown_from_high_252"] = df["close"] / df["rolling_high_252"] - 1

    # =========================
    # Breakout / compression features
    # =========================
    df["rolling_high_55"] = df["high"].rolling(55).max()
    df["rolling_low_55"] = df["low"].rolling(55).min()

    df["dist_to_high_55"] = df["close"] / df["rolling_high_55"] - 1
    df["dist_to_low_55"] = df["close"] / df["rolling_low_55"] - 1

    df["breakout_55"] = (df["close"] > df["rolling_high_55"].shift(1)).astype(int)
    df["breakdown_55"] = (df["close"] < df["rolling_low_55"].shift(1)).astype(int)

    df["range_ma_20"] = df["daily_range"].rolling(20).mean()
    df["range_expansion"] = df["daily_range"] / df["range_ma_20"]

    # =========================
    # Price reaction features
    # =========================
    df["close_position_in_range"] = (
        (df["close"] - df["low"]) / (df["high"] - df["low"])
    )

    df["close_position_in_range"] = df["close_position_in_range"].replace(
        [float("inf"), -float("inf")],
        0
    )

    df["bullish_reaction"] = (
        (df["body"] > 0)
        & (df["close_position_in_range"] > 0.65)
    ).astype(int)

    df["bearish_reaction"] = (
        (df["body"] < 0)
        & (df["close_position_in_range"] < 0.35)
    ).astype(int)

    # =========================
    # Setup features - Setup trader quantifié
    # =========================
    df["bull_regime"] = (df["dist_ma_200"] > 0).astype(int)

    df["pullback_in_uptrend"] = (
        (df["bull_regime"] == 1)
        & (df["dist_ma_50"] > 0)
        & (df["dist_ma_10"] < 0.01)
        & (df["dist_ma_10"] > -0.03)
    ).astype(int)

    df["breakout_with_volume"] = (
        (df["breakout_55"] == 1)
        & (df["volume_ratio"] > 1.1)
    ).astype(int)

    df["reaction_near_low_20"] = (
        (df["dist_to_low_20"] < 0.03)
        & (df["bullish_reaction"] == 1)
    ).astype(int)

    df["setup_score"] = (
        df["pullback_in_uptrend"]
        + df["breakout_with_volume"]
        + df["reaction_near_low_20"]
    )

    # =========================
    # Advanced quantitative features V3
    # =========================

    # Return z-score : est-ce que le mouvement récent est anormal ?
    df["return_mean_20"] = df["return"].rolling(20).mean()
    df["return_std_20"] = df["return"].rolling(20).std()
    df["return_zscore_20"] = (df["return"] - df["return_mean_20"]) / df["return_std_20"]

    # Momentum ajusté du risque
    df["risk_adj_momentum_20"] = df["momentum_20"] / df["volatility_20"]

    # Volatility regime : volatilité actuelle vs volatilité moyenne longue
    df["volatility_100"] = df["return"].rolling(100).std()
    df["vol_regime_20_100"] = df["volatility_20"] / df["volatility_100"]

    # Volume shock : volume anormal
    df["volume_std_20"] = df["volume"].rolling(20).std()
    df["volume_zscore_20"] = (df["volume"] - df["volume_ma_20"]) / df["volume_std_20"]

    # Gap overnight
    df["gap_return"] = df["open"] / df["close"].shift(1) - 1

    # Wicks / réaction de bougie
    df["upper_wick"] = (df["high"] - df[["open", "close"]].max(axis=1)) / df["close"]
    df["lower_wick"] = (df[["open", "close"]].min(axis=1) - df["low"]) / df["close"]

    # Breakout strength continu
    df["breakout_strength_20"] = df["close"] / df["rolling_high_20"].shift(1) - 1
    df["breakout_strength_55"] = df["close"] / df["rolling_high_55"].shift(1) - 1

    # Trend slope
    df["trend_slope_20"] = df["ma_20"] / df["ma_20"].shift(20) - 1
    df["trend_slope_50"] = df["ma_50"] / df["ma_50"].shift(50) - 1

    # target configurable
    df[f"future_return_{target_horizon}"] = (
        df["close"].shift(-target_horizon) / df["close"] - 1
    )

    df["future_return"] = df[f"future_return_{target_horizon}"]
    df["target"] = (df["future_return"] > target_threshold).astype(int)

    df = df.dropna()

    return df
