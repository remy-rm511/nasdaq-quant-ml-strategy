BASE_FEATURES = [
    "return",
    "return_lag_1",
    "return_lag_2",
    "return_lag_3",
    "return_lag_4",
    "return_lag_5",
    "momentum_5",
    "momentum_10",
    "momentum_20",
    "dist_ma_10",
    "dist_ma_20",
    "dist_ma_50",
    "volatility_10",
    "volatility_20",
    "daily_range",
    "body",
    "volume_ratio",
    "atr_pct",
]

ZONE_FEATURES = [
    "dist_to_high_20",
    "dist_to_low_20",
    "breakout_20",
    "breakdown_20",
    "dist_to_high_55",
    "dist_to_low_55",
    "breakout_55",
    "breakdown_55",
]

REGIME_FEATURES = [
    "dist_ma_100",
    "dist_ma_200",
    "trend_strength_50_200",
    "drawdown_from_high_252",
    "bull_regime",
]

SETUP_FEATURES = [
    "range_expansion",
    "close_position_in_range",
    "bullish_reaction",
    "bearish_reaction",
    "pullback_in_uptrend",
    "breakout_with_volume",
    "reaction_near_low_20",
    "setup_score",
]

FULL_FEATURES = (
    BASE_FEATURES
    + ZONE_FEATURES
    + REGIME_FEATURES
    + SETUP_FEATURES
)

CANDIDATE_FEATURES = BASE_FEATURES + ZONE_FEATURES

STABLE_IMPORTANT_FEATURES = [
    "atr_pct",
    "dist_ma_10",
    "dist_to_high_55",
    "volatility_20",
    "dist_to_low_20",
    "momentum_20",
    "momentum_5",
    "dist_to_low_55",
    "dist_ma_50",
    "volatility_10",
    "dist_ma_20",
]

TOP_15_IMPORTANT_FEATURES = [
    "atr_pct",
    "dist_ma_10",
    "dist_to_high_55",
    "volatility_20",
    "dist_to_low_20",
    "momentum_20",
    "momentum_5",
    "dist_to_low_55",
    "dist_ma_50",
    "volatility_10",
    "dist_ma_20",
    "dist_to_high_20",
    "volume_ratio",
    "momentum_10",
    "daily_range",
]

CHAMPION_FEATURES = STABLE_IMPORTANT_FEATURES