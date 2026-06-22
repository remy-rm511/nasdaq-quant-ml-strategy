from xgboost import XGBClassifier

def get_feature_columns(df):
    forbidden = [
        "open", "high", "low", "close", "volume",
        "target", "future_return", "future_return_5", "future_return_10",

        # niveaux absolus / colonnes intermédiaires
        "ma_10", "ma_20", "ma_50", "ma_100", "ma_200",
        "rolling_high_20", "rolling_low_20",
        "rolling_high_55", "rolling_low_55",
        "rolling_high_252",
        "volume_ma_20",
        "volume_std_20",
        "atr_14",
        "prev_close",
        "tr_1", "tr_2", "tr_3", "true_range",
        "return_mean_20",
        "return_std_20",
        "volatility_100",
        "range_ma_20",
    ]

    allowed_exact = [
        "return",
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
        "dist_to_high_20",
        "dist_to_low_20",
        "breakout_20",
        "breakdown_20",
        "volume_ratio",
        "atr_pct",

        "dist_ma_100",
        "dist_ma_200",
        "trend_strength_50_200",
        "drawdown_from_high_252",
        "dist_to_high_55",
        "dist_to_low_55",
        "breakout_55",
        "breakdown_55",
        "range_expansion",
        "close_position_in_range",
        "bullish_reaction",
        "bearish_reaction",
        "bull_regime",
        "pullback_in_uptrend",
        "breakout_with_volume",
        "reaction_near_low_20",
        "setup_score",

        # V3 quant features
        "return_zscore_20",
        "risk_adj_momentum_20",
        "vol_regime_20_100",
        "volume_zscore_20",
        "gap_return",
        "upper_wick",
        "lower_wick",
        "breakout_strength_20",
        "breakout_strength_55",
        "trend_slope_20",
        "trend_slope_50",
    ]

    allowed_features = []

    for col in df.columns:
        if col in forbidden:
            continue

        if col.startswith("return_lag_") or col in allowed_exact:
            allowed_features.append(col)

    leaks = [col for col in allowed_features if col in forbidden]

    if leaks:
        raise ValueError(f"Data leakage / forbidden features detected: {leaks}")

    print("\n=== FEATURES USED BY MODEL ===")
    for f in allowed_features:
        print(f)

    return allowed_features


def train_model(df):
    n = len(df)

    train_end = int(n * 0.60)
    val_end = int(n * 0.80)

    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()

    features = get_feature_columns(df)

    X_train = train[features]
    y_train = train["target"]

    X_val = val[features]
    y_val = val["target"]

    X_test = test[features]
    y_test = test["target"]

    model = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42
    )

    model.fit(X_train, y_train)

    return model, train, val, test, X_train, X_val, X_test, y_train, y_val, y_test, features