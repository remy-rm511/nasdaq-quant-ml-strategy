from xgboost import XGBClassifier

def get_feature_columns(df):
    excluded_cols = [
        "open", "high", "low", "close", "volume",
        "target", "future_return_5",

        # ❌ niveaux absolus (on les enlève)
        "ma_10", "ma_20", "ma_50",
        "rolling_high_20", "rolling_low_20",
        "volume_ma_20", "volume_std_20",
        "atr_14",

        # ❌ colonnes techniques intermédiaires
        "prev_close", "tr_1", "tr_2", "tr_3", "true_range"
    ]

    return [col for col in df.columns if col not in excluded_cols]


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