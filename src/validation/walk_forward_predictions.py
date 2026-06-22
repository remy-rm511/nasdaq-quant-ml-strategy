import pandas as pd
from xgboost import XGBClassifier


def walk_forward_oos_predictions(
    df,
    features,
    train_years=8,
    val_years=2,
    test_years=1,
    start_year=2015,
    end_year=None,
):
    if end_year is None:
        end_year = df.index.max().year - test_years

    all_predictions = []

    for test_start_year in range(start_year, end_year + 1):
        train_start = f"{test_start_year - train_years - val_years}-01-01"
        train_end = f"{test_start_year - val_years}-01-01"

        val_start = train_end
        val_end = f"{test_start_year}-01-01"

        test_start = val_end
        test_end = f"{test_start_year + test_years}-01-01"

        train = df.loc[train_start:train_end].copy()
        test = df.loc[test_start:test_end].copy()

        if len(train) < 500 or len(test) < 100:
            continue

        model = XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
        )

        model.fit(train[features], train["target"])

        test["proba"] = model.predict_proba(test[features])[:, 1]
        test["test_year"] = test_start_year

        cols = [
            "test_year",
            "proba",
            "target",
            "future_return",
            "return",
            "close",
        ]

        available_cols = [col for col in cols if col in test.columns]

        all_predictions.append(test[available_cols])

    return pd.concat(all_predictions)