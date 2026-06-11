import pandas as pd


def get_feature_importance(model, features):
    importance = model.feature_importances_

    df_importance = pd.DataFrame({
        "feature": features,
        "importance": importance
    })

    df_importance = df_importance.sort_values(
        by="importance",
        ascending=False
    )

    return df_importance