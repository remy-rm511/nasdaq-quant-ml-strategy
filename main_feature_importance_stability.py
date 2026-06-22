import pandas as pd
from xgboost import XGBClassifier

from src.data.load_data import load_data
from src.features.build_features import build_features
from src.features.feature_sets import CANDIDATE_FEATURES


raw_df = load_data()

df = build_features(
    raw_df,
    target_horizon=5,
    target_threshold=0.0,
)

features = [f for f in CANDIDATE_FEATURES if f in df.columns]

train_years = 8
val_years = 2
test_years = 1
start_year = 2015
end_year = df.index.max().year - test_years

importance_rows = []
rank_rows = []

for test_start_year in range(start_year, end_year + 1):
    train_start = f"{test_start_year - train_years - val_years}-01-01"
    train_end = f"{test_start_year - val_years}-01-01"

    train = df.loc[train_start:train_end].copy()

    if len(train) < 500:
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

    raw_importance = model.get_booster().get_score(importance_type="gain")

    row = {"test_year": test_start_year}
    for feature in features:
        row[feature] = raw_importance.get(feature, 0.0)

    total_importance = sum(row[f] for f in features)

    if total_importance > 0:
        for feature in features:
            row[feature] = row[feature] / total_importance

    importance_rows.append(row)

    rank_series = pd.Series(
        {feature: row[feature] for feature in features}
    ).rank(ascending=False, method="min")

    rank_row = {"test_year": test_start_year}
    for feature in features:
        rank_row[feature] = rank_series[feature]

    rank_rows.append(rank_row)


importance_df = pd.DataFrame(importance_rows)
rank_df = pd.DataFrame(rank_rows)

summary_rows = []

for feature in features:
    avg_importance = importance_df[feature].mean()
    std_importance = importance_df[feature].std()
    active_folds_pct = (importance_df[feature] > 0).mean()
    avg_rank = rank_df[feature].mean()

    summary_rows.append({
        "feature": feature,
        "avg_importance": avg_importance,
        "std_importance": std_importance,
        "active_folds_pct": active_folds_pct,
        "avg_rank": avg_rank,
    })

summary = pd.DataFrame(summary_rows)

summary = summary.sort_values(
    ["avg_importance", "active_folds_pct"],
    ascending=False,
)

print("\n=== FEATURE IMPORTANCE STABILITY TOP 20 ===")
print(summary.head(20))

print("\n=== FEATURE IMPORTANCE STABILITY BOTTOM 20 ===")
print(summary.tail(20))

print("\n=== MOST STABLE IMPORTANT FEATURES ===")
stable = summary[
    (summary["active_folds_pct"] >= 0.8)
    & (summary["avg_rank"] <= 12)
]
print(stable)