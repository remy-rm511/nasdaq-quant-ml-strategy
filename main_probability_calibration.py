import pandas as pd

from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from src.data.load_data import load_data
from src.features.build_features import build_features
from src.features.feature_sets import CHAMPION_FEATURES


raw_df = load_data()

df = build_features(
    raw_df,
    target_horizon=5,
    target_threshold=0.0,
)

features = [f for f in CHAMPION_FEATURES if f in df.columns]

train_years = 8
val_years = 2
test_years = 1
start_year = 2015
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
    val = df.loc[val_start:val_end].copy()
    test = df.loc[test_start:test_end].copy()

    if len(train) < 500 or len(val) < 100 or len(test) < 100:
        continue

    if val["target"].nunique() < 2:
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

    val_raw_proba = model.predict_proba(val[features])[:, 1]
    test_raw_proba = model.predict_proba(test[features])[:, 1]

    calibrator = LogisticRegression()
    calibrator.fit(
        val_raw_proba.reshape(-1, 1),
        val["target"]
    )

    test_calibrated_proba = calibrator.predict_proba(
        test_raw_proba.reshape(-1, 1)
    )[:, 1]

    tmp = test[["target", "future_return"]].copy()
    tmp["test_year"] = test_start_year
    tmp["raw_proba"] = test_raw_proba
    tmp["calibrated_proba"] = test_calibrated_proba

    all_predictions.append(tmp)


oos = pd.concat(all_predictions)

print("\n=== CALIBRATION METRICS ===")
print("Raw Brier Score:", brier_score_loss(oos["target"], oos["raw_proba"]))
print("Calibrated Brier Score:", brier_score_loss(oos["target"], oos["calibrated_proba"]))

print("Raw Log Loss:", log_loss(oos["target"], oos["raw_proba"]))
print("Calibrated Log Loss:", log_loss(oos["target"], oos["calibrated_proba"]))

print("\n=== RAW PROBA CORRELATION ===")
print("raw_proba vs target:", oos["raw_proba"].corr(oos["target"]))
print("raw_proba vs future_return:", oos["raw_proba"].corr(oos["future_return"]))

print("\n=== CALIBRATED PROBA CORRELATION ===")
print("calibrated_proba vs target:", oos["calibrated_proba"].corr(oos["target"]))
print("calibrated_proba vs future_return:", oos["calibrated_proba"].corr(oos["future_return"]))


def print_bin_analysis(df, proba_col, title):
    tmp = df.copy()
    tmp["proba_bin"] = pd.qcut(
        tmp[proba_col],
        q=10,
        duplicates="drop",
    )

    summary = tmp.groupby("proba_bin").agg(
        n=(proba_col, "size"),
        avg_proba=(proba_col, "mean"),
        hit_rate=("target", "mean"),
        avg_future_return=("future_return", "mean"),
        median_future_return=("future_return", "median"),
    )

    print(f"\n=== {title} ===")
    print(summary)


print_bin_analysis(oos, "raw_proba", "RAW PROBABILITY BIN ANALYSIS")
print_bin_analysis(oos, "calibrated_proba", "CALIBRATED PROBABILITY BIN ANALYSIS")