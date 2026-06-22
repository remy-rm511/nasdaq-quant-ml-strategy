import pandas as pd

from src.data.load_data import load_data
from src.features.build_features import build_features
from src.features.feature_sets import CANDIDATE_FEATURES
from src.validation.walk_forward_predictions import walk_forward_oos_predictions

raw_df = load_data()

df = build_features(
    raw_df,
    target_horizon=5,
    target_threshold=0.0,
)

features = [f for f in CANDIDATE_FEATURES if f in df.columns]

oos = walk_forward_oos_predictions(
    df=df,
    features=features,
    train_years=8,
    val_years=2,
    test_years=1,
    start_year=2015,
)

oos["proba_bin"] = pd.qcut(
    oos["proba"],
    q=10,
    duplicates="drop",
)

bin_summary = oos.groupby("proba_bin").agg(
    n=("proba", "size"),
    avg_proba=("proba", "mean"),
    hit_rate=("target", "mean"),
    avg_future_return=("future_return", "mean"),
    median_future_return=("future_return", "median"),
)

print("\n=== PROBABILITY BIN ANALYSIS ===")
print(bin_summary)

print("\n=== PROBA CORRELATION ===")
print("proba vs target:", oos["proba"].corr(oos["target"]))
print("proba vs future_return:", oos["proba"].corr(oos["future_return"]))

print("\n=== PROBA DESCRIBE ===")
print(oos["proba"].describe())