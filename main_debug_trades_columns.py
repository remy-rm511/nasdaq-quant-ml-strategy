import inspect
from xgboost import XGBClassifier

from src.data.load_data import load_data
from src.features.build_features import build_features
from src.features.feature_sets import CHAMPION_FEATURES
from src.backtest.risk_backtest import backtest_long_atr


print("\n=== backtest_long_atr SIGNATURE ===")
print(inspect.signature(backtest_long_atr))

raw_df = load_data()

df = build_features(
    raw_df,
    target_horizon=5,
    target_threshold=0.0,
)

features = [f for f in CHAMPION_FEATURES if f in df.columns]

train = df.loc["2010-01-01":"2019-01-01"].copy()
test = df.loc["2020-01-01":"2021-01-01"].copy()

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

result = backtest_long_atr(
    test,
    model,
    features,
    threshold=0.60,
    sl_atr=1.0,
    tp_atr=2.0,
    max_hold_days=5,
    fee_bps=1.0,
    slippage_bps=2.0,
)

print("\n=== BACKTEST RETURN TYPE ===")
print(type(result))

if isinstance(result, tuple):
    print("\nTuple length:", len(result))

    for i, item in enumerate(result):
        print(f"\n--- ITEM {i} ---")
        print(type(item))

        if hasattr(item, "columns"):
            print("Columns:")
            print(item.columns)
            print("\nHead:")
            print(item.head())
            print("\nTail:")
            print(item.tail())
        else:
            print(item)

elif isinstance(result, dict):
    print("\nDict keys:")
    print(result.keys())

    for key, item in result.items():
        print(f"\n--- KEY {key} ---")
        print(type(item))

        if hasattr(item, "columns"):
            print("Columns:")
            print(item.columns)
            print("\nHead:")
            print(item.head())
            print("\nTail:")
            print(item.tail())
        else:
            print(item)

else:
    print(result)