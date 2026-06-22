from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.data.load_data import load_data
from src.features.build_features import build_features
from src.features.feature_sets import CANDIDATE_FEATURES
from src.validation.walk_forward_yearly import walk_forward_yearly


raw_df = load_data()

df = build_features(
    raw_df,
    target_horizon=5,
    target_threshold=0.0,
)

features = [f for f in CANDIDATE_FEATURES if f in df.columns]

thresholds = [0.45, 0.50, 0.52, 0.55, 0.57, 0.60, 0.65]

model_experiments = [
    {
        "name": "logistic_regression",
        "factory": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000)
        ),
    },
    {
        "name": "random_forest",
        "factory": lambda: RandomForestClassifier(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=20,
            random_state=42,
            n_jobs=-1,
        ),
    },
    {
        "name": "xgboost",
        "factory": lambda: XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
        ),
    },
]

results = []

for exp in model_experiments:
    print("\n==============================")
    print("MODEL:", exp["name"])
    print("==============================")

    yearly_results = walk_forward_yearly(
        df=df,
        features=features,
        thresholds=thresholds,
        train_years=8,
        val_years=2,
        test_years=1,
        start_year=2015,
        sl_atr=1.0,
        tp_atr=2.0,
        max_hold_days=5,
        fee_bps=1.0,
        slippage_bps=2.0,
        model_factory=exp["factory"],
    )

    if yearly_results.empty:
        print("No valid results. Skipping.")
        continue

    summary = yearly_results[[
        "test_return",
        "test_sharpe",
        "test_drawdown",
        "test_profit_factor",
        "buy_hold_return",
        "n_trades",
        "time_in_market",
    ]].mean()

    positive_years = (yearly_results["test_return"] > 0).mean()
    beating_buy_hold = (
        yearly_results["test_return"] > yearly_results["buy_hold_return"]
    ).mean()

    row = {
        "model": exp["name"],
        "n_years_evaluated": len(yearly_results),
        "avg_return": summary["test_return"],
        "avg_sharpe": summary["test_sharpe"],
        "avg_drawdown": summary["test_drawdown"],
        "avg_profit_factor": summary["test_profit_factor"],
        "avg_buy_hold_return": summary["buy_hold_return"],
        "avg_trades": summary["n_trades"],
        "time_in_market": summary["time_in_market"],
        "positive_years": positive_years,
        "beating_buy_hold": beating_buy_hold,
    }

    results.append(row)

print("\n=== MODEL BENCHMARK RESULTS ===")
for r in results:
    print(r)