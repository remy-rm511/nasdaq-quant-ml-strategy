import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from xgboost import XGBClassifier

from src.data.load_data import load_data
from src.features.build_features import build_features
from src.features.feature_sets import CHAMPION_FEATURES


REPORT_DIR = Path("reports/statistics")
FIGURE_DIR = Path("reports/figures")
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

EXPERIMENT_NAME = "baseline_max_hold_5"


def load_daily_equity():
    path = REPORT_DIR / f"{EXPERIMENT_NAME}_daily_equity.csv"
    daily = pd.read_csv(path)

    if "date" in daily.columns:
        daily["date"] = pd.to_datetime(daily["date"])
    elif "Unnamed: 0" in daily.columns:
        daily = daily.rename(columns={"Unnamed: 0": "date"})
        daily["date"] = pd.to_datetime(daily["date"])
    else:
        raise ValueError("No date column found in daily equity CSV.")

    daily = daily.sort_values("date").reset_index(drop=True)

    daily["strategy_equity"] = (1 + daily["strategy_return"]).cumprod()

    if "market_return" in daily.columns:
        daily["market_equity"] = (1 + daily["market_return"]).cumprod()

    return daily


def load_trades():
    path = REPORT_DIR / f"{EXPERIMENT_NAME}_oos_trades.csv"
    trades = pd.read_csv(path)

    trades["entry_date"] = pd.to_datetime(trades["entry_date"])
    trades["exit_date"] = pd.to_datetime(trades["exit_date"])

    return trades


def save_equity_curve(daily):
    plt.figure(figsize=(12, 6))

    plt.plot(daily["date"], daily["strategy_equity"], label="Strategy")

    if "market_equity" in daily.columns:
        plt.plot(daily["date"], daily["market_equity"], label="QQQ buy & hold")

    plt.title("Out-of-sample equity curve")
    plt.xlabel("Date")
    plt.ylabel("Equity growth")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "equity_curve.png", dpi=200)
    plt.close()


def save_drawdown_curve(daily):
    from matplotlib.ticker import PercentFormatter

    equity = daily["strategy_equity"]
    running_max = equity.cummax()
    drawdown = equity / running_max - 1

    max_dd = drawdown.min()
    max_dd_idx = drawdown.idxmin()
    max_dd_date = daily.loc[max_dd_idx, "date"]

    plt.figure(figsize=(12, 6))

    plt.plot(daily["date"], drawdown, label="Strategy drawdown")
    plt.fill_between(daily["date"], drawdown, 0, alpha=0.25)

    plt.axhline(0, linewidth=1)
    plt.scatter(max_dd_date, max_dd)

    plt.annotate(
        f"Max drawdown: {max_dd:.1%}",
        xy=(max_dd_date, max_dd),
        xytext=(max_dd_date, max_dd * 0.75),
        arrowprops=dict(arrowstyle="->"),
    )

    plt.title("Out-of-sample strategy drawdown")
    plt.xlabel("Date")
    plt.ylabel("Drawdown")
    plt.gca().yaxis.set_major_formatter(PercentFormatter(1.0))

    plt.ylim(min(max_dd * 1.15, -0.02), 0.01)

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "drawdown_curve.png", dpi=200)
    plt.close()


def save_returns_by_year(daily):
    yearly = daily.groupby("test_year").agg(
        strategy_return=("strategy_return", lambda x: (1 + x).prod() - 1),
        market_return=("market_return", lambda x: (1 + x).prod() - 1),
    ).reset_index()

    x = np.arange(len(yearly))
    width = 0.35

    plt.figure(figsize=(12, 6))
    plt.bar(x - width / 2, yearly["strategy_return"], width, label="Strategy")
    plt.bar(x + width / 2, yearly["market_return"], width, label="QQQ buy & hold")

    plt.title("Out-of-sample returns by year")
    plt.xlabel("Year")
    plt.ylabel("Return")
    plt.xticks(x, yearly["test_year"])
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "returns_by_year.png", dpi=200)
    plt.close()


def compute_feature_importance_stability():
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

    rows = []

    for test_year in range(start_year, end_year + 1):
        train_start = f"{test_year - train_years - val_years}-01-01"
        train_end = f"{test_year - val_years}-01-01"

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

        importance = model.get_booster().get_score(importance_type="gain")

        row = {"test_year": test_year}

        for feature in features:
            row[feature] = importance.get(feature, 0.0)

        total = sum(row[f] for f in features)

        if total > 0:
            for feature in features:
                row[feature] = row[feature] / total

        rows.append(row)

    importance_df = pd.DataFrame(rows)

    summary = []

    for feature in features:
        summary.append({
            "feature": feature,
            "avg_importance": importance_df[feature].mean(),
            "std_importance": importance_df[feature].std(),
            "active_folds_pct": (importance_df[feature] > 0).mean(),
        })

    summary = pd.DataFrame(summary)
    summary = summary.sort_values("avg_importance", ascending=False)

    return summary


def save_feature_importance_chart():
    summary = compute_feature_importance_stability()

    top = summary.head(15).sort_values("avg_importance")

    plt.figure(figsize=(10, 7))
    plt.barh(top["feature"], top["avg_importance"])
    plt.title("Average XGBoost feature importance across walk-forward folds")
    plt.xlabel("Normalized average gain importance")
    plt.ylabel("Feature")
    plt.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "feature_importance.png", dpi=200)
    plt.close()

    summary.to_csv(FIGURE_DIR / "feature_importance_summary.csv", index=False)


def save_probability_bins_chart(trades):
    trades = trades.copy()

    trades["proba_bin"] = pd.qcut(
        trades["signal_proba"],
        q=10,
        duplicates="drop",
    )

    proba_summary = trades.groupby("proba_bin", observed=False).agg(
        n_trades=("return", "size"),
        avg_signal_proba=("signal_proba", "mean"),
        expectancy=("return", "mean"),
        win_rate=("return", lambda x: (x > 0).mean()),
    ).reset_index()

    proba_summary["bin_label"] = proba_summary["avg_signal_proba"].round(2).astype(str)

    plt.figure(figsize=(12, 6))
    plt.bar(proba_summary["bin_label"], proba_summary["expectancy"])
    plt.title("Trade expectancy by XGBoost probability bucket")
    plt.xlabel("Average signal probability bucket")
    plt.ylabel("Average trade return")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "probability_bins_expectancy.png", dpi=200)
    plt.close()

    proba_summary.to_csv(FIGURE_DIR / "probability_bins_summary.csv", index=False)


def save_trade_distribution(trades):
    plt.figure(figsize=(12, 6))
    plt.hist(trades["return"], bins=40)
    plt.axvline(trades["return"].mean(), linestyle="--", label="Mean return")
    plt.title("Distribution of out-of-sample trade returns")
    plt.xlabel("Trade return")
    plt.ylabel("Number of trades")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "trade_return_distribution.png", dpi=200)
    plt.close()


def save_exit_reason_chart(trades):
    exit_summary = trades.groupby("exit_reason").agg(
        n_trades=("return", "size"),
        expectancy=("return", "mean"),
    ).reset_index()

    exit_summary = exit_summary.sort_values("n_trades", ascending=True)

    plt.figure(figsize=(10, 6))
    plt.barh(exit_summary["exit_reason"], exit_summary["n_trades"])
    plt.title("Trade count by exit reason")
    plt.xlabel("Number of trades")
    plt.ylabel("Exit reason")
    plt.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "exit_reason_counts.png", dpi=200)
    plt.close()

    exit_summary.to_csv(FIGURE_DIR / "exit_reason_summary.csv", index=False)


def main():
    daily = load_daily_equity()
    trades = load_trades()

    save_equity_curve(daily)
    save_drawdown_curve(daily)
    save_returns_by_year(daily)
    save_feature_importance_chart()
    save_probability_bins_chart(trades)
    save_trade_distribution(trades)
    save_exit_reason_chart(trades)

    print("\n=== RESEARCH CHARTS GENERATED ===")
    print(FIGURE_DIR / "equity_curve.png")
    print(FIGURE_DIR / "drawdown_curve.png")
    print(FIGURE_DIR / "returns_by_year.png")
    print(FIGURE_DIR / "feature_importance.png")
    print(FIGURE_DIR / "probability_bins_expectancy.png")
    print(FIGURE_DIR / "trade_return_distribution.png")
    print(FIGURE_DIR / "exit_reason_counts.png")


if __name__ == "__main__":
    main()