import yfinance as yf
import pandas as pd

def load_data(symbol="QQQ", start="2005-01-01"):
    df = yf.download(symbol, start=start)

    df = df.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume"
    })

    df = df[["open", "high", "low", "close", "volume"]]

    df = df.dropna()
    df = df.sort_index()
    df.columns = df.columns.droplevel(1)
    
    return df

if __name__ == "__main__":
    df = load_data()
    print(df.head())
    print(df.tail())
    print(df.info())
    df.to_csv("data/raw/qqq.csv")
