"""Download a HOLDOUT daily panel of assets never used in any earlier analysis or tuning
(Yahoo Finance chart API, no key).  Output: data/holdout_returns.csv (daily log returns,
common trading days), conditioner SPY."""
import os, json, urllib.request
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TICKERS = ["SPY", "EFA", "EEM", "IWM", "VNQ", "LQD", "IEF", "SLV", "DBA", "FXE", "FXY", "XBI", "SMH"]


def fetch(t):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{t}?range=10y&interval=1d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    r = json.loads(urllib.request.urlopen(req, timeout=60).read())["chart"]["result"][0]
    ind = r["indicators"]
    adj = ind.get("adjclose", [{}])[0].get("adjclose") or ind["quote"][0]["close"]
    s = pd.Series(adj, index=pd.to_datetime(r["timestamp"], unit="s").normalize(), name=t).dropna()
    return s[~s.index.duplicated(keep="last")]


if __name__ == "__main__":
    P = pd.concat([fetch(t) for t in TICKERS], axis=1, join="inner").sort_index()
    R = np.log(P).diff().dropna()
    R.to_csv(os.path.join(HERE, "holdout_returns.csv"))
    json.dump({"tickers": TICKERS, "start": str(R.index[0].date()), "end": str(R.index[-1].date()),
               "n_days": int(len(R))}, open(os.path.join(HERE, "holdout_manifest.json"), "w"), indent=2)
    print(R.shape, R.index[0], R.index[-1])
