import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import os


def fetch_klines(symbol="ETHUSDT", interval="1h", days_back=30):
    url = "https://api.binance.com/api/v3/klines"
    
    end_ms   = int(datetime.utcnow().timestamp() * 1000)
    start_ms = int((datetime.utcnow() - timedelta(days=days_back)).timestamp() * 1000)
    
    all_data = []
    current  = start_ms
    
    print(f"Fetching {symbol} {interval} data for {days_back} days...")
    
    while current < end_ms:
        params = {
            "symbol":    symbol,
            "interval":  interval,
            "startTime": current,
            "endTime":   end_ms,
            "limit":     1000
        }
        resp = requests.get(url, params=params, timeout=10)
        data = resp.json()
        
        if not data:
            break
        
        all_data.extend(data)
        current = data[-1][0] + 1
        time.sleep(0.1)
    
    df = pd.DataFrame(all_data, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "buy_base", "buy_quote", "ignore"
    ])
    
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df["close"]     = df["close"].astype(float)
    df["volume"]    = df["volume"].astype(float)
    df = df.set_index("open_time")[["close", "volume"]]
    
    print(f"Done: {len(df)} candles from {df.index[0]} to {df.index[-1]}")
    return df


def calibrate_parameters(df):
    log_ret = np.log(df["close"] / df["close"].shift(1)).dropna()
    freq = 8760  # 1h data, 8760 hours per year
    
    mu_annual    = log_ret.mean() * freq
    sigma_annual = log_ret.std()  * np.sqrt(freq)
    
    print(f"\n=== GBM Parameters ===")
    print(f"mu    = {mu_annual:.4f}  ({mu_annual*100:.1f}% p.a.)")
    print(f"sigma = {sigma_annual:.4f}  ({sigma_annual*100:.1f}% p.a.)")
    
    threshold = 3.0
    mu_raw    = log_ret.mean()
    sigma_raw = log_ret.std()
    jump_mask = np.abs(log_ret - mu_raw) > threshold * sigma_raw
    n_jumps   = jump_mask.sum()
    
    print(f"\n=== Jump-Diffusion Parameters ===")
    print(f"Jumps detected: {n_jumps} / {len(log_ret)} ({n_jumps/len(log_ret)*100:.2f}%)")
    
    if n_jumps >= 5:
        jump_ret   = log_ret[jump_mask]
        mu_j       = jump_ret.mean()
        sigma_j    = jump_ret.std()
        lam        = (n_jumps / len(log_ret)) * freq
        diff_ret   = log_ret[~jump_mask]
        sigma_diff = diff_ret.std() * np.sqrt(freq)
        mu_diff    = diff_ret.mean() * freq
        
        print(f"lambda  = {lam:.1f} jumps/year")
        print(f"mu_j    = {mu_j:.4f}")
        print(f"sigma_j = {sigma_j:.4f}")
        print(f"sigma (diffusion) = {sigma_diff:.4f}  ({sigma_diff*100:.1f}% p.a.)")
    else:
        mu_diff = mu_annual
        sigma_diff = sigma_annual
        lam = mu_j = sigma_j = 0.0
        print("Too few jumps, falling back to GBM.")
    
    return {
        "mu": mu_diff, "sigma": sigma_diff,
        "lam": lam, "mu_j": mu_j, "sigma_j": sigma_j
    }


def load_data(symbol="ETHUSDT", days_back=30):
    os.makedirs("data", exist_ok=True)
    cache = f"data/{symbol}_{days_back}d.parquet"
    
    if os.path.exists(cache):
        print(f"Loading from cache: {cache}")
        df = pd.read_parquet(cache)
    else:
        df = fetch_klines(symbol, "1h", days_back)
        df.to_parquet(cache)
    
    params = calibrate_parameters(df)
    return df, params
