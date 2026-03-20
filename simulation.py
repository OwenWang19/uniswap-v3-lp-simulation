import numpy as np
import pandas as pd


def simulate_gbm(S0, mu, sigma, T, dt, n_paths):
    n_steps = int(T / dt)
    Z = np.random.standard_normal((n_steps, n_paths))
    log_ret = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    log_price = np.vstack([np.zeros(n_paths), np.cumsum(log_ret, axis=0)])
    return S0 * np.exp(log_price)


def simulate_jump_diffusion(S0, mu, sigma, lam, mu_j, sigma_j, T, dt, n_paths):
    n_steps = int(T / dt)
    k = np.exp(mu_j + 0.5 * sigma_j**2) - 1

    Z         = np.random.standard_normal((n_steps, n_paths))
    diffusion = (mu - lam * k - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z

    N     = np.random.poisson(lam * dt, (n_steps, n_paths))
    J     = np.random.normal(mu_j, sigma_j, (n_steps, n_paths))
    jumps = N * J

    log_ret   = diffusion + jumps
    log_price = np.vstack([np.zeros(n_paths), np.cumsum(log_ret, axis=0)])
    return S0 * np.exp(log_price)


def il_v3(S, pa, pb, S0):
    sqrt_pa = np.sqrt(pa)
    sqrt_pb = np.sqrt(pb)
    sqrt_S0 = np.sqrt(S0)
    sqrt_S  = np.sqrt(np.clip(S, pa, pb))

    denom = (sqrt_S0 - sqrt_pa) + S0 * (1/sqrt_S0 - 1/sqrt_pb)
    if denom <= 0:
        return 0.0
    L = 1.0 / denom

    if S <= pa:
        v_pool = L * (sqrt_pb - sqrt_pa)
    elif S >= pb:
        v_pool = L * (1/sqrt_pa - 1/sqrt_pb) * S
    else:
        v_pool = L * (sqrt_S - sqrt_pa) + L * (1/sqrt_S - 1/sqrt_pb) * S

    eth_init  = L * (1/sqrt_S0 - 1/sqrt_pb)
    usdc_init = L * (sqrt_S0 - sqrt_pa)
    v_hold    = eth_init * S + usdc_init

    if v_hold <= 0:
        return 0.0
    return v_pool / v_hold - 1


def compute_il_all_paths(paths, pa, pb, S0):
    final_prices = paths[-1, :]
    return np.array([il_v3(s, pa, pb, S0) for s in final_prices])


def estimate_fee_yield(pa, pb, S0, fee_tier=0.003,
                       pool_tvl=1e8, daily_volume=5e7, T=30/365):
    concentration  = np.sqrt(S0) / (np.sqrt(pb) - np.sqrt(pa))
    daily_fee_rate = fee_tier * daily_volume / pool_tvl
    annual_fee     = daily_fee_rate * 365 * concentration
    return annual_fee * T


def evaluate_one_range(pa, pb, S0, paths, sigma, T, fee_tier=0.003):
    il_arr = compute_il_all_paths(paths, pa, pb, S0)
    fee    = estimate_fee_yield(pa, pb, S0, fee_tier=fee_tier, T=T)
    pnl    = il_arr + fee

    in_range     = np.mean((paths >= pa) & (paths <= pb), axis=1)
    out_of_range = 1 - np.mean(in_range[1:])
    sharpe       = np.mean(pnl) / (np.std(pnl) + 1e-9)

    return {
        "pa":               pa,
        "pb":               pb,
        "width_pct":        (pb - pa) / S0,
        "expected_il":      np.mean(il_arr),
        "fee_yield":        fee,
        "expected_pnl":     np.mean(pnl),
        "pnl_std":          np.std(pnl),
        "sharpe":           sharpe,
        "out_of_range_pct": out_of_range,
        "cvar_5":           np.percentile(pnl, 5),
    }


def optimize_tick_range(S0, paths, sigma, T,
                        widths=None, fee_tier=0.003):
    if widths is None:
        widths = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.00]

    results = []
    for w in widths:
        pa  = S0 * (1 - w)
        pb  = S0 * (1 + w)
        res = evaluate_one_range(pa, pb, S0, paths, sigma, T, fee_tier)
        results.append(res)
        print(f"  +/-{w*100:.0f}%: Sharpe={res['sharpe']:.3f}, "
              f"PnL={res['expected_pnl']*100:.2f}%, "
              f"IL={res['expected_il']*100:.2f}%")

    df = pd.DataFrame(results).sort_values("sharpe", ascending=False)
    return df
