import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

from data_pipeline import load_data
from simulation import (
    simulate_gbm,
    simulate_jump_diffusion,
    compute_il_all_paths,
    optimize_tick_range,
)

np.random.seed(42)
N_PATHS = 10000
T_DAYS  = 30
T       = T_DAYS / 365
DT      = 1 / 8760
os.makedirs("output", exist_ok=True)

# Step 1: Fetch data and calibrate parameters
print("=" * 50)
print("Step 1: Fetch Data & Calibrate Parameters")
print("=" * 50)

df, params = load_data("ETHUSDT", days_back=60)
S0      = df["close"].iloc[-1]
mu      = params["mu"]
sigma   = params["sigma"]
lam     = params["lam"]
mu_j    = params["mu_j"]
sigma_j = params["sigma_j"]

print(f"\nCurrent ETH price S0 = ${S0:,.2f}")

# Step 2: Simulate price paths
print("\n" + "=" * 50)
print(f"Step 2: Simulate {N_PATHS:,} Monte Carlo Paths")
print("=" * 50)

paths_gbm = simulate_gbm(S0, mu, sigma, T, DT, N_PATHS)
paths_jd  = simulate_jump_diffusion(S0, mu, sigma, lam, mu_j, sigma_j, T, DT, N_PATHS)

for name, paths in [("GBM", paths_gbm), ("Jump-Diffusion", paths_jd)]:
    finals = paths[-1, :]
    print(f"\n{name} Final Price:")
    print(f"  Mean:   ${np.mean(finals):,.0f}")
    print(f"  Median: ${np.median(finals):,.0f}")
    print(f"  5th%:   ${np.percentile(finals, 5):,.0f}")
    print(f"  95th%:  ${np.percentile(finals, 95):,.0f}")

# Step 3: Optimize tick range
print("\n" + "=" * 50)
print("Step 3: Tick Range Grid Search")
print("=" * 50)

results  = optimize_tick_range(S0, paths_jd, sigma, T)
best     = results.iloc[0]
baseline = results.iloc[-1]
improvement = (best["sharpe"] - baseline["sharpe"]) / abs(baseline["sharpe"]) * 100

print(f"\nOptimal range: +/-{best['width_pct']/2*100:.0f}%")
print(f"Range:         [${S0*(1-best['width_pct']/2):,.0f}, ${S0*(1+best['width_pct']/2):,.0f}]")
print(f"Expected PnL:  {best['expected_pnl']*100:.2f}%")
print(f"Sharpe:        {best['sharpe']:.3f}")
print(f"Improvement vs widest range: {improvement:.1f}%")

results.to_csv("output/results.csv", index=False)

# Step 4: Plot
print("\n" + "=" * 50)
print("Step 4: Generate Plots")
print("=" * 50)

fig = plt.figure(figsize=(16, 12))
gs  = gridspec.GridSpec(2, 2, hspace=0.4, wspace=0.35)
t_axis = np.linspace(0, T_DAYS, paths_jd.shape[0])

# Plot 1: Sample price paths
ax1 = fig.add_subplot(gs[0, 0])
sample = np.random.choice(N_PATHS, 150, replace=False)
ax1.plot(t_axis, paths_jd[:, sample], alpha=0.08, color="steelblue", lw=0.4)
ax1.axhline(S0 * (1 - best["width_pct"]/2), color="red",    ls="--", lw=1.5,
            label=f"Optimal tick +/-{best['width_pct']/2*100:.0f}%")
ax1.axhline(S0 * (1 + best["width_pct"]/2), color="red",    ls="--", lw=1.5)
ax1.axhline(S0,                              color="orange", ls="-",  lw=1,
            label=f"S0 = ${S0:,.0f}")
ax1.set_xlabel("Days")
ax1.set_ylabel("ETH/USDT Price ($)")
ax1.set_title("Jump-Diffusion Price Paths (150 samples)")
ax1.legend(fontsize=8)
ax1.grid(alpha=0.2)

# Plot 2: Sharpe vs range width
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(results["width_pct"]*100, results["sharpe"],
         "o-", color="darkgreen", lw=2, ms=8)
ax2.axvline(best["width_pct"]*100, color="red", ls="--", label="Optimal width")
ax2.set_xlabel("Range Width (% of S0)")
ax2.set_ylabel("Sharpe Ratio")
ax2.set_title("Sharpe Ratio vs Tick Range Width")
ax2.legend()
ax2.grid(alpha=0.3)

# Plot 3: IL distribution
wide_pa = S0 * 0.5
wide_pb = S0 * 1.5
il_best = compute_il_all_paths(paths_jd,
                                S0*(1-best["width_pct"]/2),
                                S0*(1+best["width_pct"]/2), S0)
il_wide = compute_il_all_paths(paths_jd, wide_pa, wide_pb, S0)

ax3 = fig.add_subplot(gs[1, 0])
ax3.hist(il_best*100, bins=80, alpha=0.6, color="steelblue",
         label=f"Optimal +/-{best['width_pct']/2*100:.0f}%", density=True)
ax3.hist(il_wide*100, bins=80, alpha=0.6, color="salmon",
         label="Wide +/-50%", density=True)
ax3.axvline(np.mean(il_best)*100, color="blue", ls="--", lw=1.5)
ax3.axvline(np.mean(il_wide)*100, color="red",  ls="--", lw=1.5)
ax3.set_xlabel("Impermanent Loss (%)")
ax3.set_ylabel("Density")
ax3.set_title("IL Distribution: Optimal vs Wide Range")
ax3.legend()
ax3.grid(alpha=0.3)

# Plot 4: Fee yield vs IL decomposition
ax4 = fig.add_subplot(gs[1, 1])
w = results["width_pct"] * 100
ax4.bar(w, results["fee_yield"]*100,   label="Fee Yield",
        color="green", alpha=0.7, width=3)
ax4.bar(w, results["expected_il"]*100, label="Expected IL (loss)",
        color="red",   alpha=0.7, width=3,
        bottom=results["fee_yield"]*100)
ax4.axhline(0, color="black", lw=0.8)
ax4.set_xlabel("Range Width (%)")
ax4.set_ylabel("Return (%)")
ax4.set_title("Fee Yield vs Impermanent Loss")
ax4.legend()
ax4.grid(alpha=0.3, axis="y")

plt.suptitle("Uniswap V3 LP Risk & Yield Analysis - ETH/USDT",
             fontsize=14, fontweight="bold")
fig.savefig("output/analysis.png", dpi=150, bbox_inches="tight")
plt.close()

print("  -> Saved: output/analysis.png")
print("  -> Saved: output/results.csv")
print("\nDone!")
