# Uniswap V3 LP Risk & Yield Simulation

Quantitative research project modelling Impermanent Loss (IL) and fee yield for concentrated liquidity positions in Uniswap V3, using stochastic price simulation calibrated on real Binance market data.

## Motivation

Liquidity Providers (LPs) in Uniswap V3 face a fundamental tradeoff:
- **Narrow tick ranges** → higher fee concentration, but higher out-of-range risk
- **Wide tick ranges** → lower IL exposure, but diluted fee yield

This project quantifies this tradeoff and derives the **optimal tick range** that maximises risk-adjusted returns (Sharpe ratio).

## Methodology

### 1. Data & Parameter Calibration
- Fetched 1,440 hourly ETH/USDT K-line data from Binance REST API
- Calibrated annualised volatility σ = 75.8% and jump intensity λ = 158 jumps/year from log-return series

### 2. Price Simulation
- **GBM** (Geometric Brownian Motion): baseline continuous diffusion model
- **Merton Jump-Diffusion**: extends GBM with Poisson jump process to capture crypto fat-tails
- 10,000 Monte Carlo paths over a 30-day horizon

### 3. Impermanent Loss Model
- Implements exact Uniswap V3 concentrated liquidity IL formula
- Accounts for positions going fully out-of-range (all token0 or all token1)

### 4. Tick Range Optimisation
- Grid search across 7 range widths (±5% to ±100%)
- Objective: maximise Sharpe ratio (E[PnL] / std[PnL])
- Optimal range identified at ±5% with Sharpe = 11.57

## Results

| Range Width | Sharpe | Expected PnL | Expected IL |
|-------------|--------|--------------|-------------|
| ±5%  | **11.57** | 104.04% | 14.07% |
| ±10% | 5.90  | 59.04%  | 14.10% |
| ±20% | 2.63  | 34.21%  | 11.82% |
| ±50% | 0.60  | 5.07%   | -3.62% |
| ±100%| 0.71  | 1.39%   | -1.79% |

![Analysis](output/analysis.png)

## Project Structure

```
lp_risk_yield/
├── main.py            # Full pipeline entry point
├── simulation.py      # GBM, Jump-Diffusion, IL model, optimiser
├── data_pipeline.py   # Binance API fetch + volatility calibration
├── data/              # Cached parquet files (auto-created)
└── output/            # Plots + CSV results (auto-created)
```

## Setup & Usage

```bash
pip install numpy pandas scipy matplotlib requests pyarrow
python main.py
```

## Key Concepts

- Stochastic Processes (GBM, Merton Jump-Diffusion)
- Monte Carlo Simulation (10,000 paths)
- DeFi mechanics (Uniswap V3 AMM, concentrated liquidity, IL)
- Risk metrics (Sharpe ratio, CVaR, IL quantification)
- Financial data engineering (Binance REST API, volatility calibration)
