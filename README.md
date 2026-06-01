# 📊 Portfolio Optimiser — Modern Portfolio Theory

A Python implementation of Markowitz Modern Portfolio Theory 
using Monte Carlo simulation to find the optimal asset allocation 
that maximises the Sharpe Ratio.

## 🧠 Theory

Based on **Harry Markowitz's Modern Portfolio Theory (1952)**:
- Every portfolio can be mapped on a Risk/Return graph
- The **Efficient Frontier** represents optimal portfolios
- **Maximum Sharpe Ratio** = best risk-adjusted return

## 🚀 How It Works

1. Downloads real market data via `yfinance`
2. Simulates **5,000 random portfolios** (Monte Carlo)
3. Calculates Return, Volatility and Sharpe Ratio for each
4. Uses **scipy optimisation** to find the true optimal weights
5. Plots the Efficient Frontier with optimal allocation

## 📊 Results

![Efficient Frontier](efficient_frontier.png)

## 🛠️ Tech Stack

- Python 3.x
- pandas, numpy — data & mathematics
- yfinance — real market data
- scipy — portfolio optimisation
- matplotlib — visualisation

## ⚙️ Installation

```bash
git clone https://github.com/[username]/portfolio-optimiser
cd portfolio-optimiser
pip install pandas numpy yfinance scipy matplotlib
python optimiser.py
```

## 🔧 Customisation

```python
TICKERS        = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
NUM_PORTFOLIOS = 5000
START          = "2020-01-01"
END            = "2024-01-01"
```

## 👤 Author
[Artem Lozun] — aspiring quantitative developer# Public
