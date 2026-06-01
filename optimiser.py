import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# ============================================
# PORTFOLIO OPTIMISER — Modern Portfolio Theory
# ============================================

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
START   = "2020-01-01"
END     = "2024-01-01"
NUM_PORTFOLIOS = 5000

def fetch_data(tickers, start, end):
    """Download adjusted closing prices"""
    print("Fetching market data...")
    df = yf.download(tickers, start=start, end=end)['Close']
    df.columns = tickers
    return df

def calculate_returns(df):
    """Calculate daily log returns"""
    returns = np.log(df / df.shift(1)).dropna()
    return returns

def simulate_portfolios(returns, num_portfolios):
    """Monte Carlo simulation of random portfolios"""
    n = len(returns.columns)
    results = []

    print(f"Simulating {num_portfolios} portfolios...")
    for _ in range(num_portfolios):
        # Random weights
        weights = np.random.random(n)
        weights /= weights.sum()

        # Annualised return and volatility
        port_return = np.sum(returns.mean() * weights) * 252
        port_vol    = np.sqrt(
            weights.T @ (returns.cov() * 252) @ weights
        )
        sharpe = port_return / port_vol

        results.append({
            "return":     port_return,
            "volatility": port_vol,
            "sharpe":     sharpe,
            "weights":    weights
        })

    return pd.DataFrame(results)

def find_optimal_portfolio(returns):
    """Find Maximum Sharpe Ratio portfolio"""
    n = len(returns.columns)
    
    def neg_sharpe(weights):
        port_return = np.sum(returns.mean() * weights) * 252
        port_vol    = np.sqrt(
            weights.T @ (returns.cov() * 252) @ weights
        )
        return -port_return / port_vol

    constraints = {"type": "eq", "fun": lambda x: np.sum(x) - 1}
    bounds      = tuple((0, 1) for _ in range(n))
    init_guess  = [1 / n] * n

    result = minimize(
        neg_sharpe, init_guess,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )
    return result.x

def plot_efficient_frontier(df_portfolios, optimal_weights, returns, tickers):
    """Plot the Efficient Frontier"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Plot 1: Efficient Frontier
    scatter = ax1.scatter(
        df_portfolios["volatility"],
        df_portfolios["return"],
        c=df_portfolios["sharpe"],
        cmap="viridis", alpha=0.5, s=10
    )
    plt.colorbar(scatter, ax=ax1, label="Sharpe Ratio")

    # Mark optimal portfolio
    opt_return = np.sum(returns.mean() * optimal_weights) * 252
    opt_vol    = np.sqrt(
        optimal_weights.T @ (returns.cov() * 252) @ optimal_weights
    )
    ax1.scatter(opt_vol, opt_return,
                color="red", s=200, zorder=5,
                label=f"Optimal (Sharpe: {opt_return/opt_vol:.2f})")
    ax1.set_xlabel("Annual Volatility (Risk)")
    ax1.set_ylabel("Annual Return")
    ax1.set_title("Efficient Frontier — 5000 Portfolios")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Optimal Weights Pie Chart
    ax2.pie(optimal_weights, labels=tickers,
            autopct="%1.1f%%", startangle=140,
            colors=plt.cm.Set3.colors[:len(tickers)])
    ax2.set_title("Optimal Portfolio Allocation")

    plt.tight_layout()
    plt.savefig("efficient_frontier.png", dpi=150)
    plt.show()
    print("Chart saved as efficient_frontier.png")

def print_results(optimal_weights, returns, tickers):
    """Print performance summary"""
    opt_return = np.sum(returns.mean() * optimal_weights) * 252
    opt_vol    = np.sqrt(
        optimal_weights.T @ (returns.cov() * 252) @ optimal_weights
    )
    sharpe = opt_return / opt_vol

    print("\n========== OPTIMAL PORTFOLIO ==========")
    for ticker, w in zip(tickers, optimal_weights):
        print(f"  {ticker:6s}: {w:.1%}")
    print(f"\nExpected Annual Return : {opt_return:.2%}")
    print(f"Annual Volatility      : {opt_vol:.2%}")
    print(f"Sharpe Ratio           : {sharpe:.2f}")
    print("========================================\n")

# ============================================
# RUN
# ============================================
if __name__ == "__main__":
    df      = fetch_data(TICKERS, START, END)
    returns = calculate_returns(df)

    df_portfolios    = simulate_portfolios(returns, NUM_PORTFOLIOS)
    optimal_weights  = find_optimal_portfolio(returns)

    print_results(optimal_weights, returns, TICKERS)
    plot_efficient_frontier(df_portfolios, optimal_weights, returns, TICKERS)