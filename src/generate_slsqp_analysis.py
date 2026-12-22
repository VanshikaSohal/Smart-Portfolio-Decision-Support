"""Generate all SLSQP-focused analysis outputs (B=10,000, seed 42).
Main strategy: SLSQP+Ensemble. PSO+Ensemble is a validation check."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parent.parent / "reports" / "portfolio"
FIG = OUT / "figures"
ANN = 252
FOCUS = "SLSQP+Ensemble"
BENCH = ["1/N", "MinVar", "ClassicalMV", "SPY", "PSO+Ensemble"]
B = 10000
BLOCKS = (10, 20)
SEED = 42

SECTOR = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "GOOGL": "Communication", "META": "Communication", "VZ": "Communication",
    "AMZN": "Cons. Discretionary", "HD": "Cons. Discretionary",
    "KO": "Cons. Staples", "PG": "Cons. Staples", "WMT": "Cons. Staples",
    "BAC": "Financials", "JPM": "Financials", "V": "Financials",
    "JNJ": "Health Care", "MRK": "Health Care", "PFE": "Health Care", "UNH": "Health Care",
    "CAT": "Industrials", "HON": "Industrials",
    "CVX": "Energy", "XOM": "Energy",
    "LIN": "Materials", "NEE": "Utilities", "AMT": "Real Estate",
}
SECTORS = ["Technology", "Communication", "Cons. Discretionary", "Cons. Staples", "Financials",
           "Health Care", "Industrials", "Energy", "Materials", "Utilities", "Real Estate"]
SCOL = dict(zip(SECTORS, list(plt.cm.tab10.colors) + [(0.3, 0.3, 0.3)]))
ORDER = [t for sec in SECTORS for t in sorted(k for k, v in SECTOR.items() if v == sec)]
STRAT_COL = {"1/N": "#7f7f7f", "MinVar": "#2ca02c", "ClassicalMV": "#ff7f0e",
             "PSO+Ensemble": "#d62728", "SLSQP+Ensemble": "#1f77b4", "SPY": "#9467bd"}


def sharpe_rows(R):
    """Annualised Sharpe of every row of a (resamples x days) array."""
    return R.mean(axis=1) / R.std(axis=1, ddof=1) * np.sqrt(ANN)


def block_indices(T, L, B, rng):
    """Circular block bootstrap."""
    nb = int(np.ceil(T / L))
    starts = rng.integers(0, T, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]) % T
    return idx.reshape(B, nb * L)[:, :T]


def bootstrap_diff(a, b, L, B=B, seed=SEED):
    """Paired bootstrap for Sharpe difference."""
    rng = np.random.default_rng(seed)
    a, b = a.values, b.values
    idx = block_indices(len(a), L, B, rng)
    d_obs = sharpe_rows(a[None, :])[0] - sharpe_rows(b[None, :])[0]
    d_boot = sharpe_rows(a[idx]) - sharpe_rows(b[idx])
    lo, hi = np.percentile(d_boot, [2.5, 97.5])
    p = float(np.mean(np.abs(d_boot - d_obs) >= abs(d_obs)))
    return d_obs, lo, hi, p


def regimes(spy_series, dates):
    """Regime labels using SPY 20-day vol and 60-day momentum."""
    spy_series = spy_series.copy()
    spy_series.index = pd.to_datetime(spy_series.index).tz_localize(None).normalize()
    dates = pd.to_datetime(dates).tz_localize(None).normalize()

    ret = spy_series.pct_change()
    vol20 = ret.rolling(20).std()
    med = vol20.expanding(min_periods=252).median()
    mom60 = spy_series / spy_series.shift(60) - 1

    lab = pd.DataFrame({
        "vol": np.where(vol20 > med, "high_vol", "low_vol"),
        "trend": np.where(mom60 > 0, "up", "down"),
    }, index=spy_series.index)

    out = (lab.reindex(dates), vol20.reindex(dates),
           med.reindex(dates), mom60.reindex(dates))

    # sanity check: koi NaN nahi hona chahiye
    n_nan = out[1].isna().sum() + out[2].isna().sum() + out[3].isna().sum()
    if n_nan > 0:
        raise ValueError(
            f"{n_nan} NaN values in regime inputs. SPY history must start at least "
            f"252 days before the test period (needed for the expanding median)."
        )
    return out


def perf(r):
    """Performance metrics for a return series."""
    r = r.astype(float)
    sd = r.std(ddof=1)
    return {"days": len(r), "ann_return": r.mean() * ANN, "ann_vol": sd * np.sqrt(ANN),
            "sharpe": r.mean() / sd * np.sqrt(ANN) if sd > 0 else np.nan}


def drawdown_series(r):
    wealth = (1 + r).cumprod()
    return wealth / wealth.cummax() - 1


if __name__ == "__main__":
    print("=== SLSQP-Focused Analysis (B=10,000) ===\n")
    
    # Load data
    net = pd.read_csv(OUT / "daily_returns_net.csv", index_col=0, parse_dates=True)
    gross = pd.read_csv(OUT / "daily_returns_gross.csv", index_col=0, parse_dates=True)
    W = pd.read_csv(OUT / "weights.csv", parse_dates=["date"])
    turn = pd.read_csv(OUT / "turnover.csv", index_col=0, parse_dates=True)
    prices = pd.read_csv(OUT.parent.parent / "data" / "raw" / "stock_data.csv",
                     header=[0, 1], index_col=0)
    prices.index = pd.to_datetime(prices.index, errors="coerce")
    prices = prices[prices.index.notna()]          
    spy = prices.xs("Close", axis=1, level=0)["SPY"].astype(float)
    print(spy.index[:2], spy.index[-2:], len(spy))
    print(spy.isna().sum())
    
    # ============ TASK 1: Bootstrap ============
    print(f"Task 1: Bootstrap ({FOCUS} vs benchmarks, B={B:,})\n")
    rows = []
    for L in BLOCKS:
        for bnch in BENCH:
            d, lo, hi, p = bootstrap_diff(net[FOCUS], net[bnch], L)
            rows.append({"block_days": L, "vs": bnch, "sharpe_diff": d,
                         "CI95_low": lo, "CI95_high": hi, "p_value": p,
                         "CI_contains_0": lo <= 0 <= hi})
    boot = pd.DataFrame(rows)
    boot.to_csv(OUT / "bootstrap_sharpe_diff.csv", index=False)
    print(boot.to_string(index=False))
    print(f"\nSaved: bootstrap_sharpe_diff.csv")
    
    # Bootstrap forest plot
    fig, ax = plt.subplots(figsize=(9, 5))
    benches = list(dict.fromkeys(boot.vs))
    for k, L in enumerate(sorted(boot.block_days.unique())):
        b = boot[boot.block_days == L].set_index("vs").loc[benches]
        ypos = np.arange(len(benches)) + (k - 0.5) * 0.3
        ax.errorbar(b.sharpe_diff, ypos, xerr=[b.sharpe_diff - b.CI95_low, b.CI95_high - b.sharpe_diff],
                    fmt="o", capsize=3, label=f"{L}-day blocks")
    ax.axvline(0, color="k", ls="--", lw=0.8)
    ax.set_yticks(range(len(benches)))
    ax.set_yticklabels(benches)
    ax.invert_yaxis()
    ax.set_xlabel("Sharpe difference: SLSQP + ensemble minus benchmark (95% bootstrap interval)")
    ax.set_title("Bootstrap confidence intervals (B=10,000, intervals crossing 0 are not significant)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "bootstrap_forest.png", dpi=140)
    plt.close(fig)
    print("Saved: figures/bootstrap_forest.png")
    
    # ============ TASK 2: Regime Analysis ============
    print(f"\n\nTask 2: Regime Analysis\n")
    lab, vol20, med, mom60 = regimes(spy, net.index)
    
    print("Regime Definitions")
    print(f"Volatility split: SPY 20-day rolling vol vs expanding median")
    print(f"  First test date median: {med.iloc[0]:.6f}")
    print(f"  Last test date median: {med.iloc[-1]:.6f}")
    print(f"  Test period vol20 range: [{vol20.min():.6f}, {vol20.max():.6f}]")
    print(f"\nTrend split: SPY 60-day momentum (> 0 = up, <= 0 = down)")
    print(f"  Test period mom60 range: [{mom60.min():.6f}, {mom60.max():.6f}]")
    
    print(f"\nDays per Regime ")
    for kind in ("vol", "trend"):
        print(f"\n{kind.upper()}:")
        for reg in sorted(lab[kind].unique()):
            n = (lab[kind] == reg).sum()
            print(f"  {reg}: {n} days ({100*n/len(net):.1f}%)")
    
    out = []
    for kind in ("vol", "trend"):
        for reg in sorted(lab[kind].unique()):
            mask = lab[kind] == reg
            for s in net.columns:
                out.append({"split": kind, "regime": reg, "strategy": s, **perf(net.loc[mask, s])})
    reg_tbl = pd.DataFrame(out)
    reg_tbl.to_csv(OUT / "regime_analysis.csv", index=False)
    print(f"\nSaved: regime_analysis.csv")
    
    # Regime Sharpe bars
    fig, ax = plt.subplots(figsize=(12, 5))
    keys = [("vol", "high_vol"), ("vol", "low_vol"), ("trend", "up"), ("trend", "down")]
    strat_list = ["SLSQP+Ensemble", "PSO+Ensemble", "1/N", "MinVar", "ClassicalMV", "SPY"]
    labels = []
    for k, s in enumerate(strat_list):
        vals = []
        for sp, rg in keys:
            row = reg_tbl[(reg_tbl.split == sp) & (reg_tbl.regime == rg) & (reg_tbl.strategy == s)].iloc[0]
            vals.append(row.sharpe)
        ax.bar(np.arange(4) + (k - 2.5) * 0.13, vals, 0.13, label=s, color=STRAT_COL.get(s, "#777"))
    for sp, rg in keys:
        d = int(reg_tbl[(reg_tbl.split == sp) & (reg_tbl.regime == rg)].days.iloc[0])
        labels.append(f"{rg}\n({d} days)")
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("Sharpe ratio (net)")
    ax.set_title("Regime-wise Sharpe ratio: SLSQP+Ensemble highlighted (regimes with few days are noisy)")
    ax.legend(ncol=6, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "regime_sharpe.png", dpi=140)
    plt.close(fig)
    print("Saved: figures/regime_sharpe.png")
    
    # ============ TASK 3: Holdings Analysis ============
    print(f"\n\nTask 3: Holdings Analysis (SLSQP+Ensemble)\n")
    
    # Average weight by stock
    names = {"SLSQP+Ensemble": "SLSQP", "PSO+Ensemble": "PSO", "MinVar": "MinVar", "1/N": "1/N"}
    avg_stock, freq, avg_sec = {}, {}, {}
    sec_arr = np.array([SECTOR[t] for t in ORDER])
    
    for s, label in names.items():
        w = W[W.strategy == s].set_index("date")[ORDER]
        avg_stock[label] = w.mean()
        freq[label] = (w > 0.01).mean() * 100
        avg_sec[label] = w.T.groupby(sec_arr).sum().T.mean().reindex(SECTORS)
    
    avg_stock = pd.DataFrame(avg_stock)
    freq = pd.DataFrame(freq)
    avg_sec = pd.DataFrame(avg_sec)
    
    avg_stock.to_csv(OUT / "weights_avg_by_stock.csv")
    freq.to_csv(OUT / "weights_freq_above_1pct.csv")
    avg_sec.to_csv(OUT / "weights_avg_by_sector.csv")
    
    print("Average weight by stock (top 10 for SLSQP):")
    top10 = avg_stock["SLSQP"].sort_values(ascending=False).head(10)
    for i, (stock, wgt) in enumerate(top10.items(), 1):
        print(f"  {i:2d}. {stock:6s}: {wgt*100:5.2f}%")
    
    print(f"\nTop-5 concentration: {top10.head(5).sum()*100:.2f}%")
    print(f"Top-10 concentration: {top10.sum()*100:.2f}%")
    
    print("\nAverage weight by sector (SLSQP):")
    for sec in SECTORS:
        wgt = avg_sec.loc[sec, "SLSQP"]
        if wgt > 0.001:
            print(f"  {sec:20s}: {wgt*100:5.2f}%")
    
    print(f"\nAverage turnover per rebalance:")
    print(f"  SLSQP+Ensemble: {turn['SLSQP+Ensemble'].mean():.4f}")
    print(f"  1/N:            {turn['1/N'].mean():.4f}")
    
    print(f"\nSaved: weights_avg_by_stock.csv, weights_avg_by_sector.csv")
    
    # Holdings figure (SLSQP first)
    fig, ax = plt.subplots(2, 1, figsize=(13, 9))
    x = np.arange(len(ORDER))
    for k, label in enumerate(["SLSQP", "PSO", "MinVar", "1/N"]):
        ax[0].bar(x + (k - 1.5) * 0.2, avg_stock[label] * 100, 0.2, label=label)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(ORDER, rotation=90, fontsize=8)
    ax[0].set_ylabel("average weight (%)")
    ax[0].set_title("Average weight by stock: SLSQP+Ensemble highlighted (stocks grouped by sector)")
    ax[0].legend(ncol=4)
    
    xs = np.arange(len(SECTORS))
    for k, label in enumerate(["SLSQP", "PSO", "MinVar", "1/N"]):
        ax[1].bar(xs + (k - 1.5) * 0.2, avg_sec[label] * 100, 0.2, label=label)
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels(SECTORS, rotation=30, ha="right", fontsize=8)
    ax[1].set_ylabel("average weight (%)")
    ax[1].set_title("Average weight by sector: SLSQP+Ensemble highlighted")
    fig.tight_layout()
    fig.savefig(FIG / "weights_average.png", dpi=140)
    plt.close(fig)
    print("Saved: figures/weights_average.png")
    
    # ============ TASK 4: Cumulative Returns & Drawdown ============
    print(f"\n\nTask 4: Cumulative Returns & Drawdown\n")
    
    fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    # Plot SLSQP with thicker line and first in legend
    order = ["SLSQP+Ensemble", "PSO+Ensemble", "1/N", "MinVar", "ClassicalMV", "SPY"]
    for c in order:
        lw = 2.0 if c == "SLSQP+Ensemble" else 1.2
        alpha = 1.0 if c == "SLSQP+Ensemble" else 0.8
        ax[0].plot((1 + net[c]).cumprod(), label=c, color=STRAT_COL[c], lw=lw, alpha=alpha)
        ax[1].plot(drawdown_series(net[c]), label=c, color=STRAT_COL[c], lw=lw, alpha=alpha)
    ax[0].set_title("Cumulative growth of $1 (net of costs) - SLSQP+Ensemble highlighted")
    ax[1].set_title("Drawdown")
    ax[0].legend(ncol=3, fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "cumulative_and_drawdown.png", dpi=130)
    plt.close(fig)
    print("Saved: cumulative_and_drawdown.png")
    
    # ============ TASK 5: Turnover Figure ============
    print(f"\n\nTask 5: Turnover Figure\n")
    
    fig, ax = plt.subplots(figsize=(11, 4.5))
    # SLSQP first with thicker line
    for s in ["SLSQP+Ensemble", "PSO+Ensemble", "1/N", "MinVar", "ClassicalMV"]:
        lw = 2.0 if s == "SLSQP+Ensemble" else 1.2
        ax.plot(turn.index[1:], turn[s].iloc[1:], label=s, color=STRAT_COL[s], lw=lw)
    ax.set_ylabel("turnover (sum of |weight changes|)")
    ax.set_title("Turnover per rebalance: SLSQP+Ensemble highlighted (first purchase excluded)")
    ax.legend(ncol=5, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "turnover_per_rebalance.png", dpi=140)
    plt.close(fig)
    print("Saved: figures/turnover_per_rebalance.png")
    
    # ============ TASK 6: Performance Table ============
    print(f"\n\nTask 6: Performance Metrics Table\n")
    
    # Read existing metrics
    m_net = pd.read_csv(OUT / "metrics_net.csv", index_col=0)
    m_gross = pd.read_csv(OUT / "metrics_gross.csv", index_col=0)
    
    # Reorder with SLSQP first
    order_metrics = ["SLSQP+Ensemble", "PSO+Ensemble", "1/N", "MinVar", "ClassicalMV", "SPY"]
    m_net_ordered = m_net.loc[order_metrics]
    # Note: metrics_net.csv already has all strategies, no need to save a separate ordered version
    
    print("=== Slide 16: Net and Gross Sharpe Ratios ===")
    print("\nStrategy          | Net Sharpe | Gross Sharpe")
    print("------------------|------------|-------------")
    for s in order_metrics:
        print(f"{s:18s}| {m_net.loc[s, 'sharpe']:10.3f} | {m_gross.loc[s, 'sharpe']:11.3f}")
    
    print("\n\n=== Full Performance Table (Net of Costs) ===")
    print(m_net_ordered[["ann_return", "ann_vol", "sharpe", "max_drawdown", "calmar", 
                         "avg_turnover_per_rebalance", "total_cost_paid"]].to_string())
    
    print("\n\n=== ANALYSIS COMPLETE ===")
    print(f"\nAll outputs saved. Main strategy: SLSQP+Ensemble (B={B:,}, seed {SEED}, blocks {BLOCKS}).")
