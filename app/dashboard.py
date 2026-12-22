from pathlib import Path
import json

import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).parent.parent
REPORTS_DIR = BASE_DIR / "reports"
PORTFOLIO_DIR = REPORTS_DIR / "portfolio"

st.set_page_config(
    page_title="Smart Portfolio Decision Support",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp { background: #FAF9F6; }
    h1, h2, h3 { color: #0F4C45; }
    div[data-testid="stMetric"] { background: white; border: 1px solid #E3E0D8; padding: 12px; }
    .pipeline { border: 1px solid #E3E0D8; background: white; padding: 14px; text-align: center; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def read_csv(relative_path):
    path = REPORTS_DIR / relative_path
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def read_json(relative_path):
    path = REPORTS_DIR / relative_path
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def fmt(value, digits=6):
    return f"{value:.{digits}f}" if pd.notna(value) else "not available"


def fmt_pct(value, digits=2):
    return f"{value * 100:.{digits}f}%" if pd.notna(value) else "not available"


st.title("Smart Portfolio Decision Support")

tabs = st.tabs([
    "1. Overview",
    "2. Dataset & Split",
    "3. Feature Engineering",
    "4. Models",
    "5. Ensemble",
    "6. Portfolio Optimization",
    "7. Backtest & Performance",
    "8. Statistical Tests",
    "9. Holdings",
    "10. Market Regimes",
    "11. Conclusion & Limitations",
])

with tabs[0]:
    st.subheader("Project question")
    st.markdown("### Can we predict tomorrow's return and turn it into better portfolio weights?")
    st.markdown('<div class="pipeline">Data → Features → Models → Ensemble → Portfolio → Backtest</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stock universe", "25 US large-cap")
    c2.metric("Data source", "Yahoo Finance")
    c3.metric("Study period", "2015-2024")
    c4.metric("Main strategy", "SLSQP+Ensemble")

with tabs[1]:
    st.subheader("Chronological 70/15/15 split")
    split = pd.DataFrame([
        ["Train", "2015-02-02 to 2022-01-04", 1745, 43625],
        ["Validation", "2022-01-06 to 2023-07-03", 373, 9325],
        ["Test", "2023-07-06 to 2024-12-30", 375, 9375],
    ], columns=["Split", "Date range", "Days", "Rows"])
    st.dataframe(split, hide_index=True, use_container_width=True)
    st.caption("No shuffling. No overlap.")

with tabs[2]:
    st.subheader("Feature engineering")
    groups = pd.DataFrame([
        ["Momentum", 4], ["MACD", 3], ["RSI", 1],
        ["Bollinger", 2], ["Volatility", 2], ["Volume", 2],
    ], columns=["Group", "Count"])
    st.dataframe(groups, hide_index=True, use_container_width=True)
    st.markdown("**14 engineered → 13 correlation-filtered → 10 selected**")
    st.write("Correlation filter removed MACD_Signal.")
    selected = read_json("selected_features.json")
    if selected:
        st.write(", ".join(selected["selected_features"]))
    else:
        st.write("not available")
    for title, relative in [
        ("Feature correlation heatmap", "feature_correlation_heatmap.png"),
        ("XGBoost feature importance", "feature_importance.png"),
    ]:
        path = REPORTS_DIR / relative
        st.subheader(title)
        st.image(str(path)) if path.exists() else st.write("not available")

with tabs[3]:
    st.subheader("Individual model settings and metrics")
    model_files = {
        "XGBoost": "xgb_metrics.csv",
        "LightGBM": "lgbm_metrics.csv",
        "LSTM": "lstm_metrics.csv",
        "GRU": "gru_metrics.csv",
    }
    settings = {
        "XGBoost": "4 trees; depth 5; learning rate 0.05",
        "LightGBM": "6 trees; depth 5; learning rate 0.01",
        "LSTM": "Window 10; hidden 32; dropout 0.3; 1 epoch",
        "GRU": "Window 10; hidden 32; dropout 0.1; 1 epoch",
    }
    rows = []
    for name, filename in model_files.items():
        frame = read_csv(filename)
        if frame is None:
            rows.append([name, settings[name], "not available", "not available", "not available", "not available"])
            continue
        val = frame[frame["split"] == "val"]
        test = frame[frame["split"] == "test"]
        val_rmse = val.iloc[0]["rmse"] if not val.empty else None
        test_rmse = test.iloc[0]["rmse"] if not test.empty else None
        test_ic = test.iloc[0]["ic_mean"] if not test.empty else None
        test_acc = test.iloc[0]["directional_accuracy"] if not test.empty else None
        rows.append([name, settings[name], fmt(val_rmse), fmt(test_rmse), fmt(test_ic), fmt_pct(test_acc)])
    st.dataframe(pd.DataFrame(rows, columns=["Model","Key settings","Val RMSE","Test RMSE","Test IC","Test directional accuracy"]), hide_index=True, use_container_width=True)
    st.info("All models are within about 0.00001 RMSE of the train-mean baseline.")
    c1, c2 = st.columns(2)
    for title, relative, column in [
        ("XGBoost IC rolling", "xgb_ic_rolling.png", c1),
        ("LightGBM IC rolling", "lgbm_ic_rolling.png", c2),
        ("LSTM IC rolling", "lstm_ic_rolling.png", c1),
        ("GRU IC rolling", "gru_ic_rolling.png", c2),
        ("LSTM training curve", "lstm_training_curve.png", c1),
        ("GRU training curve", "gru_training_curve.png", c2),
    ]:
        path = REPORTS_DIR / relative
        with column:
            st.subheader(title)
            st.image(str(path)) if path.exists() else st.write("not available")

with tabs[4]:
    st.subheader("Ensemble")
    weights = read_csv("ensemble_weights.csv")
    if weights is None:
        st.write("not available")
    else:
        weights["SLSQP weight"] = weights["slsqp_weight"].map(fmt_pct)
        weights["Bayesian mean"] = weights["bayesian_mean"].map(fmt_pct)
        weights["90% interval"] = (weights["bayesian_5pct"].map(fmt_pct) + " to " + weights["bayesian_95pct"].map(fmt_pct))
        st.dataframe(weights[["component","SLSQP weight","Bayesian mean","90% interval"]].rename(columns={"component":"Component"}), hide_index=True, use_container_width=True)
    ensemble = read_csv("ensemble_metrics.csv")
    if ensemble is not None:
        row = ensemble[(ensemble["split"] == "test") & (ensemble["model"] == "Ensemble (Bayesian)")]
        if not row.empty:
            c1, c2, c3 = st.columns(3)
            c1.metric("Test RMSE", fmt(row.iloc[0]["rmse"]))
            c2.metric("Test IC", fmt(row.iloc[0]["ic_mean"]))
            c3.metric("Directional accuracy", fmt_pct(row.iloc[0]["directional_accuracy"]))
    for title, relative in [
        ("Ensemble weights", "ensemble_weights.png"),
        ("Ensemble IC rolling", "ensemble_ic_rolling.png"),
    ]:
        path = REPORTS_DIR / relative
        st.subheader(title)
        st.image(str(path)) if path.exists() else st.write("not available")
    st.caption("The Bayesian 90% intervals span 0-100%, so weights are not pinned down.")

with tabs[5]:
    st.subheader("Portfolio optimization")
    st.markdown("**Main: SLSQP, the exact solver for the convex utility.**")
    st.markdown("**Validation check: PSO** with 150 particles / 400 iterations / seeds 42, 7, 123.")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Utility", "return - 5×risk - 0.001×turnover")
    c2.metric("Constraints", "sum = 1")
    c3.metric("Per-stock", "0-20%")
    c4.metric("Covariance", "60-day")
    c5.metric("Rebalance", "weekly / 75 dates")
    st.metric("Transaction cost", "10 bps")
    gap = read_csv("portfolio/pso_vs_slsqp.csv")
    for title, relative in [
        ("PSO convergence", "portfolio/figures/pso_convergence.png"),
        ("PSO versus SLSQP gap", "portfolio/figures/pso_vs_slsqp_gap.png"),
    ]:
        path = REPORTS_DIR / relative
        st.subheader(title)
        st.image(str(path)) if path.exists() else st.write("not available")
    if gap is not None:
        within = ((gap["obj_slsqp_bps"] - gap["obj_pso_bps"]).abs() <= 0.05).sum()
        st.info(f"PSO within 0.05 bps of SLSQP on {within} of {len(gap)} dates.")
    else:
        st.info("PSO within 0.05 bps of SLSQP: not available")

with tabs[6]:
    st.subheader("Net and gross strategy performance")
    net = read_csv("portfolio/metrics_net.csv")
    gross = read_csv("portfolio/metrics_gross.csv")
    if net is None or gross is None:
        st.write("not available")
    else:
        gross_sharpe = gross.set_index(gross.columns[0])["sharpe"]
        order = ["SLSQP+Ensemble","PSO+Ensemble","1/N","MinVar","ClassicalMV","SPY"]
        net_indexed = net.set_index(net.columns[0])
        rows = []
        for strategy in order:
            if strategy not in net_indexed.index:
                continue
            r = net_indexed.loc[strategy]
            rows.append([
                strategy + (" (main)" if strategy == "SLSQP+Ensemble" else " (validation check)" if strategy == "PSO+Ensemble" else ""),
                fmt(r["sharpe"], 3),
                fmt(gross_sharpe[strategy], 3) if strategy in gross_sharpe.index else "not available",
                fmt_pct(r["ann_return"]), fmt_pct(r["ann_vol"]), fmt_pct(r["max_drawdown"]),
                fmt(r["calmar"], 3),
                fmt_pct(r["avg_turnover_per_rebalance"]) if pd.notna(r.get("avg_turnover_per_rebalance")) else "not available",
                "10 bps",
            ])
        st.dataframe(pd.DataFrame(rows, columns=["Strategy","Net Sharpe","Gross Sharpe","Return","Volatility","Max drawdown","Calmar","Turnover/rebalance","Cost"]), hide_index=True, use_container_width=True)
    path = PORTFOLIO_DIR / "cumulative_and_drawdown.png"
    st.subheader("Cumulative return and drawdown")
    st.image(str(path)) if path.exists() else st.write("not available")

with tabs[7]:
    st.subheader("Bootstrap Sharpe-difference tests")
    st.write("B=10,000; seed 42; block lengths 10 and 20.")
    bootstrap = read_csv("portfolio/bootstrap_sharpe_diff.csv")
    if bootstrap is None:
        st.write("not available")
    else:
        display = bootstrap.copy()
        display["Significant"] = ~display["CI_contains_0"].fillna(True)
        display["Significant"] = display["Significant"].map(lambda value: "Yes" if value else "No")
        st.dataframe(display, hide_index=True, use_container_width=True)
    path = PORTFOLIO_DIR / "figures/bootstrap_forest.png"
    st.image(str(path)) if path.exists() else st.write("not available")
    st.info("Only PSO+Ensemble is significant. Objective gap is about 0.03 bps, likely PSO convergence/seed noise, not optimization quality.")

with tabs[8]:
    st.subheader("Holdings")
    stock = read_csv("portfolio/weights_avg_by_stock.csv")
    sector = read_csv("portfolio/weights_avg_by_sector.csv")
    turnover = read_csv("portfolio/turnover.csv")
    if stock is not None:
        indexed = stock.set_index(stock.columns[0])
        if "SLSQP" in indexed.columns:
            ranked = indexed["SLSQP"].sort_values(ascending=False)
            c1, c2 = st.columns(2)
            c1.metric("Top-5 concentration", fmt_pct(ranked.head(5).sum()))
            c2.metric("Top-10 concentration", fmt_pct(ranked.head(10).sum()))
            st.dataframe(ranked.rename("Average weight").map(fmt_pct).to_frame(), use_container_width=True)
    if sector is not None:
        st.subheader("Average weight by sector")
        st.dataframe(sector, hide_index=True, use_container_width=True)
    if turnover is not None:
        c1, c2 = st.columns(2)
        c1.metric("SLSQP+Ensemble turnover/rebalance", fmt_pct(turnover["SLSQP+Ensemble"].mean()))
        c2.metric("1/N turnover/rebalance", fmt_pct(turnover["1/N"].mean()))
    for title, relative in [
        ("Average weights", "portfolio/figures/weights_average.png"),
        ("Weights over time", "portfolio/figures/weights_over_time.png"),
        ("Turnover per rebalance", "portfolio/figures/turnover_per_rebalance.png"),
    ]:
        path = REPORTS_DIR / relative
        st.subheader(title)
        st.image(str(path)) if path.exists() else st.write("not available")

with tabs[9]:
    st.subheader("Market regimes")
    st.markdown("**Volatility:** SPY 20-day volatility versus expanding median.")
    st.markdown("**Trend:** SPY 60-day momentum greater than zero.")
    regime = read_csv("portfolio/regime_analysis.csv")
    if regime is None:
        st.write("not available")
    else:
        st.dataframe(regime, hide_index=True, use_container_width=True)
    path = PORTFOLIO_DIR / "figures/regime_sharpe.png"
    st.image(str(path)) if path.exists() else st.write("not available")

with tabs[10]:
    st.subheader("Conclusion and limitations")
    net = read_csv("portfolio/metrics_net.csv")
    if net is not None:
        indexed = net.set_index(net.columns[0])
        c1, c2, c3 = st.columns(3)
        c1.metric("SLSQP+Ensemble net Sharpe", fmt(indexed.loc["SLSQP+Ensemble","sharpe"], 3) if "SLSQP+Ensemble" in indexed.index else "not available")
        c2.metric("1/N net Sharpe", fmt(indexed.loc["1/N","sharpe"], 3) if "1/N" in indexed.index else "not available")
        c3.metric("Test period", "375 days")
    st.info("SLSQP+Ensemble did not beat equal weight (Sharpe 1.769 vs 2.068). No benchmark comparison is significant. The test period is only 375 days; the small prediction edge (IC about 0.01 to 0.016) is hard to turn into portfolio gains after risk, costs, and regimes.")
