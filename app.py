import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from data import get_stock_data
from monte_carlo import simulate_price_paths, get_price_statistics, time_to_target

# -------------------- Page Config --------------------
st.set_page_config(
    page_title="Monte Carlo Stock Simulator",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---- CSS: EXACT MATCH TO st.metric ----
st.markdown("""
<style>
.metric-clone-value {
    font-size: 2.25rem;
    font-weight: 600;
    line-height: 1.1;
}
.metric-clone-label {
    font-size: 0.875rem;
    color: #6b7280;
}
.metric-clone-delta {
    font-size: 0.95rem;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<h1 style="text-align:center; color:#1f4fd8; font-weight:600;">
Monte Carlo Stock Price Simulator
</h1>
<p style="text-align:center; color:#4b5563; font-size:16px;">
Probabilistic price forecasting using historical log returns
</p>
""", unsafe_allow_html=True)

st.markdown("---")

# -------------------- Sidebar --------------------
st.sidebar.markdown("""
<h2 style="color:#1f4fd8; font-weight:600;">
Simulation Controls
</h2>
""", unsafe_allow_html=True)

ticker = st.sidebar.text_input("Stock Ticker", "AAPL").upper()
lookback_days = st.sidebar.slider("Lookback Window (Days)", 30, 252, 60)
future_days = st.sidebar.slider("Forecast Horizon (Days)", 5, 180, 30)
sims = st.sidebar.slider("Monte Carlo Simulations", 1000, 20000, 5000, step=1000)
shock_multiplier = st.sidebar.slider("Volatility Shock", 1.0, 5.0, 1.0, step=0.1)
target_price = st.sidebar.number_input(
    "Target Price (Optional)", min_value=0.0, step=0.01
)
st.sidebar.caption("Model assumes log-normal price dynamics (GBM)")

# -------------------- Data --------------------
try:
    current_price, returns = get_stock_data(ticker, lookback_days)
    current_price = float(current_price)
    mu = float(returns.mean())
    sigma = float(returns.std())
except Exception as e:
    st.error(f"Data error: {e}")
    st.stop()

# -------------------- Adjustable Inputs / Scenario Testing --------------------
st.sidebar.markdown("<hr>", unsafe_allow_html=True)
st.sidebar.markdown("""
<h3 style="color:#1f4fd8; font-weight:600;">Scenario Testing & Custom Assumptions</h3>
""", unsafe_allow_html=True)

# Custom expected return
custom_mu_option = st.sidebar.checkbox("Set Custom Expected Return (μ)?", value=False)
if custom_mu_option:
    custom_mu = st.sidebar.number_input(
        "Custom Expected Daily Return (%)",
        min_value=-5.0,
        max_value=5.0,
        value=mu*100,
        step=0.01
    ) / 100
else:
    custom_mu = mu

# Custom volatility
custom_sigma_option = st.sidebar.checkbox("Set Custom Volatility (σ)?", value=False)
if custom_sigma_option:
    custom_sigma = st.sidebar.number_input(
        "Custom Daily Volatility (%)",
        min_value=0.0,
        max_value=10.0,
        value=sigma*100,
        step=0.01
    ) / 100
else:
    custom_sigma = sigma * shock_multiplier

# Optional sudden shock
shock_event = st.sidebar.checkbox("Include Sudden Shock Event?")
if shock_event:
    shock_size = st.sidebar.slider("Shock Size (%)", -50.0, 50.0, 0.0, step=0.1)
    shock_day = st.sidebar.slider("Shock Day (1 to Forecast Horizon)", 1, future_days, future_days//2)
else:
    shock_size = 0.0
    shock_day = None

# -------------------- Monte Carlo --------------------
paths = simulate_price_paths(
    current_price,
    custom_mu,
    custom_sigma,
    future_days,
    sims,
    shock_size=shock_size,
    shock_day=shock_day
)

stats = get_price_statistics(paths)
mean_price = stats["mean"]
median_price = stats["median"]
p5 = stats["p5"]
p95 = stats["p95"]

# -------------------- Arrow Logic --------------------
def arrow_indicator(expected, current):
    delta = expected - current
    if delta > 0:
        return "▲", "#16a34a", delta
    elif delta < 0:
        return "▼", "#dc2626", delta
    else:
        return "→", "#6b7280", 0.0

mean_arrow, mean_color, mean_delta = arrow_indicator(mean_price, current_price)
median_arrow, median_color, median_delta = arrow_indicator(median_price, current_price)

# -------------------- Main Metrics (tight layout) --------------------
c1, c2, c3, c4, c5, spacer = st.columns([1,1.1,1.2,1.3,1.4,0.1])

c1.metric("Current Price", f"${current_price:.2f}")

c2.markdown(f"""
<div style="text-align:center;">
  <div class="metric-clone-label">Expected Mean Price</div>
  <div class="metric-clone-value">${mean_price:.2f}</div>
  <div class="metric-clone-delta" style="color:{mean_color};">
    {mean_arrow} ${abs(mean_delta):.2f}
  </div>
</div>
""", unsafe_allow_html=True)

c3.markdown(f"""
<div style="text-align:center;">
  <div class="metric-clone-label">Expected Median Price</div>
  <div class="metric-clone-value">${median_price:.2f}</div>
  <div class="metric-clone-delta" style="color:{median_color};">
    {median_arrow} ${abs(median_delta):.2f}
  </div>
</div>
""", unsafe_allow_html=True)

c4.metric("5th Percentile", f"${p5:.2f}")
c5.metric("95th Percentile", f"${p95:.2f}")

# -------------------- Expected Return & Sharpe Ratio (tight) --------------------
final_prices = paths[-1]
sim_returns = (final_prices - current_price) / current_price
expected_return = sim_returns.mean() * 100
risk_free_rate = 0.0
sharpe_ratio = ((sim_returns.mean() - risk_free_rate) / sim_returns.std() if sim_returns.std() != 0 else 0)

st.markdown("<h3 style='text-align:center; color:#1f4fd8;'>Risk & Return Metrics</h3>", unsafe_allow_html=True)
c6, c7, spacer2 = st.columns([1,6,0.2])  # Tighter layout
c6.metric("Expected Return", f"{expected_return:.2f}%")
c7.metric("Sharpe Ratio", f"{sharpe_ratio:.2f}")

# -------------------- Monte Carlo Paths --------------------
st.subheader("Monte Carlo Price Paths")
median_path = np.median(paths, axis=1)
p5_path = np.percentile(paths, 5, axis=1)
p95_path = np.percentile(paths, 95, axis=1)
trend_up = median_price >= current_price

upper = "rgba(22,163,52,0.30)" if trend_up else "rgba(220,38,38,0.30)"
lower = "rgba(22,163,52,0.15)" if trend_up else "rgba(220,38,38,0.15)"

fig_paths = go.Figure()
fig_paths.add_trace(go.Scatter(y=median_path, mode="lines", name="Median Path", line=dict(color="#1f4fd8", width=3)))
fig_paths.add_trace(go.Scatter(y=p95_path, mode="lines", line=dict(color=upper), showlegend=False))
fig_paths.add_trace(go.Scatter(y=p5_path, mode="lines", fill="tonexty", fillcolor=lower, line=dict(color=upper), showlegend=False))
fig_paths.add_hline(y=current_price, line_dash="dash", line_color="#6b7280", annotation_text="Current Price")
fig_paths.update_layout(height=460, xaxis_title="Days", yaxis_title="Price ($)", template="plotly_white", font=dict(size=13))
st.plotly_chart(fig_paths, use_container_width=True)

# -------------------- Distribution --------------------
st.subheader("Distribution of Simulated Final Prices")
fig_hist = go.Figure()
fig_hist.add_trace(go.Histogram(x=paths[-1], nbinsx=60, marker_color="#1f4fd8", opacity=0.85))
fig_hist.add_vline(x=median_price, line_width=3, line_color="black", annotation_text="Median")
fig_hist.add_vline(x=p5, line_dash="dash", line_color="#dc2626", annotation_text="5th Percentile")
fig_hist.add_vline(x=p95, line_dash="dash", line_color="#dc2626", annotation_text="95th Percentile")
fig_hist.update_layout(height=650, xaxis_title="Price ($)", yaxis_title="Frequency", template="plotly_white", font=dict(size=13))
st.plotly_chart(fig_hist, use_container_width=True)
