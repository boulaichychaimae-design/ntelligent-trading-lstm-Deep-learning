import json
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="AI Multi-Agent Trading & Blockchain Audit", layout="wide")
st.title("Intelligent Trading Simulation: Deep Learning, Multi-Agents & Blockchain")
st.markdown("**Asset:** Louis Vuitton (`MOH.F`) | **Initial Capital:** $1,000,000.00 | **Model:** PyTorch LSTM | **Architecture:** 4 Autonomous Agents + SHA-256 Audit Ledger")

# ==========================================
# LOAD DATA & BLOCKCHAIN
# ==========================================
@st.cache_data
def load_data():
    sim_df = pd.read_csv("data_prepared/simulation_results.csv")
    preds_df = pd.read_csv("data_prepared/test_predictions.csv")
    test_df = pd.read_csv("data_prepared/test.csv")
    with open("blockchain_audit.json", "r", encoding="utf-8") as f:
        chain = json.load(f)
    return sim_df, preds_df, test_df, chain

sim_df, preds_df, test_df, chain = load_data()

# FIXED - No rescaling, use values exactly as saved
initial_cap = 1000000.0
scale_factor = 1.0

def verify_blockchain(chain_data):
    for i in range(1, len(chain_data)):
        curr, prev = chain_data[i], chain_data[i - 1]
        recalc = hashlib.sha256(json.dumps({
            "index": curr["index"],
            "timestamp": curr["timestamp"],
            "event_data": curr["event_data"],
            "previous_hash": curr["previous_hash"]
        }, sort_keys=True).encode()).hexdigest()
        if curr["hash"] != recalc or curr["previous_hash"] != prev["hash"]:
            return False, i
    return True, -1

# ==========================================
# SECTION 1: KEY FINANCIAL METRICS (KPIs)
# ==========================================
st.header("1. Portfolio Performance Summary")
final_val = sim_df["AI_Portfolio"].iloc[-1]
net_profit = final_val - initial_cap
total_ret = (net_profit / initial_cap) * 100

daily_ret = sim_df["AI_Portfolio"].pct_change().dropna()
sharpe = (daily_ret.mean() / (daily_ret.std() + 1e-10)) * np.sqrt(252)
rolling_max = sim_df["AI_Portfolio"].cummax()
max_dd = (((rolling_max - sim_df["AI_Portfolio"]) / rolling_max).max()) * 100
trades_count = len(sim_df[sim_df["Action"] != "HOLD"])

# 2 rows of 3 columns so large dollar numbers are never truncated
row1_col1, row1_col2, row1_col3 = st.columns(3)
row1_col1.metric("Initial Investment", f"${initial_cap:,.2f}")
row1_col2.metric("Final Portfolio Value", f"${final_val:,.2f}", f"{total_ret:+.2f}%")
row1_col3.metric("Net Profit", f"${net_profit:,.2f}")

row2_col1, row2_col2, row2_col3 = st.columns(3)
row2_col1.metric("Sharpe Ratio", f"{sharpe:.3f}")
row2_col2.metric("Max Drawdown", f"{max_dd:.2f}%")
row2_col3.metric("Executed Trades", f"{trades_count}")

# ==========================================
# SECTION 2: PORTFOLIO & TRADING SIGNALS CHART
# ==========================================
st.header("2. Out-of-Sample Simulation vs. Baselines")
fig = go.Figure()
fig.add_trace(go.Scatter(x=sim_df["Date"], y=sim_df["AI_Portfolio"], name="AI Multi-Agent (LSTM)", line=dict(color="#1f77b4", width=2.5)))
fig.add_trace(go.Scatter(x=sim_df["Date"], y=sim_df["Buy_and_Hold"], name="Baseline: Buy & Hold", line=dict(color="#2ca02c", dash="dash")))
fig.add_trace(go.Scatter(x=sim_df["Date"], y=sim_df["SMA_Baseline"], name="Baseline: SMA (10/30)", line=dict(color="#ff7f0e", dash="dot")))
fig.update_layout(xaxis_title="Date", yaxis_title="Portfolio Value ($)", hovermode="x unified", height=450)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Autonomous Agent Buy / Sell Execution Points")
fig_signals = go.Figure()
fig_signals.add_trace(go.Scatter(x=sim_df["Date"], y=sim_df["Price"], name="LVMH Adj Close ($)", line=dict(color="gray", width=1.5)))

buys = sim_df[sim_df["Action"] == "BUY"]
sells = sim_df[sim_df["Action"].isin(["SELL", "EMERGENCY_SELL"])]

fig_signals.add_trace(go.Scatter(x=buys["Date"], y=buys["Price"], mode="markers", name="BUY Signal", marker=dict(symbol="triangle-up", size=9, color="green")))
fig_signals.add_trace(go.Scatter(x=sells["Date"], y=sells["Price"], mode="markers", name="SELL Signal", marker=dict(symbol="triangle-down", size=9, color="red")))
fig_signals.update_layout(xaxis_title="Date", yaxis_title="Stock Price ($)", height=400)
st.plotly_chart(fig_signals, use_container_width=True)


# ==========================================
# SECTION 2.5: AGENT DECISIONS BREAKDOWN
# ==========================================
st.header("2.5 Agent Decisions Breakdown")

# Clean the Action column to avoid duplicates like " HOLD" vs "HOLD"
sim_df["Action"] = sim_df["Action"].astype(str).str.strip().str.upper()

# Count decisions automatically from your own simulation_results.csv
# No hardcoded numbers - everything is calculated from your data
action_counts = sim_df["Action"].value_counts()

# Display the counts table for verification
st.dataframe(
    action_counts.reset_index().rename(
        columns={"index": "Agent Decision", "Action": "Count"}
    ),
    use_container_width=True
)

# Define colors for each decision type
color_map = {
    "HOLD": "#636EFA",
    "BUY": "#00CC96",
    "EMERGENCY_SELL": "#EF553B",
    "SELL": "#AB63FA"
}

# Use a default color if a new action appears
bar_colors = [color_map.get(action, "#B0B0B0") for action in action_counts.index.tolist()]

# Create the bar chart
fig_decisions = go.Figure()
fig_decisions.add_trace(
    go.Bar(
        x=action_counts.index.tolist(),
        y=action_counts.values.tolist(),
        marker_color=bar_colors,
        text=action_counts.values.tolist(),
        textposition="auto"
    )
)

fig_decisions.update_layout(
    xaxis_title="Agent Decision",
    yaxis_title="Count",
    height=450,
    showlegend=False
)

st.plotly_chart(fig_decisions, use_container_width=True)



# ==========================================
# SECTION 3: PREDICTION ERROR VS. ACTIONS & LIQUIDITY INDEX
# ==========================================
st.header("3. Prediction Error vs. Agent Actions & Liquidity Index")

analysis_df = sim_df.copy()
num_cols = preds_df.select_dtypes(include=[np.number]).columns.tolist()
if len(num_cols) >= 2:
    min_len = min(len(analysis_df), len(preds_df))
    analysis_df = analysis_df.iloc[-min_len:].copy()
    actual_ret = preds_df[num_cols[0]].iloc[-min_len:].values
    pred_ret = preds_df[num_cols[1]].iloc[-min_len:].values
    analysis_df["Abs_Error"] = np.abs(actual_ret - pred_ret)
else:
    analysis_df["Abs_Error"] = analysis_df["Price"].pct_change().abs().fillna(0)

if "Volume" in test_df.columns:
    min_len_vol = min(len(analysis_df), len(test_df))
    vol_series = test_df["Volume"].iloc[-min_len_vol:].values
    price_series = analysis_df["Price"].iloc[-min_len_vol:].values
    ret_series = analysis_df["Price"].pct_change().abs().iloc[-min_len_vol:].fillna(1e-4).values + 1e-4
    dollar_vol = vol_series * price_series
    raw_liq = dollar_vol / ret_series
    liq_min, liq_max = np.percentile(raw_liq, 5), np.percentile(raw_liq, 95)
    analysis_df = analysis_df.iloc[-min_len_vol:].copy()
    analysis_df["Liquidity_Index"] = np.clip(((raw_liq - liq_min) / (liq_max - liq_min + 1e-10)) * 100, 0, 100)
else:
    analysis_df["Liquidity_Index"] = 50.0

col_e1, col_e2, col_e3, col_e4 = st.columns(4)
mae_overall = analysis_df["Abs_Error"].mean()
mae_buy = analysis_df[analysis_df["Action"] == "BUY"]["Abs_Error"].mean()
mae_sell = analysis_df[analysis_df["Action"].isin(["SELL", "EMERGENCY_SELL"])]["Abs_Error"].mean()
avg_liq = analysis_df["Liquidity_Index"].mean()

col_e1.metric("Overall Model MAE", f"{mae_overall:.5f}")
col_e2.metric("MAE on BUY Actions", f"{mae_buy:.5f}" if not np.isnan(mae_buy) else "N/A")
col_e3.metric("MAE on SELL Actions", f"{mae_sell:.5f}" if not np.isnan(mae_sell) else "N/A")
col_e4.metric("Avg. Liquidity Index (0-100)", f"{avg_liq:.1f} / 100")

fig_err_liq = make_subplots(
    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
    subplot_titles=("LSTM Absolute Prediction Error vs. Executed Agent Actions", "Market Liquidity Index (0–100 Scale)")
)

fig_err_liq.add_trace(
    go.Scatter(x=analysis_df["Date"], y=analysis_df["Abs_Error"], name="Prediction Error |y - ŷ|", line=dict(color="#9467bd", width=1.3)),
    row=1, col=1
)

buys_err = analysis_df[analysis_df["Action"] == "BUY"]
sells_err = analysis_df[analysis_df["Action"].isin(["SELL", "EMERGENCY_SELL"])]

fig_err_liq.add_trace(
    go.Scatter(x=buys_err["Date"], y=buys_err["Abs_Error"], mode="markers", name="BUY Action", marker=dict(symbol="triangle-up", size=8, color="green")),
    row=1, col=1
)
fig_err_liq.add_trace(
    go.Scatter(x=sells_err["Date"], y=sells_err["Abs_Error"], mode="markers", name="SELL / Emergency Action", marker=dict(symbol="triangle-down", size=8, color="red")),
    row=1, col=1
)

fig_err_liq.add_trace(
    go.Scatter(x=analysis_df["Date"], y=analysis_df["Liquidity_Index"], name="Liquidity Index", fill="tozeroy", line=dict(color="#17becf", width=1.5)),
    row=2, col=1
)

fig_err_liq.update_yaxes(title_text="Abs. Error", row=1, col=1)
fig_err_liq.update_yaxes(title_text="Liquidity (0-100)", row=2, col=1)
fig_err_liq.update_xaxes(title_text="Date", row=2, col=1)
fig_err_liq.update_layout(height=550, hovermode="x unified")
st.plotly_chart(fig_err_liq, use_container_width=True)

action_summary = analysis_df.groupby("Action").agg(
    Count=("Action", "count"),
    Mean_Prediction_Error=("Abs_Error", "mean"),
    Mean_Liquidity_Index=("Liquidity_Index", "mean"),
    Mean_Asset_Price=("Price", "mean")
).reset_index()
st.dataframe(action_summary, use_container_width=True)

# ==========================================
# SECTION 4: BLOCKCHAIN AUDIT & VERIFICATION
# ==========================================
st.header("4. Verifiable Blockchain Audit Ledger")
is_valid, error_idx = verify_blockchain(chain)

if is_valid:
    st.success(f"Cryptographic Integrity Verified: All {len(chain)} blocks in 'blockchain_audit.json' are valid and untampered.")
else:
    st.error(f"Tampering Detected at Block #{error_idx}!")

blocks_summary = []
for b in chain:
    ev = b["event_data"]
    port_after = ev.get("portfolio_after")
    if isinstance(port_after, (int, float)):
        port_str = f"${port_after * scale_factor:,.2f}"
    else:
        port_str = "-"

    blocks_summary.append({
        "Block #": b["index"],
        "Timestamp": b["timestamp"],
        "Stage": str(ev.get("stage", ev.get("event", "N/A"))),
        "Action / Details": str(ev.get("approved_action", ev.get("model_architecture", ev.get("asset", "-")))),
        "Portfolio After": port_str,
        "Block Hash (SHA-256)": b["hash"][:20] + "..."
    })

st.dataframe(pd.DataFrame(blocks_summary), use_container_width=True)

with st.expander("Inspect Raw JSON Block Data (Professor Audit View)"):
    selected_block = st.number_input("Select Block Index to inspect:", min_value=0, max_value=len(chain)-1, value=len(chain)-1)
    st.json(chain[selected_block])

# ==========================================
# SECTION 5: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
st.header("5. Exploratory Data Analysis (EDA)")
st.image("data_prepared/eda_plots.png", caption="Louis Vuitton (MOH.F) Adjusted Close Price & Daily Logarithmic Returns Distribution", use_container_width=True)
