"""
dashboard/app.py — Food Delivery Monte Carlo Simulator
Interactive Streamlit dashboard for the Capstone project.

Run from the food_delivery_simulation/ directory:
    streamlit run dashboard/app.py
"""

import os
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from scipy.stats import gaussian_kde

# ── Path setup ────────────────────────────────────────────────────────────────
APP_DIR  = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(APP_DIR)
OUT_DIR  = os.path.join(BASE_DIR, 'outputs')

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Food Delivery Simulator | Capstone",
    page_icon="🛵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Space+Grotesk:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', 'Space Grotesk', sans-serif;
}

/* ── Background ── */
.stApp {
    background: radial-gradient(ellipse at 20% 50%, rgba(16,42,72,0.95) 0%, #080E18 60%),
                radial-gradient(ellipse at 80% 20%, rgba(20,80,60,0.3) 0%, transparent 50%);
    color: #E2EAF4;
    min-height: 100vh;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A1628 0%, #0D1F38 100%);
    border-right: 1px solid rgba(29,200,140,0.15);
    box-shadow: 4px 0 30px rgba(0,0,0,0.5);
}
section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] label { color: #8FAFC8 !important; }
section[data-testid="stSidebar"] h2 {
    color: #1DC88A !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

/* ── Metric cards — glassmorphism ── */
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, rgba(29,200,138,0.08) 0%, rgba(0,150,255,0.04) 100%);
    border: 1px solid rgba(29,200,138,0.22);
    border-radius: 16px;
    padding: 18px 22px;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: 0 4px 24px rgba(0,0,0,0.3), inset 0 1px 0 rgba(255,255,255,0.05);
}
div[data-testid="metric-container"]:hover {
    border-color: rgba(29,200,138,0.55);
    box-shadow: 0 8px 32px rgba(29,200,138,0.18), inset 0 1px 0 rgba(255,255,255,0.08);
    transform: translateY(-2px);
}
div[data-testid="metric-container"] label {
    color: #6A9AB8 !important;
    font-size: 0.73rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    color: #1DC88A !important;
    font-size: 2.1rem !important;
    font-weight: 800 !important;
    line-height: 1.1;
}
div[data-testid="stMetricDelta"] {
    font-size: 0.78rem !important;
    font-weight: 600 !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: rgba(255,255,255,0.025);
    border-radius: 14px;
    padding: 5px;
    border: 1px solid rgba(255,255,255,0.06);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    color: #6A9AB8;
    font-weight: 500;
    font-size: 0.88rem;
    padding: 9px 20px;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
    letter-spacing: 0.01em;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #A8D8C0;
    background: rgba(29,200,138,0.07);
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #1DC88A 0%, #0F8A60 100%) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 16px rgba(29,200,138,0.40), 0 1px 0 rgba(255,255,255,0.15) inset;
}

/* ── Primary button ── */
.stButton > button {
    background: linear-gradient(135deg, #1DC88A 0%, #0E9060 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 0.93rem !important;
    letter-spacing: 0.04em;
    padding: 12px 24px !important;
    box-shadow: 0 4px 18px rgba(29,200,138,0.38), 0 1px 0 rgba(255,255,255,0.12) inset;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 28px rgba(29,200,138,0.55), 0 1px 0 rgba(255,255,255,0.18) inset !important;
}
.stButton > button:active {
    transform: translateY(0px) !important;
}

/* ── Section headers ── */
.section-header {
    font-size: 1.25rem;
    font-weight: 800;
    color: #1DC88A;
    border-left: 4px solid #1DC88A;
    padding: 2px 0 2px 14px;
    margin-bottom: 20px;
    letter-spacing: -0.01em;
    text-shadow: 0 0 20px rgba(29,200,138,0.3);
}

/* ── Divider ── */
hr {
    border: none !important;
    border-top: 1px solid rgba(29,200,138,0.12) !important;
    margin: 20px 0 !important;
}

/* ── Selectbox & sliders ── */
div[data-baseweb="select"] > div {
    background: rgba(255,255,255,0.04) !important;
    border-color: rgba(29,200,138,0.25) !important;
    border-radius: 10px !important;
    color: #E2EAF4 !important;
}
div[data-baseweb="select"] > div:hover {
    border-color: rgba(29,200,138,0.55) !important;
}

/* ── Dataframe ── */
.stDataFrame {
    border: 1px solid rgba(29,200,138,0.15) !important;
    border-radius: 12px !important;
    overflow: hidden;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: rgba(0,0,0,0.2); border-radius: 3px; }
::-webkit-scrollbar-thumb { background: rgba(29,200,138,0.35); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(29,200,138,0.6); }

/* ── Info / warning / success boxes ── */
div[data-testid="stAlert"] {
    border-radius: 12px !important;
    border-left-width: 4px !important;
}

/* ── Spinner text ── */
div[data-testid="stSpinner"] p { color: #1DC88A !important; }

</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY DARK LAYOUT HELPER  (defined first so tabs can use it)
# ─────────────────────────────────────────────────────────────────────────────
def dark_layout(title='', height=380):
    return dict(
        title=dict(text=title, font=dict(size=15, color='#E8EDF2')),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Inter', color='#B8C8D8'),
        xaxis=dict(color='#7FAFC0', gridcolor='rgba(255,255,255,0.06)'),
        yaxis=dict(color='#7FAFC0', gridcolor='rgba(255,255,255,0.06)'),
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#B8C8D8')),
        margin=dict(t=50, b=40, l=40, r=40),
        height=height,
    )


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading data…")
def load_data():
    df      = pd.read_csv(os.path.join(OUT_DIR, 'cleaned_data.csv'))
    sim     = pd.read_csv(os.path.join(OUT_DIR, 'simulation_results.csv'))
    opt     = pd.read_csv(os.path.join(OUT_DIR, 'optimisation_results.csv'))
    scn     = pd.read_csv(os.path.join(OUT_DIR, 'scenario_summary.csv'), index_col=0)
    all_scn = pd.read_csv(os.path.join(OUT_DIR, 'all_scenarios.csv'))
    with open(os.path.join(OUT_DIR, 'fitted_distributions.json')) as f:
        fitted = json.load(f)
    return df, sim, opt, scn, all_scn, fitted


try:
    df, sim_df, opt_df, scn_summary, all_scn_df, fitted = load_data()
    data_ok = True
except FileNotFoundError as e:
    data_ok = False
    missing_msg = str(e)


# ─────────────────────────────────────────────────────────────────────────────
# SIMULATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────
DIST_LOOKUP = {
    'normal':    stats.norm,
    'lognormal': stats.lognorm,
    'gamma':     stats.gamma,
}


def sample_delivery_time(weather, traffic, festival, fitted):
    if festival == 'Yes':
        seg = fitted['festival']
    elif weather == 'Fog' and traffic == 'Jam':
        seg = fitted['fog_jam']
    elif weather == 'Cloudy' and traffic == 'Jam':
        seg = fitted['cloudy_jam']
    elif traffic == 'Jam':
        seg = fitted['jam_any']
    elif weather == 'Sunny' and traffic == 'Low':
        seg = fitted['sunny_low']
    elif traffic == 'Low':
        seg = fitted['low_any']
    else:
        seg = fitted['overall']
    dist_fn = DIST_LOOKUP[seg['name']]
    return float(np.clip(dist_fn.rvs(*seg['params']), 5, 90))


def run_live_simulation(n_trials, weather_choice, traffic_choice,
                        festival_choice, sla_threshold, fitted, df):
    np.random.seed(None)
    weather_probs = df['weather'].value_counts(normalize=True).to_dict()
    traffic_probs = df['traffic'].value_counts(normalize=True).to_dict()
    festival_prob = float((df['festival'] == 'Yes').mean())
    w_keys, w_vals = list(weather_probs.keys()), list(weather_probs.values())
    t_keys, t_vals = list(traffic_probs.keys()), list(traffic_probs.values())

    results = []
    for _ in range(n_trials):
        w = weather_choice  if weather_choice  != 'Mixed (real proportions)' \
            else np.random.choice(w_keys, p=w_vals)
        t = traffic_choice  if traffic_choice  != 'Mixed (real proportions)' \
            else np.random.choice(t_keys, p=t_vals)
        f = festival_choice if festival_choice != 'Mixed' \
            else ('Yes' if np.random.random() < festival_prob else 'No')
        dt = sample_delivery_time(w, t, f, fitted)
        results.append({'delivery_time': dt,
                        'sla_breach': int(dt > sla_threshold),
                        'weather': w, 'traffic': t, 'festival': f})
    return pd.DataFrame(results)


def sla_breach_with_agents(segment_key, n_agents, fitted, n_trials=3000):
    seg  = fitted[segment_key]
    dist = DIST_LOOKUP[seg['name']]
    np.random.seed(42) # stabilize the calculator
    base = np.clip(dist.rvs(*seg['params'], size=n_trials), 5, 90)
    return float((base / np.sqrt(n_agents) > 30).mean())


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# HEADER — Premium Hero Banner
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='
    background: linear-gradient(135deg, rgba(29,200,138,0.08) 0%, rgba(0,120,200,0.06) 50%, rgba(29,200,138,0.04) 100%);
    border: 1px solid rgba(29,200,138,0.18);
    border-radius: 20px;
    padding: 28px 36px 24px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 8px 40px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.06);
'>
    <!-- Decorative glow orb -->
    <div style='
        position: absolute; top: -40px; right: -40px;
        width: 200px; height: 200px;
        background: radial-gradient(circle, rgba(29,200,138,0.12) 0%, transparent 70%);
        border-radius: 50%; pointer-events: none;
    '></div>
    <div style='display: flex; align-items: center; gap: 20px;'>
        <div style='font-size: 3.6rem; line-height: 1; filter: drop-shadow(0 0 16px rgba(29,200,138,0.5));'>🛵</div>
        <div>
            <div style='
                font-family: "Space Grotesk", "Inter", sans-serif;
                font-size: 2.4rem; font-weight: 900; line-height: 1.1;
                background: linear-gradient(135deg, #1DC88A 0%, #4AF0B8 40%, #00C8FF 100%);
                -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                background-clip: text; letter-spacing: -0.02em;
            '>Food Delivery Monte Carlo Simulator</div>
            <div style='color: #6A9AB8; font-size: 0.92rem; margin-top: 6px; font-weight: 400;'>
                Capstone Project &nbsp;·&nbsp; Stochastic Simulation &nbsp;·&nbsp; Queuing Theory &nbsp;·&nbsp; Supply Chain Optimisation
            </div>
            <div style='display: flex; gap: 10px; margin-top: 14px; flex-wrap: wrap;'>
                <span style='background: rgba(29,200,138,0.12); border: 1px solid rgba(29,200,138,0.3); color: #1DC88A; padding: 3px 12px; border-radius: 20px; font-size: 0.75rem; font-weight: 600; letter-spacing: 0.03em;'>43,592 REAL ORDERS</span>
                <span style='background: rgba(0,150,255,0.10); border: 1px solid rgba(0,150,255,0.25); color: #4AB8F0; padding: 3px 12px; border-radius: 20px; font-size: 0.75rem; font-weight: 600; letter-spacing: 0.03em;'>10,000 MC TRIALS</span>
                <span style='background: rgba(242,169,0,0.10); border: 1px solid rgba(242,169,0,0.25); color: #F2C94C; padding: 3px 12px; border-radius: 20px; font-size: 0.75rem; font-weight: 600; letter-spacing: 0.03em;'>M/G/C QUEUING MODEL</span>
                <span style='background: rgba(142,68,173,0.10); border: 1px solid rgba(142,68,173,0.25); color: #C39BD3; padding: 3px 12px; border-radius: 20px; font-size: 0.75rem; font-weight: 600; letter-spacing: 0.03em;'>KS-TEST DISTRIBUTION FIT</span>
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

if not data_ok:
    st.error(f"⚠ Data files not found. Please run `python run_all.py` first.\n\n{missing_msg}")
    st.stop()



# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Simulation Controls")
    st.markdown("<hr style='border-color:rgba(29,158,117,0.2);'>", unsafe_allow_html=True)

    weather_choice  = st.selectbox("🌤 Weather condition",
        ['Mixed (real proportions)', 'Sunny', 'Cloudy', 'Fog', 'Stormy', 'Windy', 'Sandstorms'])
    traffic_choice  = st.selectbox("🚦 Traffic density",
        ['Mixed (real proportions)', 'Low', 'Medium', 'High', 'Jam'])
    festival_choice = st.selectbox("🎉 Festival day?", ['No', 'Yes', 'Mixed'])

    st.markdown("---")
    n_trials   = st.slider("🔢 Simulation trials", 1000, 20000, 5000, step=500)
    sla_target = st.slider("⏱ SLA threshold (min)", 20, 60, 30, step=5)

    st.markdown("---")
    run_btn = st.button("▶  Run Simulation", type="primary", use_container_width=True)

    st.markdown("""
    <div style='color:#4A6070;font-size:0.80rem;line-height:1.7;margin-top:8px;'>
    <b style='color:#7FAFC0;'>How it works:</b><br>
    Conditions are sampled from real empirical frequencies.
    Delivery times are drawn from segment-specific fitted distributions
    (Normal / LogNormal / Gamma — best selected via KS test).
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL KPI
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='display:flex; align-items:center; gap:12px; margin-bottom:16px;'>
    <div style='width:3px; height:22px; background:linear-gradient(180deg,#1DC88A,#00C8FF); border-radius:2px;'></div>
    <span style='font-size:1.05rem; font-weight:700; color:#A8D8C0; letter-spacing:0.04em; text-transform:uppercase; font-family:"Space Grotesk",sans-serif;'>
        Dataset-Wide Key Metrics
    </span>
</div>
""", unsafe_allow_html=True)
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("📦 Total Orders",    "43,592")
k2.metric("⏱ Avg Delivery",    "26.5 min")
k3.metric("🔴 SLA Breach",      "30.4%",    delta="-vs 15% target", delta_color="inverse")
k4.metric("🎉 Festival Breach", "100%",     delta="worst case",      delta_color="inverse")
k5.metric("✅ Best Scenario",   "21.6 min", delta="Sunny + Low",     delta_color="off")
st.markdown("<hr style='border-color:rgba(29,158,117,0.1);margin:8px 0;'>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎲 Live Simulation",
    "📈 Historical EDA",
    "⚖️ Scenario Comparison",
    "👥 Agent Optimisation",
    "🛡️ Safety Buffer Planner",
])

# ══════════════════════════════════════════════════════════════
# TAB 1 — LIVE SIMULATION
# ══════════════════════════════════════════════════════════════
with tab1:
    if run_btn:
        with st.spinner(f"Running {n_trials:,} Monte Carlo trials …"):
            live_df = run_live_simulation(
                n_trials, weather_choice, traffic_choice,
                festival_choice, sla_target, fitted, df,
            )

        mean_t  = live_df['delivery_time'].mean()
        std_t   = live_df['delivery_time'].std()
        p95_t   = live_df['delivery_time'].quantile(0.95)
        p99_t   = live_df['delivery_time'].quantile(0.99)
        breach  = live_df['sla_breach'].mean()
        p_lt20  = (live_df['delivery_time'] < 20).mean()
        p_lt30  = (live_df['delivery_time'] < 30).mean()

        st.markdown(f"<div class='section-header'>Results — {n_trials:,} Trials</div>",
                    unsafe_allow_html=True)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("⏱ Mean",         f"{mean_t:.1f} min")
        c2.metric("📏 Std Dev",      f"{std_t:.1f} min")
        c3.metric("📈 P95",          f"{p95_t:.1f} min")
        c4.metric("🔴 SLA Breach",   f"{breach*100:.1f}%",
                  delta=f"{'Above' if breach > 0.30 else 'Below'} 30.4% baseline",
                  delta_color="inverse" if breach > 0.30 else "normal")
        c5.metric("✅ P(<20 min)",   f"{p_lt20*100:.1f}%")

        st.markdown("---")
        col_h, col_p = st.columns([3, 1])

        with col_h:
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=live_df['delivery_time'], nbinsx=50,
                marker_color='rgba(29,158,117,0.65)',
                marker_line=dict(color='rgba(29,158,117,0.9)', width=0.4),
                name='Simulated orders',
            ))
            fig.add_vrect(x0=sla_target, x1=live_df['delivery_time'].max() + 2,
                          fillcolor='rgba(224,82,82,0.08)', layer='below', line_width=0)
            fig.add_vline(x=sla_target, line_color='#E05252', line_width=3,
                          annotation_text=f"SLA {sla_target} min",
                          annotation_font_color='#E05252', annotation_position='top right')
            fig.add_vline(x=mean_t, line_color='#1D9E75', line_width=2, line_dash='dash',
                          annotation_text=f"μ={mean_t:.1f}",
                          annotation_font_color='#1D9E75')
            fig.add_vline(x=p95_t, line_color='#F2A900', line_width=2, line_dash='dot',
                          annotation_text=f"P95={p95_t:.1f}",
                          annotation_font_color='#F2A900')

            textbox = (f"Breach {breach*100:.1f}%  |  μ={mean_t:.1f}  "
                       f"|  P95={p95_t:.1f}  |  P99={p99_t:.1f}")
            fig.add_annotation(x=0.02, y=0.97, xref='paper', yref='paper',
                               text=textbox, showarrow=False,
                               font=dict(size=11, color='#E8EDF2', family='monospace'),
                               bgcolor='rgba(0,0,0,0.45)', borderpad=6,
                               bordercolor='rgba(255,255,255,0.15)', borderwidth=1)

            fig.update_layout(**dark_layout(
                f'Simulated Delivery Time Distribution  ({n_trials:,} trials)', height=380))
            fig.update_layout(xaxis_title='Delivery Time (minutes)', yaxis_title='Frequency')
            st.plotly_chart(fig, use_container_width=True)

        with col_p:
            on_time  = int((1 - breach) * n_trials)
            breached = int(breach * n_trials)
            fig_pie  = go.Figure(go.Pie(
                labels=['On-time', 'SLA breach'],
                values=[on_time, breached],
                marker_colors=['#1D9E75', '#E05252'],
                hole=0.52, textinfo='label+percent',
                hovertemplate='%{label}: %{value:,}<extra></extra>',
            ))
            fig_pie.add_annotation(
                text=f"<b>{breach*100:.1f}%</b><br><span style='font-size:10px'>breach</span>",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color='#E8EDF2'),
            )
            fig_pie.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                showlegend=True,
                legend=dict(font=dict(color='#B8C8D8'), orientation='h', y=-0.05),
                height=300, margin=dict(t=10, b=30, l=10, r=10),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        # Summary stats
        st.markdown("#### Statistical Summary")
        quants = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        stats_df = pd.DataFrame({
            'Statistic': ['Mean', 'Std Dev', 'Min', 'Max'] + [f'P{int(q*100)}' for q in quants],
            'Value (min)': (
                [f"{mean_t:.2f}", f"{std_t:.2f}",
                 f"{live_df['delivery_time'].min():.2f}",
                 f"{live_df['delivery_time'].max():.2f}"] +
                [f"{live_df['delivery_time'].quantile(q):.2f}" for q in quants]
            )
        })
        st.dataframe(stats_df, hide_index=True, use_container_width=False)

    else:
        st.markdown("""
        <div style='text-align:center;padding:60px 20px;'>
            <div style='font-size:4.5rem;'>🎲</div>
            <h2 style='color:#1D9E75;margin:14px 0 8px;font-size:1.8rem;'>Live Monte Carlo Simulation</h2>
            <p style='color:#7FAFC0;font-size:1.05rem;max-width:520px;margin:auto;line-height:1.6;'>
                Adjust weather, traffic, and festival conditions in the sidebar,
                then click <b>Run Simulation</b> to see the live delivery time distribution
                with SLA breach statistics.
            </p>
            <div style='margin-top:32px;display:flex;justify-content:center;gap:24px;flex-wrap:wrap;'>
                <div style='background:rgba(29,158,117,0.10);border:1px solid rgba(29,158,117,0.25);
                            border-radius:10px;padding:14px 22px;min-width:140px;'>
                    <div style='color:#1D9E75;font-size:1.4rem;font-weight:700;'>10,000</div>
                    <div style='color:#4A6070;font-size:0.8rem;'>Default trials</div>
                </div>
                <div style='background:rgba(29,158,117,0.10);border:1px solid rgba(29,158,117,0.25);
                            border-radius:10px;padding:14px 22px;min-width:140px;'>
                    <div style='color:#1D9E75;font-size:1.4rem;font-weight:700;'>3 dists</div>
                    <div style='color:#4A6070;font-size:0.8rem;'>Normal / LogNorm / Gamma</div>
                </div>
                <div style='background:rgba(29,158,117,0.10);border:1px solid rgba(29,158,117,0.25);
                            border-radius:10px;padding:14px 22px;min-width:140px;'>
                    <div style='color:#1D9E75;font-size:1.4rem;font-weight:700;'>11 segs</div>
                    <div style='color:#4A6070;font-size:0.8rem;'>Fitted segments</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# TAB 2 — HISTORICAL EDA
# ══════════════════════════════════════════════════════════════
with tab2:
    st.markdown("<div class='section-header'>Historical EDA — 43,592 Real Orders</div>",
                unsafe_allow_html=True)

    cl, cr = st.columns(2)

    with cl:
        weather_avg = df.groupby('weather')['time_taken'].mean().sort_values()
        fig = px.bar(weather_avg, orientation='h',
                     title='Avg Delivery Time by Weather',
                     color=weather_avg.values, color_continuous_scale='RdYlGn_r',
                     labels={'value': 'Avg time (min)', 'index': 'Weather'})
        fig.add_vline(x=30, line_dash='dash', line_color='#E05252', line_width=2,
                      annotation_text='SLA', annotation_font_color='#E05252')
        fig.update_traces(text=[f'{v:.1f}' for v in weather_avg.values],
                          textposition='outside', textfont_color='#E8EDF2')
        fig.update_layout(**dark_layout('Avg Delivery Time by Weather'))
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with cr:
        t_order = ['Low', 'Medium', 'High', 'Jam']
        t_sub   = df[df['traffic'].isin(t_order)]
        t_avg   = t_sub.groupby('traffic')['time_taken'].mean().reindex(t_order)
        t_sla   = (t_sub.groupby('traffic')['time_taken']
                   .apply(lambda x: (x > 30).mean()) * 100).reindex(t_order)

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=t_order, y=t_avg.values,
            marker_color=['#27AE60','#F39C12','#E67E22','#E74C3C'],
            name='Avg time (min)', width=0.5,
            text=[f'{v:.1f}' for v in t_avg.values],
            textposition='outside', textfont_color='#E8EDF2',
        ))
        fig.add_trace(go.Scatter(
            x=t_order, y=t_sla.values, mode='lines+markers+text',
            line=dict(color='#F2A900', width=3),
            marker=dict(size=10, color='#F2A900'),
            name='SLA breach %',
            text=[f'{v:.1f}%' for v in t_sla.values],
            textposition='top center', textfont_color='#F2A900',
            yaxis='y2',
        ))
        fig.add_hline(y=30, line_dash='dash', line_color='#E05252', line_width=2)
        layout2 = dark_layout('Traffic: Delivery Time & SLA Breach')
        layout2['yaxis2'] = dict(
            title='SLA Breach %', overlaying='y', side='right',
            color='#F2A900', gridcolor='rgba(0,0,0,0)',
        )
        fig.update_layout(**layout2)
        st.plotly_chart(fig, use_container_width=True)

    # Heatmap
    pivot = df.pivot_table(index='weather', columns='traffic',
                           values='time_taken', aggfunc='mean')
    col_order_h = [c for c in ['Low', 'Medium', 'High', 'Jam'] if c in pivot.columns]
    pivot = pivot[col_order_h].round(1)
    fig = px.imshow(pivot, text_auto=True, color_continuous_scale='RdYlGn_r',
                    title='Average Delivery Time (min) — Weather × Traffic',
                    labels={'color': 'Avg time (min)'})
    fig.update_layout(**dark_layout('', height=360))
    fig.update_traces(texttemplate='%{z:.1f}', textfont_size=13)
    st.plotly_chart(fig, use_container_width=True)

    cl2, cr2 = st.columns(2)

    with cl2:
        s_order = ['Morning', 'Lunch', 'Evening', 'Night', 'Late Night']
        df_s    = df[df['time_slot'].isin(s_order)]
        fig = px.box(df_s, x='time_slot', y='time_taken',
                     category_orders={'time_slot': s_order}, color='time_slot',
                     color_discrete_sequence=['#27AE60','#2ECC71','#F39C12','#8E44AD','#2C3E50'],
                     title='Delivery Time by Time of Day')
        fig.add_hline(y=30, line_dash='dash', line_color='#E05252', line_width=2,
                      annotation_text='SLA', annotation_font_color='#E05252')
        fig.update_layout(**dark_layout('', height=370), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with cr2:
        fig = px.violin(df, x='festival', y='time_taken',
                        color='festival', box=True,
                        color_discrete_map={'Yes': '#E05252', 'No': '#1D9E75'},
                        category_orders={'festival': ['No', 'Yes']},
                        title='Festival vs Normal Day')
        fig.add_hline(y=30, line_dash='dash', line_color='#F2A900', line_width=2)
        fig.add_annotation(x='Yes', y=49,
                           text="<b>+19.4 min festival impact</b>",
                           font=dict(color='#E05252', size=12), showarrow=True,
                           arrowcolor='#E05252', arrowhead=2, ax=-60, ay=-25)
        fig.update_layout(**dark_layout('', height=370), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 3 — SCENARIO COMPARISON
# ══════════════════════════════════════════════════════════════
with tab3:
    st.markdown("<div class='section-header'>Four Scenario Comparison (10,000 trials each)</div>",
                unsafe_allow_html=True)

    # Summary table
    disp = scn_summary.copy()
    if 'sla_breach' in disp.columns:
        disp['sla_breach'] = (disp['sla_breach'] * 100).round(1).astype(str) + '%'
    for col in ['mean_time', 'std_time', 'median_time', 'pct95']:
        if col in disp.columns:
            disp[col] = disp[col].round(2)
    disp.columns = [c.replace('_', ' ').title() for c in disp.columns]
    st.dataframe(disp, use_container_width=True)

    st.markdown("---")
    SCEN_COLORS = {
        'S1: Normal day':             '#27AE60',
        'S2: Peak hour (Fog+Jam)':    '#E74C3C',
        'S3: Festival night':         '#8E44AD',
        'S4: Baseline (mixed)':       '#2980B9',
    }
    cl3, cr3 = st.columns(2)

    with cl3:
        fig = go.Figure()
        for scenario, grp in all_scn_df.groupby('scenario'):
            breach = grp['sla_breach'].mean()
            color  = SCEN_COLORS.get(scenario, '#7FAFC0')
            x_kde  = np.linspace(5, 80, 300)
            try:
                kde  = gaussian_kde(grp['delivery_time'], bw_method=0.3)
                y_kde = kde(x_kde)
            except Exception:
                continue
            fig.add_trace(go.Scatter(
                x=x_kde, y=y_kde, mode='lines',
                name=f"{scenario}  ({breach*100:.1f}%)",
                line=dict(color=color, width=2.5),
            ))
        fig.add_vline(x=30, line_color='white', line_dash='dash', line_width=2,
                      annotation_text='SLA 30 min', annotation_font_color='white')
        fig.update_layout(**dark_layout('Delivery Time KDE — All Scenarios'))
        fig.update_layout(xaxis_title='Delivery Time (min)', yaxis_title='Density')
        st.plotly_chart(fig, use_container_width=True)

    with cr3:
        scns      = scn_summary.index.tolist()
        mean_vals = scn_summary['mean_time'].values
        p95_vals  = scn_summary['pct95'].values
        breach_pv = (scn_summary['sla_breach'] * 100).values
        short_nms = [s.split(':')[1].strip() if ':' in s else s for s in scns]

        fig = go.Figure()
        fig.add_trace(go.Bar(x=short_nms, y=mean_vals, name='Mean time',
                             marker_color='#1D9E75', width=0.35,
                             text=[f'{v:.1f}' for v in mean_vals],
                             textposition='outside', textfont_color='#E8EDF2'))
        fig.add_trace(go.Bar(x=short_nms, y=p95_vals, name='95th pct',
                             marker_color='#F2A900', width=0.35,
                             text=[f'{v:.1f}' for v in p95_vals],
                             textposition='outside', textfont_color='#E8EDF2'))
        for i, (sn, bp) in enumerate(zip(short_nms, breach_pv)):
            fig.add_annotation(x=sn, y=p95_vals[i] + 2.5,
                               text=f"<b>SLA {bp:.1f}%</b>", showarrow=False,
                               font=dict(color='#E05252', size=11))
        fig.add_hline(y=30, line_dash='dash', line_color='#E05252', line_width=2,
                      annotation_text='SLA', annotation_font_color='#E05252')
        fig.update_layout(**dark_layout('Mean & 95th Pct by Scenario'), barmode='group')
        fig.update_layout(yaxis_title='Delivery Time (min)')
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 4 — AGENT OPTIMISATION
# ══════════════════════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-header'>Delivery Agent Deployment Optimisation</div>",
                unsafe_allow_html=True)
    st.markdown("""
    <p style='color:#7FAFC0;margin-bottom:18px;'>
    Model: <code>effective_time = base_time / √(n_agents)</code> 
    (M/M/c queuing approximation).<br>
    Objective: find minimum agents to keep SLA breach ≤ <b style='color:#1D9E75;'>15%</b>.
    </p>
    """, unsafe_allow_html=True)

    # Results table
    disp_opt = opt_df.copy()
    disp_opt['SLA_target']           = (disp_opt['SLA_target'] * 100).round(0).astype(int).astype(str) + '%'
    disp_opt['Resulting_SLA_breach'] = (disp_opt['Resulting_SLA_breach'] * 100).round(1).astype(str) + '%'
    disp_opt.columns = ['Scenario', 'Min Agents Needed', 'Resulting SLA Breach', 'SLA Target']
    st.dataframe(disp_opt, use_container_width=True, hide_index=True)

    st.markdown("---")
    cl4, cr4 = st.columns([3, 2])

    with cl4:
        KEY_MAP    = {'Normal (Sunny+Low)': 'sunny_low',
                      'Peak hour (Fog+Jam)': 'fog_jam',
                      'Festival':            'festival'}
        CRV_COLORS = ['#27AE60', '#E74C3C', '#8E44AD']
        a_range    = list(range(1, 16))

        fig = go.Figure()
        for (label, key), color in zip(KEY_MAP.items(), CRV_COLORS):
            if key not in fitted:
                continue
            rates = [sla_breach_with_agents(key, n, fitted) * 100 for n in a_range]
            fig.add_trace(go.Scatter(
                x=a_range, y=rates, mode='lines+markers',
                name=label, line=dict(color=color, width=2.5),
                marker=dict(size=8),
            ))
        fig.add_hline(y=15, line_color='white', line_dash='dash', line_width=2.5,
                      annotation_text='Target 15%', annotation_font_color='white',
                      annotation_position='bottom right')
        fig.update_layout(**dark_layout('Agent Count vs SLA Breach Rate', height=400))
        fig.update_layout(
            xaxis=dict(title='Agents Deployed', tickmode='linear', dtick=1,
                       color='#7FAFC0', gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(title='SLA Breach %', tickformat='.0f',
                       color='#7FAFC0', gridcolor='rgba(255,255,255,0.05)'),
        )
        st.plotly_chart(fig, use_container_width=True)

    with cr4:
        st.markdown("#### 🔢 Live Agent Calculator")
        SEG_LABELS = {
            'Normal day (Sunny+Low)':  'sunny_low',
            'High traffic (Jam)':      'jam_any',
            'Worst case (Fog+Jam)':    'fog_jam',
            'Festival':                'festival',
            'Night time slot':         'night',
            'Morning time slot':       'morning',
        }
        sel_label    = st.selectbox("Select scenario", list(SEG_LABELS.keys()),
                                    key='opt_scenario_sel')
        n_ag_slider  = st.slider("Agents deployed", 1, 20, 5, key='opt_agents')
        live_tgt     = st.slider("Max acceptable breach (%)", 5, 30, 15,
                                 key='opt_target') / 100

        seg_key = SEG_LABELS[sel_label]
        if seg_key in fitted:
            live_rate = sla_breach_with_agents(seg_key, n_ag_slider, fitted)
            met       = live_rate <= live_tgt
            status    = "✅ Target Met" if met else "❌ Target Missed"
            clr       = "#1D9E75" if met else "#E05252"
            gap       = (live_rate - live_tgt) * 100

            st.markdown(f"""
            <div style='background:rgba(29,158,117,0.07);
                        border:1px solid rgba(29,158,117,0.25);
                        border-radius:14px;padding:24px;margin-top:8px;text-align:center;'>
                <div style='font-size:3rem;font-weight:800;color:{clr};line-height:1;'>
                    {live_rate*100:.1f}%
                </div>
                <div style='color:#7FAFC0;font-size:0.88rem;margin:6px 0;'>
                    Predicted SLA breach with <b>{n_ag_slider}</b> agent{'s' if n_ag_slider != 1 else ''}<br>
                    <span style='color:#B8C8D8;font-weight:600;'>Scenario: {sel_label}</span>
                </div>
                <div style='font-size:1.25rem;font-weight:700;color:{clr};margin:10px 0 4px;'>
                    {status}
                </div>
                <div style='color:#4A6070;font-size:0.82rem;'>
                    Target ≤ {live_tgt*100:.0f}%  &nbsp;|&nbsp;  Gap: {gap:+.1f} pp
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <div style='
        margin-top: 32px;
        background: linear-gradient(135deg, rgba(29,200,138,0.06) 0%, rgba(0,150,255,0.04) 100%);
        border: 1px solid rgba(29,200,138,0.12);
        border-radius: 16px;
        padding: 18px 28px;
        text-align: center;
        color: #3A5060;
        font-size: 0.82rem;
        letter-spacing: 0.02em;
    '>
        🛵 &nbsp; <span style='color:#2A7050;font-weight:600;'>Food Delivery Monte Carlo Simulator</span>
        &nbsp;·&nbsp; Capstone Project &nbsp;·&nbsp;
        Monte Carlo &nbsp;·&nbsp; KS-test Distribution Fitting &nbsp;·&nbsp; M/G/c Queuing Theory &nbsp;·&nbsp; Safety Buffer Analysis
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# TAB 5 — SAFETY BUFFER PLANNER
# ══════════════════════════════════════════════════════════════
with tab5:
    st.markdown("<div class='section-header'>Safety Buffer Planner — Supply Chain Approach</div>",
                unsafe_allow_html=True)

    st.markdown("""
    <p style='color:#7FAFC0;margin-bottom:18px;'>
    <b>The supply chain analogy:</b> Just as a retailer holds <em>safety stock</em> to absorb
    demand uncertainty, a delivery platform holds <em>standby agents</em> to absorb delivery
    time uncertainty.<br><br>
    <code>Safety Buffer (min) = Z × σ (std of delivery time for current conditions)</code><br><br>
    Higher <b>σ (sigma)</b> = more unpredictable deliveries = larger buffer needed.
    </p>
    """, unsafe_allow_html=True)

    col_sl, col_chart = st.columns([1, 2])

    with col_sl:
        sl_choice = st.radio(
            "Target service level",
            options=['85%  (Z = 1.04)', '90%  (Z = 1.28)', '95%  (Z = 1.645)', '99%  (Z = 2.33)'],
            index=1,
            key='tab5_sl_radio',
        )
        z_map = {
            '85%  (Z = 1.04)':   1.04,
            '90%  (Z = 1.28)':   1.28,
            '95%  (Z = 1.645)':  1.645,
            '99%  (Z = 2.33)':   2.33,
        }
        z_sel = z_map[sl_choice]

        st.markdown("---")
        st.markdown("**Live queuing calculator**")
        sel_scenario_q = st.selectbox("Scenario for queuing curve", [
            'Normal day (Sunny + Low)',
            'High traffic (Jam)',
            'Worst case (Fog + Jam)',
            'Festival',
            'Night time slot',
            'Morning time slot',
            'Metropolitan city',
            'Urban city',
        ], key='tab5_scenario_sel')

        n_agents_live = st.slider("Agents deployed", 1, 20, 3, key='tab5_agents')

    with col_chart:
        try:
            sb_df = pd.read_csv(os.path.join(OUT_DIR, 'safety_buffer_results.csv'))

            col_90  = f'Safety buffer @ 90% (min)'
            col_95  = f'Safety buffer @ 95% (min)'
            col_buf = f'Safety buffer @ {sl_choice.split()[0]} (min)'
            # Find the matching column
            matching = [c for c in sb_df.columns if sl_choice.split()[0] + '%' in c and 'Safety' in c]
            if matching:
                col_buf = matching[0]
            else:
                col_buf = col_90

            plot_sb = sb_df[['Scenario', col_buf, 'Mean delivery (min)', 'CV (variability)']].copy()
            plot_sb.columns = ['Scenario', 'Safety buffer (min)', 'Mean (min)', 'CV']

            fig_sb = go.Figure()
            fig_sb.add_trace(go.Bar(
                x=plot_sb['Safety buffer (min)'],
                y=plot_sb['Scenario'],
                orientation='h',
                marker=dict(
                    color=plot_sb['Safety buffer (min)'],
                    colorscale='Teal',
                    showscale=True,
                    colorbar=dict(title='Buffer (min)', thickness=12),
                ),
                text=[f"{v:.1f} min" for v in plot_sb['Safety buffer (min)']],
                textposition='outside',
                textfont=dict(color='#E8EDF2', size=11),
            ))
            fig_sb.update_layout(
                **dark_layout(f'Required Safety Buffer per Scenario  @ {sl_choice}', height=370),
                xaxis_title='Safety buffer (minutes)',
            )
            st.plotly_chart(fig_sb, use_container_width=True)

        except FileNotFoundError:
            st.warning("Run `python src/08_safety_buffer.py` first to generate results.")

    # ── CV insight box ──────────────────────────────────────────
    st.markdown("---")
    st.markdown("<div class='section-header'>Coefficient of Variation (CV) — City × Time Slot</div>",
                unsafe_allow_html=True)
    st.markdown("""
    <p style='color:#7FAFC0;font-size:0.9rem;'>
    <b>CV = σ / μ</b> (standard deviation ÷ mean). Higher CV means delivery times are more
    <em>unpredictable</em>, requiring a larger safety buffer — just like high demand variability
    requires more safety stock in inventory management.
    </p>""", unsafe_allow_html=True)

    cv_pivot = (
        df.groupby(['city', 'time_slot'])['time_taken']
        .agg(lambda x: round(x.std() / x.mean(), 3))
        .unstack(fill_value=0)
    )
    slot_order_cv = [s for s in ['Morning', 'Lunch', 'Evening', 'Night', 'Late Night']
                     if s in cv_pivot.columns]
    city_order_cv = [c for c in ['Urban', 'Metropolitian'] if c in cv_pivot.index]
    cv_pivot = cv_pivot.reindex(index=city_order_cv, columns=slot_order_cv)

    fig_cv = px.imshow(
        cv_pivot, text_auto='.3f', color_continuous_scale='YlOrRd',
        title='CV Heatmap — City × Time Slot  (higher = more uncertain)',
        labels={'color': 'CV (σ/μ)'},
    )
    fig_cv.update_layout(**dark_layout('', height=260))
    fig_cv.update_traces(textfont_size=14)
    st.plotly_chart(fig_cv, use_container_width=True)

    # ── Live queuing curve ───────────────────────────────────────
    st.markdown("---")
    st.markdown("<div class='section-header'>Queuing Curve — SLA Breach vs Agents</div>",
                unsafe_allow_html=True)

    try:
        curves_df_t5 = pd.read_csv(os.path.join(OUT_DIR, 'queuing_curves.csv'))
        subset_t5    = (curves_df_t5[curves_df_t5['scenario'] == sel_scenario_q]
                        .sort_values('n_agents'))

        if subset_t5.empty:
            st.info(f"No queuing data found for '{sel_scenario_q}'. Run script 09.")
        else:
            lcol, rcol = st.columns([3, 1])
            with lcol:
                fig_q = go.Figure()
                fig_q.add_trace(go.Scatter(
                    x=subset_t5['n_agents'], y=subset_t5['sla_breach'] * 100,
                    mode='lines+markers',
                    line=dict(color='#1D9E75', width=2.5),
                    marker=dict(size=7),
                    name='SLA breach %',
                ))
                fig_q.add_hline(y=15, line_color='#E05252', line_dash='dash',
                                line_width=2,
                                annotation_text='15% target',
                                annotation_font_color='#E05252')
                fig_q.add_vline(x=n_agents_live, line_color='#F2A900',
                                line_dash='dot', line_width=2.5,
                                annotation_text=f'{n_agents_live} agents',
                                annotation_font_color='#F2A900')
                fig_q.update_layout(
                    **dark_layout(f'SLA Breach vs Agents — {sel_scenario_q}', height=350)
                )
                fig_q.update_xaxes(title='Agents deployed', tickmode='linear', dtick=1,
                                   color='#7FAFC0', gridcolor='rgba(255,255,255,0.05)')
                fig_q.update_yaxes(title='SLA Breach %', tickformat='.0f',
                                   color='#7FAFC0', gridcolor='rgba(255,255,255,0.05)')
                st.plotly_chart(fig_q, use_container_width=True)

            with rcol:
                row_t5 = subset_t5[subset_t5['n_agents'] == n_agents_live]
                if not row_t5.empty:
                    breach_t5 = row_t5['sla_breach'].values[0]
                    mean_t5   = row_t5['mean'].values[0]
                    met_t5    = breach_t5 <= 0.15
                    clr_t5    = '#1D9E75' if met_t5 else '#E05252'
                    status_t5 = '✅ Target Met' if met_t5 else '❌ Target Missed'
                    gap_t5    = (breach_t5 - 0.15) * 100
                    st.markdown(f"""
                    <div style='background:rgba(29,158,117,0.07);
                                border:1px solid rgba(29,158,117,0.25);
                                border-radius:14px;padding:20px;margin-top:8px;text-align:center;'>
                        <div style='font-size:2.8rem;font-weight:800;color:{clr_t5};line-height:1;'>
                            {breach_t5*100:.1f}%
                        </div>
                        <div style='color:#7FAFC0;font-size:0.85rem;margin:6px 0;'>
                            SLA breach<br>
                            <b>{n_agents_live}</b> agent{'s' if n_agents_live != 1 else ''}<br>
                            <span style='color:#B8C8D8;'>{sel_scenario_q}</span>
                        </div>
                        <div style='font-size:1.1rem;font-weight:700;color:{clr_t5};margin:8px 0 4px;'>
                            {status_t5}
                        </div>
                        <div style='color:#4A6070;font-size:0.8rem;'>
                            Avg time: {mean_t5:.1f} min<br>
                            Gap vs target: {gap_t5:+.1f} pp
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

    except FileNotFoundError:
        st.warning("Run `python src/09_queuing_simulation.py` first to generate queuing results.")

    # ── Deployment schedule table ────────────────────────────────
    st.markdown("---")
    st.markdown("<div class='section-header'>Recommended Deployment Schedule — City × Time Slot</div>",
                unsafe_allow_html=True)
    try:
        deploy_df_t5 = pd.read_csv(os.path.join(OUT_DIR, 'deployment_schedule.csv'))
        # Show key columns including new overload ones
        show_cols = ['City', 'Time slot', 'Base mean time (min)', 'Base SLA breach',
                     'Min agents needed', 'Overload floor (agents)',
                     'Final recommended', 'Binding constraint',
                     'Resulting SLA breach', 'Safety buffer (min)']
        show_cols = [c for c in show_cols if c in deploy_df_t5.columns]
        st.dataframe(deploy_df_t5[show_cols], use_container_width=True, hide_index=True)

        worst_row = deploy_df_t5.loc[deploy_df_t5['Base SLA breach'].idxmax()]
        final_col = 'Final recommended' if 'Final recommended' in deploy_df_t5.columns else 'Min agents needed'
        st.info(
            f"🔴 **Highest risk slot:** {worst_row['City']} — {worst_row['Time slot']}  "
            f"(base breach {worst_row['Base SLA breach']*100:.1f}%, "
            f"final recommended: **{int(worst_row[final_col])} agent(s)**, "
            f"safety buffer {worst_row['Safety buffer (min)']} min)"
        )
    except FileNotFoundError:
        st.warning("Run `python src/09_queuing_simulation.py` first to generate the schedule.")

    # ── Overload Constraint Panel ─────────────────────────────────
    st.markdown("---")
    st.markdown("<div class='section-header'>⚠️ Overload Constraint — Multi-Delivery Hard Threshold</div>",
                unsafe_allow_html=True)
    st.markdown("""
    <p style='color:#7FAFC0;font-size:0.9rem;'>
    The <code>multiple_deliveries</code> column in your dataset reveals a <b>hard operational threshold</b>.
    When one agent handles <b>2 or more concurrent deliveries</b>, average delivery time jumps to
    <b>40.5 minutes</b> — a guaranteed 100% SLA breach rate. This is your <em>overload point</em>,
    analogous to a system reaching full capacity in queuing theory.<br><br>
    <b>Hiring floor rule:</b> <code>min_agents ≥ peak concurrent orders per slot</code>
    so no agent ever handles more than 1 delivery simultaneously.
    </p>""", unsafe_allow_html=True)

    # Hard fact metrics row
    overload_data = [
        ("0 concurrent", "23.12 min", "18.7%", "#1D9E75", "✅ Safe"),
        ("1 concurrent", "26.97 min", "30.6%", "#EF9F27", "⚠️ Marginal"),
        ("2 concurrent", "40.49 min", "100%",  "#E24B4A", "❌ Breach Guaranteed"),
        ("3 concurrent", "47.82 min", "100%",  "#E24B4A", "❌ Worst Case"),
    ]
    cols_od = st.columns(4)
    for col, (label, avg_t, breach, clr, status) in zip(cols_od, overload_data):
        col.markdown(f"""
        <div style='background:rgba(255,255,255,0.03);border:1px solid {clr}33;
                    border-radius:12px;padding:14px;text-align:center;'>
            <div style='color:#7FAFC0;font-size:0.8rem;margin-bottom:4px;'>{label}</div>
            <div style='font-size:1.6rem;font-weight:800;color:{clr};line-height:1;'>{breach}</div>
            <div style='color:#4A6070;font-size:0.78rem;margin-top:4px;'>
                SLA breach<br>avg {avg_t}
            </div>
            <div style='font-size:0.8rem;color:{clr};margin-top:6px;font-weight:600;'>{status}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Overload constraint table
    try:
        overload_df_t5 = pd.read_csv(os.path.join(OUT_DIR, 'overload_constraint.csv'))
        st.markdown("**Constraint comparison per city × time slot:**")
        st.dataframe(overload_df_t5[[
            'City', 'Time slot', 'P95 concurrent load', 'Overload fraction',
            'Overload floor (agents)', 'Queuing sim floor',
            'Final recommended', 'Binding constraint',
        ]], use_container_width=True, hide_index=True)

        # Callout for viva
        overload_binding = overload_df_t5[overload_df_t5['Binding constraint'] == 'Overload']
        if len(overload_binding) > 0:
            slots_list = ', '.join(
                f"{r['City']} {r['Time slot']}" for _, r in overload_binding.iterrows()
            )
            st.warning(
                f"🔴 **Overload constraint is binding for:** {slots_list} — "
                f"these slots require more agents than the queuing simulation alone suggests, "
                f"because real concurrent order load reaches the 2+ threshold."
            )
        else:
            st.success(
                "✅ **Queuing simulation is the binding constraint for all slots** — "
                "the overload floor (concurrent deliveries) does not require more agents than "
                "the queuing model already recommends. Both constraints are satisfied simultaneously."
            )
    except FileNotFoundError:
        st.warning("Run `python src/09_queuing_simulation.py` first to generate overload data.")

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align:center;color:#2D4050;font-size:0.82rem;padding:10px 0 4px;'>
        🛵 Food Delivery Monte Carlo Simulator &nbsp;·&nbsp;
        Capstone Project &nbsp;·&nbsp;
        Monte Carlo · KS-test Distribution Fitting · Queuing Theory · Safety Buffer Analysis
    </div>
    """, unsafe_allow_html=True)

