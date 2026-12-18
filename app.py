"""
ExxonMobil Monte Carlo DCF: interactive web app.
Run locally:  streamlit run app.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import xom_monte_carlo_dcf as eng

st.set_page_config(page_title="XOM Monte Carlo DCF", page_icon="🛢️", layout="wide")


# --- Data: price refreshes hourly, statements daily ------------------------
@st.cache_data(ttl=60 * 60, show_spinner="Fetching latest ExxonMobil price...")
def get_price():
    return eng.load_price()


@st.cache_data(ttl=24 * 60 * 60, show_spinner="Fetching ExxonMobil financial statements...")
def get_financials():
    return eng.load_financials()


fin = dict(get_financials())
live_price = get_price()
if live_price:
    fin["price"] = live_price
    fin["live_price"] = True

# --- Sidebar controls -------------------------------------------------------
st.sidebar.header("Model assumptions")
growth_mean = st.sidebar.slider("Revenue growth: mean", -2.0, 10.0, 3.0, 0.25, format="%.2f%%") / 100
growth_sd = st.sidebar.slider("Revenue growth: uncertainty (sd)", 0.5, 6.0, 2.5, 0.25, format="%.2f%%") / 100
wacc_mean = st.sidebar.slider("Discount rate (WACC): mean", 5.0, 12.0, 8.5, 0.25, format="%.2f%%") / 100
wacc_sd = st.sidebar.slider("Discount rate: uncertainty (sd)", 0.25, 3.0, 1.0, 0.25, format="%.2f%%") / 100
terminal = st.sidebar.slider("Terminal growth", 0.0, 3.5, 2.0, 0.25, format="%.2f%%") / 100
margin_years = st.sidebar.slider("Years averaged for FCF margin", 2, max(2, len(fin["df"])),
                                 min(4, len(fin["df"])))
sims = st.sidebar.select_slider("Simulations", [5_000, 10_000, 20_000, 50_000, 100_000], 20_000)
if st.sidebar.button("Refresh data now"):
    st.cache_data.clear()
    st.rerun()

cfg = eng.Config(sims=sims, growth_mean=growth_mean, growth_sd=growth_sd, wacc_mean=wacc_mean,
                 wacc_sd=wacc_sd, terminal_growth=terminal, margin_years=margin_years)
res = eng.run_simulation(cfg, fin)
vals, price = res["values"], fin["price"]
p5, p25, p50, p75, p95 = np.percentile(vals, [5, 25, 50, 75, 95])
prob_under = (vals > price).mean()

# --- Header + headline numbers ----------------------------------------------
st.title("ExxonMobil (XOM) Monte Carlo DCF Valuation")
st.caption("Stress-tests two key drivers, revenue growth and the discount rate, "
           "against the current share price.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Current price", f"${price:,.2f}")
c2.metric("Median fair value", f"${p50:,.2f}", f"{(p50 / price - 1):+.1%} vs price")
c3.metric("Base-case fair value", f"${res['base']:,.2f}")
c4.metric("Chance undervalued", f"{prob_under:.0%}")
st.write(f"**90% of simulated fair values fall between ${p5:,.0f} and ${p95:,.0f}.**")

# --- Charts ------------------------------------------------------------------
tabs = st.tabs(["Fair value distribution", "Cumulative probability",
                "Sensitivity heatmap", "Historical cash flow"])
for tab, fn in zip(tabs, [eng.fig_distribution, eng.fig_cdf, eng.fig_heatmap, eng.fig_history]):
    with tab:
        fig = fn(cfg, fin, res)
        st.pyplot(fig)
        plt.close(fig)

# --- Transparency ------------------------------------------------------------
with st.expander("Inputs and data sources"):
    for n in fin["notes"]:
        st.write("•", n)
    if not fin["live_price"]:
        st.warning("Live price unavailable, so a fallback price is being used.")
    if not fin["live_statements"]:
        st.warning("Live financial statements unavailable, so approximate embedded "
                   "FY2019-24 figures are in use. Verify them against ExxonMobil's 10-Ks.")
    st.write(f"Latest revenue ${res['kw']['rev0']:,.1f}B | normalized FCF margin {res['margin']:.1%} | "
             f"net debt ${res['net_debt']:,.1f}B | shares {fin['shares']:.2f}B")
    st.dataframe(res["df"].round(3).rename_axis("Fiscal year ($B)"))

st.caption("Educational project, not investment advice. DCF outputs are highly sensitive "
           "to assumptions, and oil-company cash flows are cyclical.")
